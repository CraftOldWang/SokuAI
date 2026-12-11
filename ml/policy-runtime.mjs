// 链路 3｜加载训练导出的策略权重，在 JS 中执行前向计算。createAgent 将逐帧策略或宏策略接到模拟器的 word(state) 接口。
import { createTwoCController } from './two-c-jump.mjs';
import {
  ENV_DIM,
  ENV_DIM_V2,
  SELF_DIM,
  SELF_DIM_V2,
  decodeEgoAction,
  extractActionIds,
  extractActionMaskV2,
  extractEnvFeatures,
  MACRO_V3_SCHEMA,
  MACRO_V3_SELF_DIM,
  MACRO_V3_ENV_DIM,
  extractEnvFeaturesV2,
  macroEnvFeatures,
  MACRO_V5_SCHEMA,
  MACRO_V5_SELF_DIM,
  MACRO_V5_ENV_DIM,
  MACRO_V4_SCHEMA,
  MACRO_V4_SELF_DIM,
  MACRO_V4_ENV_DIM,
  CARD_EMBED_VOCAB,
  CARD_EMBED_DIM,
  HAND_SLOTS,
  extractHandCardTokens,
  GENERIC_MACRO_V2_SCHEMA,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  GENERIC_MACRO_ENV_DIM,
  extractSelfFeatures,
  extractSelfFeaturesV2,
  writeSelfFeaturesV2,
  encodeEgoAction,
  toEgoWord,
} from './features.mjs';

export function makeRng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

function linearFlat(x, flatW, bias, out = new Float32Array(bias.length)) {
  const rows = bias.length;
  const cols = x.length;
  const unrolled = cols - (cols % 4);
  const rowLimit = rows - (rows % 4);
  // Reuse each input load across four rows. The addition order within each
  // row stays the same as the scalar dot product.
  for (let r = 0; r < rowLimit; r += 4) {
    const row0 = r * cols,
      row1 = row0 + cols,
      row2 = row1 + cols,
      row3 = row2 + cols;
    let sum0 = bias[r],
      sum1 = bias[r + 1],
      sum2 = bias[r + 2],
      sum3 = bias[r + 3];
    let c = 0;
    for (; c < unrolled; c += 4) {
      const x0 = x[c],
        x1 = x[c + 1],
        x2 = x[c + 2],
        x3 = x[c + 3];
      const i0 = row0 + c,
        i1 = row1 + c,
        i2 = row2 + c,
        i3 = row3 + c;
      sum0 += flatW[i0] * x0;
      sum1 += flatW[i1] * x0;
      sum2 += flatW[i2] * x0;
      sum3 += flatW[i3] * x0;
      sum0 += flatW[i0 + 1] * x1;
      sum1 += flatW[i1 + 1] * x1;
      sum2 += flatW[i2 + 1] * x1;
      sum3 += flatW[i3 + 1] * x1;
      sum0 += flatW[i0 + 2] * x2;
      sum1 += flatW[i1 + 2] * x2;
      sum2 += flatW[i2 + 2] * x2;
      sum3 += flatW[i3 + 2] * x2;
      sum0 += flatW[i0 + 3] * x3;
      sum1 += flatW[i1 + 3] * x3;
      sum2 += flatW[i2 + 3] * x3;
      sum3 += flatW[i3 + 3] * x3;
    }
    for (; c < cols; c++) {
      const value = x[c];
      sum0 += flatW[row0 + c] * value;
      sum1 += flatW[row1 + c] * value;
      sum2 += flatW[row2 + c] * value;
      sum3 += flatW[row3 + c] * value;
    }
    out[r] = sum0;
    out[r + 1] = sum1;
    out[r + 2] = sum2;
    out[r + 3] = sum3;
  }
  for (let r = rowLimit; r < rows; r++) {
    const offset = r * cols;
    let sum = bias[r];
    for (let c = 0; c < cols; c++) sum += flatW[offset + c] * x[c];
    out[r] = sum;
  }
  return out;
}

// Hand-authored JSON can contain coefficients that cannot round-trip through
// float32. Keep that rare path out of the optimized float32 kernel.
function linearJson(x, flatW, bias, out = new Float32Array(bias.length)) {
  for (let r = 0; r < bias.length; r++) {
    let sum = bias[r];
    const offset = r * x.length;
    for (let c = 0; c < x.length; c++) sum += flatW[offset + c] * x[c];
    out[r] = sum;
  }
  return out;
}

function linearKernel(weights) {
  return Object.values(weights).some((value) => value instanceof Float64Array)
    ? linearJson
    : linearFlat;
}

function packRows(rows, ArrayType, width, shared) {
  const packed = shared
    ? new ArrayType(new SharedArrayBuffer(width * ArrayType.BYTES_PER_ELEMENT))
    : new ArrayType(width);
  let offset = 0;
  for (const row of rows) {
    packed.set(row, offset);
    offset += row.length;
  }
  return packed;
}

function packTensor(rows, embedding, shared) {
  const width = rows.reduce((length, row) => length + row.length, 0);
  const packed = packRows(rows, Float32Array, width, shared);
  let offset = 0;
  if (embedding) {
    return rows.map((row) => {
      const view = packed.subarray(offset, offset + row.length);
      offset += row.length;
      return view;
    });
  }
  // Checkpoint exports already store float32 values. Preserve the precision of
  // hand-authored JSON weights that the original runtime evaluated as doubles.
  for (const row of rows) {
    if (!row.every((value, i) => Object.is(value, packed[offset + i]))) {
      return packRows(rows, Float64Array, width, shared);
    }
    offset += row.length;
  }
  return packed;
}

function packWeights(weights, shared = false) {
  const packed = {};
  for (const [key, values] of Object.entries(weights)) {
    const embedding = key.endsWith('_emb.weight');
    packed[key] = packTensor(
      embedding || Array.isArray(values[0]) ? values : [values],
      embedding,
      shared,
    );
  }
  return packed;
}

// The first weight packet carries the model metadata and ordered tensor shapes.
// Subsequent packets contain only the Float32 data in the same order.
export function readPolicyWeights(packet) {
  const metadataEnd = 4 + packet.readUInt32LE(0);
  if (metadataEnd > packet.length) throw Error('Truncated actor weight metadata');
  return {
    model: metadataEnd === 4 ? null : JSON.parse(packet.toString('utf8', 4, metadataEnd)),
    bytes: packet.subarray(metadataEnd),
  };
}

// 二进制包以四字节小端长度标出 JSON 元数据；按 tensors 的顺序和形状切分后续 float32，嵌入矩阵按行取视图。
function flatModelSource({ tensors, ...metadata }, buffer) {
  const floats = new Float32Array(buffer);
  const packedWeights = {};
  let offset = 0;
  for (const [key, shape] of tensors) {
    const count = shape.reduce((a, b) => a * b, 1);
    if (offset + count > floats.length) throw Error(`Truncated actor tensor ${key}`);
    if (key.endsWith('_emb.weight')) {
      const [rows, width] = shape;
      packedWeights[key] = Array.from({ length: rows }, (_, i) =>
        floats.subarray(offset + i * width, offset + (i + 1) * width),
      );
    } else {
      packedWeights[key] = floats.subarray(offset, offset + count);
    }
    offset += count;
  }
  if (offset !== floats.length) throw Error('Unexpected trailing actor weights');
  for (const key of normalizationKeys) metadata[key] = Float32Array.from(metadata[key]);
  return { ...metadata, packedWeights };
}

export function loadFlatGRUPolicy(model, buffer) {
  return loadGRUPolicy(flatModelSource(model, buffer));
}

const normalizationKeys = ['selfMean', 'selfStd', 'envMean', 'envStd'];
function normalization(model) {
  return normalizationKeys.map((key) =>
    model.packedWeights ? model[key] : Float32Array.from(model[key]),
  );
}

function layerNorm(x, weight, bias, out = new Float32Array(x.length)) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    varSum += d * d;
  }
  const invStd = 1 / Math.sqrt(varSum / n + 1e-5);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

function siluInPlace(x) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
  return x;
}

export function sampleDir(logits, temp, rng) {
  if (temp <= 0) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / temp;
    if (v > maxLogit) maxLogit = v;
  }
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const p = Math.exp(logits[i] / temp - maxLogit);
    probs[i] = p;
    sum += p;
  }
  let r = rng() * sum;
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

export function loadPolicy(modelJson) {
  const w = modelJson.packedWeights ?? packWeights(modelJson.weights);
  const linear = linearKernel(w);
  const [selfMean, selfStd, envMean, envStd] = normalization(modelJson);
  const offsets = modelJson.historyOffsets;
  const delay = modelJson.delay;
  const maskPrevInput = Boolean(modelJson.maskPrevInput);
  const selfVocab = modelJson.selfVocab;
  const oppVocab = modelJson.oppVocab;
  const k = offsets.length;
  const inDim = k * (SELF_DIM + ENV_DIM + 16 + 16);
  const inputBuf = new Float32Array(inDim);
  const fc1 = new Float32Array(w['fc1.bias'].length);
  const fc2 = new Float32Array(w['fc2.bias'].length);
  const fc3 = new Float32Array(w['fc3.bias'].length);

  function forward(selfHist, envHist, selfActHist, oppActHist) {
    const t = selfHist.length - 1;
    let pos = 0;
    for (let i = 0; i < k; i++) {
      const idx = Math.max(0, t - offsets[i]);
      const sf = selfHist[idx];
      for (let j = 0; j < SELF_DIM; j++) {
        if (maskPrevInput && j >= 19) {
          inputBuf[pos++] = 0;
        } else {
          inputBuf[pos++] = (sf[j] - selfMean[j]) / selfStd[j];
        }
      }
    }
    for (let i = 0; i < k; i++) {
      const idx = Math.max(0, t - delay - offsets[i]);
      const ef = envHist[idx];
      for (let j = 0; j < ENV_DIM; j++) {
        inputBuf[pos++] = (ef[j] - envMean[j]) / envStd[j];
      }
    }
    for (let i = 0; i < k; i++) {
      const idx = Math.max(0, t - offsets[i]);
      const tok = selfVocab[String(selfActHist[idx])] ?? 0;
      const emb = w['self_act_emb.weight'][tok];
      for (let j = 0; j < 16; j++) inputBuf[pos++] = emb[j];
    }
    for (let i = 0; i < k; i++) {
      const idx = Math.max(0, t - delay - offsets[i]);
      const tok = oppVocab[String(oppActHist[idx])] ?? 0;
      const emb = w['opp_act_emb.weight'][tok];
      for (let j = 0; j < 16; j++) inputBuf[pos++] = emb[j];
    }

    linear(inputBuf, w['fc1.weight'], w['fc1.bias'], fc1);
    siluInPlace(layerNorm(fc1, w['ln1.weight'], w['ln1.bias'], fc1));
    linear(fc1, w['fc2.weight'], w['fc2.bias'], fc2);
    siluInPlace(layerNorm(fc2, w['ln2.weight'], w['ln2.bias'], fc2));
    siluInPlace(linear(fc2, w['fc3.weight'], w['fc3.bias'], fc3));
    return {
      dirLogits: linear(fc3, w['dir_head.weight'], w['dir_head.bias']),
      btnLogits: linear(fc3, w['btn_head.weight'], w['btn_head.bias']),
    };
  }

  return { forward, delay, maskPrevInput, version: modelJson.version ?? 'model' };
}

export function loadGRUPolicy(modelJson) {
  const raw = modelJson.packedWeights ?? modelJson.weights;
  const { hiddenDim, delay, selfDim, envDim, selfVocab, oppVocab } = modelJson;
  const macro = modelJson.arch === 'gru_macro';
  const featureVersion = modelJson.featureVersion ?? 1;
  const schema = modelJson.macroSchema ?? modelJson.schema;
  const genericV3 = schema === GENERIC_MACRO_V3_SCHEMA;
  const genericSchema = genericV3 || schema === GENERIC_MACRO_V2_SCHEMA;
  if (genericSchema && (!macro || modelJson.macroMode !== 'generic'))
    throw Error('Generic macro schema requires gru_macro and macroMode generic');
  const v3 = macro && (schema === MACRO_V3_SCHEMA || (schema == null && featureVersion === 3));
  const v4 = macro && (schema === MACRO_V4_SCHEMA || (schema == null && featureVersion === 4));
  const v5 = macro && (schema === MACRO_V5_SCHEMA || (schema == null && featureVersion === 5));
  const hasCardTokens = v5 || v4 || genericV3;
  const dims = genericV3
    ? [GENERIC_MACRO_V3_SELF_DIM, GENERIC_MACRO_ENV_DIM]
    : v5
      ? [MACRO_V5_SELF_DIM, MACRO_V5_ENV_DIM]
      : v4
        ? [MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM]
        : v3
          ? [MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM]
          : macro && featureVersion === 2
            ? [SELF_DIM_V2 + 16, envDim === 91 ? 91 : ENV_DIM_V2]
            : { 1: [SELF_DIM, ENV_DIM], 2: [SELF_DIM_V2, ENV_DIM_V2] }[featureVersion];
  if (!dims || dims[0] !== selfDim || dims[1] !== envDim || (featureVersion === 5 && !v5)) {
    throw new Error(
      `Unsupported GRU observation schema v${featureVersion} (${selfDim}, ${envDim})`,
    );
  }
  const fixedOpponent =
    macro && (modelJson.oppActLayout === 'fixed-1024-unk0' || envDim === 91 || v3 || v4 || v5);
  if (
    fixedOpponent &&
    (raw['opp_act_emb.weight'].length !== 1025 ||
      !Array.from({ length: 1024 }, (_, id) => oppVocab[id] === id + 1).every(Boolean))
  ) {
    throw new Error('Invalid fixed opponent action vocabulary');
  }
  const useActionMask = Boolean(modelJson.useActionMask);
  const maskPrevInput = featureVersion === 1 && Boolean(modelJson.maskPrevInput);
  const [selfMean, selfStd, envMean, envStd] = normalization(modelJson);
  const cardEmbedDim = CARD_EMBED_DIM;
  const cardWidth = hasCardTokens ? HAND_SLOTS * cardEmbedDim : 0;
  if (
    hasCardTokens &&
    (featureVersion !== (v5 ? 5 : v4 ? 4 : 3) ||
      modelJson.cardVocabSize !== CARD_EMBED_VOCAB ||
      modelJson.handSlots !== HAND_SLOTS ||
      (modelJson.cardEmbedDim ?? (v4 ? cardEmbedDim : undefined)) !== cardEmbedDim ||
      ![raw['self_card_emb.weight'], raw['opp_card_emb.weight']].every(
        (table) =>
          table?.length === CARD_EMBED_VOCAB && table.every((row) => row?.length === cardEmbedDim),
      ) ||
      (modelJson.packedWeights
        ? raw['enc.0.weight'].length / raw['enc.0.bias'].length
        : raw['enc.0.weight'][0]?.length) !==
        selfDim + envDim + 48 + 2 * cardWidth)
  ) {
    throw new Error('Invalid macro card embedding layout');
  }
  const w = modelJson.packedWeights ?? packWeights(raw);
  const linear = linearKernel(w);
  const selfCardWeights = w['self_card_emb.weight'],
    oppCardWeights = w['opp_card_emb.weight'];
  const input = new Float32Array(selfDim + envDim + 48 + 2 * cardWidth);
  const encoded = new Float32Array(w['enc.0.bias'].length);
  const xGates = new Float32Array(w['gru.bias_ih_l0'].length);
  const hGates = new Float32Array(w['gru.bias_hh_l0'].length);
  const frameOutput = macro ? undefined : new Float32Array(hiddenDim);
  const sigmoid = (value) => 1 / (1 + Math.exp(-value));

  function normalize(value, mean, std) {
    // V1 inference matches the legacy JSONL worker's feature rounding.
    const feature = featureVersion === 1 ? Math.fround(Math.round(value * 1e5) / 1e5) : value;
    return Math.fround(feature - mean) / std;
  }

  function forward(self, env, selfAct, oppAct, h, selfCards, oppCards) {
    if (!(h instanceof Float32Array)) h = Float32Array.from(h);
    for (let i = 0; i < selfDim; i++) {
      input[i] =
        maskPrevInput && i >= 19 && i < 29 ? 0 : normalize(self[i], selfMean[i], selfStd[i]);
    }
    for (let i = 0; i < envDim; i++) {
      input[selfDim + i] = normalize(env[i], envMean[i], envStd[i]);
    }
    if (hasCardTokens) {
      for (let slot = 0; slot < HAND_SLOTS; slot++) {
        input.set(
          selfCardWeights[selfCards?.[slot]] ?? selfCardWeights[0],
          selfDim + envDim + slot * cardEmbedDim,
        );
        input.set(
          oppCardWeights[oppCards?.[slot]] ?? oppCardWeights[0],
          selfDim + envDim + cardWidth + slot * cardEmbedDim,
        );
      }
    }
    const offset = selfDim + envDim + 2 * cardWidth;
    input.set(w['self_act_emb.weight'][selfVocab[selfAct] ?? 0], offset);
    const oppToken = fixedOpponent
      ? Number.isInteger(oppAct) && oppAct >= 0 && oppAct < 1024
        ? oppAct + 1
        : 0
      : (oppVocab[oppAct] ?? 0);
    input.set(w['opp_act_emb.weight'][oppToken], offset + 24);

    linear(input, w['enc.0.weight'], w['enc.0.bias'], encoded);
    siluInPlace(layerNorm(encoded, w['enc.1.weight'], w['enc.1.bias'], encoded));
    linear(encoded, w['gru.weight_ih_l0'], w['gru.bias_ih_l0'], xGates);
    linear(h, w['gru.weight_hh_l0'], w['gru.bias_hh_l0'], hGates);
    // 门顺序与 PyTorch 一致：重置门、更新门、候选状态。循环传递 hNext，输出头使用其归一化结果。
    const hNext = new Float32Array(hiddenDim);
    for (let i = 0; i < hiddenDim; i++) {
      const z = i + hiddenDim;
      const n = z + hiddenDim;
      const reset = sigmoid(xGates[i] + hGates[i]);
      const update = sigmoid(xGates[z] + hGates[z]);
      const candidate = Math.tanh(xGates[n] + reset * hGates[n]);
      hNext[i] = (1 - update) * candidate + update * h[i];
    }
    const output = layerNorm(hNext, w['out_ln.weight'], w['out_ln.bias'], frameOutput);
    if (macro)
      return {
        macroLogits: linear(output, w['macro_head.weight'], w['macro_head.bias']),
        output,
        hNext,
      };
    return {
      dirLogits: linear(output, w['dir_head.weight'], w['dir_head.bias']),
      btnLogits: linear(output, w['btn_head.weight'], w['btn_head.bias']),
      hNext,
    };
  }

  const charId = modelJson.charId ?? 5;
  if (
    modelJson.macroMode === 'generic' &&
    (!macro || modelJson.charId == null || (!genericV3 && (featureVersion !== 2 || v3 || v4 || v5)))
  )
    throw Error('Generic macro models require a character ID and compatible features');
  if (!Number.isInteger(charId) || charId < 0 || charId >= 20) throw Error('Invalid model charId');
  const result = {
    forward,
    arch: 'gru',
    charId,
    hiddenDim,
    delay,
    maskPrevInput: Boolean(modelJson.maskPrevInput),
    featureVersion,
    useActionMask,
    version: modelJson.version ?? 'model',
  };
  if (!macro) return result;
  const delayInput = new Float32Array(hiddenDim + 32);
  const delayHidden = new Float32Array(w['delay_head.0.bias'].length);
  // This schema's observation is built from fighter, environment and action
  // features before applying the legality mask to the output heads.
  const macroMaskIndependent = genericSchema;
  return {
    ...result,
    arch: 'gru_macro',
    selfDim,
    envDim,
    v3,
    ...(v4 ? { v4 } : {}),
    ...(v5 ? { v5 } : {}),
    ...(hasCardTokens
      ? { hasCardTokens, cardVocabSize: CARD_EMBED_VOCAB, cardEmbedDim, handSlots: HAND_SLOTS }
      : {}),
    macroMode: modelJson.macroMode,
    macroSchema: v5 ? MACRO_V5_SCHEMA : v4 ? MACRO_V4_SCHEMA : v3 ? MACRO_V3_SCHEMA : schema,
    myonDeliveryGate: modelJson.myonDeliveryGate ?? (v3 || v4 || v5),
    macroMaskIndependent,
    delayLogits(output, macroId) {
      delayInput.set(output);
      delayInput.set(w['macro_emb.weight'][macroId], hiddenDim);
      const z = linear(delayInput, w['delay_head.0.weight'], w['delay_head.0.bias'], delayHidden);
      for (let i = 0; i < z.length; i++) z[i] = z[i] * 0.5 * (1 + erf(z[i] / Math.SQRT2));
      return linear(z, w['delay_head.2.weight'], w['delay_head.2.bias']);
    },
  };
}

function erf(x) {
  // Abramowitz and Stegun 7.1.26. Absolute error below 1.5e-7.
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const polynomial =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x));
}

async function readModelSource(path, shared = false) {
  const { readFile } = await import('node:fs/promises');
  if (String(path).endsWith('.bin')) {
    const { model, bytes } = readPolicyWeights(await readFile(path));
    const buffer = shared ? new SharedArrayBuffer(bytes.length) : new ArrayBuffer(bytes.length);
    new Uint8Array(buffer).set(bytes);
    return flatModelSource(model, buffer);
  }
  return JSON.parse(await readFile(path, 'utf8'));
}

export async function loadSharedModelSource(path) {
  const { weights, ...model } = await readModelSource(path, true);
  if (model.packedWeights) return model;
  if (model.arch === 'youmu-2c-jump') return model;
  for (const key of normalizationKeys) {
    const values = model[key];
    model[key] = packRows([values], Float32Array, values.length, true);
  }
  return { ...model, packedWeights: packWeights(weights, true) };
}

export async function loadModel(path, readSource = readModelSource) {
  const model = await readSource(path);
  return decodeModel(model, async (base) => {
    const { dirname, resolve } = await import('node:path');
    return loadModel(resolve(dirname(path), base), readSource);
  });
}

// 两类宏策略共享 GRU；macroMode 决定加载通用角色还是妖梦的特征扩展、合法掩码和逐帧执行器。
async function attachMacroRuntime(policy) {
  policy.macroRuntime = await import(
    policy.macroMode === 'generic' ? './generic-macros.mjs' : './macros.mjs'
  );
  return policy;
}

export async function decodeModel(model, loadBase) {
  if (model.arch === 'gru_macro') {
    if ((model.actionRepeat ?? 1) !== 1 || (model.delay ?? 0) !== 0)
      throw new Error('Macro policies require one engine tick per word and causal observations');
    const policy = loadGRUPolicy(model);
    return attachMacroRuntime({
      ...policy,
      actionRepeat: 1,
      actionableDecisions:
        model.actionableDecisions ??
        (policy.v3 || policy.v4 || policy.v5 || policy.macroMode === 'generic'),
      holdCadence: model.holdCadence,
      skipForcedObservation: Boolean(model.skipForcedObservation),
    });
  }
  if (model.arch === 'youmu-2c-jump') {
    const { weights, ...controller } = model;
    const base = await loadBase(controller.base);
    if (base.featureVersion !== 2 || base.actionRepeat !== 1)
      throw new Error('2C controller requires a 60 Hz V2 policy');
    return { ...base, version: controller.version, twoCJump: controller };
  }
  const policy = model.arch === 'gru' ? loadGRUPolicy(model) : loadPolicy(model);
  return { ...policy, actionRepeat: model.actionRepeat ?? 1 };
}

export function createAgent(
  policy,
  {
    side,
    rng,
    actionRepeat = policy.actionRepeat ?? 1,
    temp,
    btnTemp,
    delayTemp,
    sampleBtns = true,
    btnThresh = 0.5,
    data,
    advanceOptions,
    profiler,
    lazyMask = false,
    onMacro,
  },
) {
  if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
    throw new Error('actionRepeat must be a positive integer');
  }
  if (
    lazyMask &&
    (policy.arch !== 'gru_macro' || policy.macroMode !== 'generic' || !policy.macroMaskIndependent)
  ) {
    throw new Error('Lazy macro masks require a generic policy with mask-independent observations');
  }
  if (policy.arch === 'gru_macro') {
    if (actionRepeat !== 1) throw new Error('Macro policies require actionRepeat=1');
    return createMacroAgent(policy, {
      side,
      rng,
      temp: temp ?? 0.5,
      delayTemp: delayTemp ?? temp ?? btnTemp ?? 0.5,
      data,
      advanceOptions,
      profiler,
      lazyMask,
      onMacro,
    });
  }
  const chooseExit = policy.twoCJump ? createTwoCController(policy.twoCJump, rng) : null;
  const selfHist = [];
  const envHist = [];
  const selfActHist = [];
  const oppActHist = [];
  let prevEgoWord = 0;
  let h = policy.hiddenDim === undefined ? null : new Float32Array(policy.hiddenDim);
  const selfFeatures = policy.featureVersion === 2 ? extractSelfFeaturesV2 : extractSelfFeatures;
  const envFeatures = policy.featureVersion === 2 ? extractEnvFeaturesV2 : extractEnvFeatures;
  const agent = {
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    word(state, frame) {
      const [selfAct, oppAct] = extractActionIds(state, side);
      agent.selfAction = selfAct;
      selfHist.push(selfFeatures(state, side, prevEgoWord));
      envHist.push(envFeatures(state, side));
      selfActHist.push(selfAct);
      oppActHist.push(oppAct);

      if (frame % actionRepeat === 0) {
        const envFrame = Math.max(0, frame - policy.delay);
        const started = profiler && performance.now();
        const result =
          h === null
            ? policy.forward(selfHist, envHist, selfActHist, oppActHist)
            : policy.forward(selfHist[frame], envHist[envFrame], selfAct, oppActHist[envFrame], h);
        if (profiler) profiler.p2NnMs += performance.now() - started;
        if (h !== null) h = result.hNext;
        const { dirLogits, btnLogits } = result;
        if (frame === 0 && (!Number.isFinite(dirLogits[0]) || !Number.isFinite(btnLogits[0]))) {
          throw new Error(`Non-finite logits for player ${side + 1} at frame 0`);
        }
        agent.dir9 = sampleDir(dirLogits, temp, rng);
        agent.buttons6 = 0;
        for (let b = 0; b < 6; b++) {
          const prob = 1 / (1 + Math.exp(-btnLogits[b] / btnTemp));
          if (sampleBtns ? rng() < prob : prob >= btnThresh) agent.buttons6 |= 1 << b;
        }
      }
      if (chooseExit) chooseExit(state, side, selfHist[frame], envHist[frame], agent);
      if (policy.useActionMask) agent.buttons6 &= extractActionMaskV2(state, side).btnMask;
      const { direction } = state.players[side];
      const word = decodeEgoAction(agent.dir9, agent.buttons6, direction);
      prevEgoWord = toEgoWord(word, direction);
      return word;
    },
  };
  return agent;
}

// 仅在合法项间采样：温度非正时选最高分，正温度时按温度缩放后的 softmax 抽样。
export function sampleMasked(logits, allowed, temp, rng) {
  let best = -1,
    count = 0;
  for (let i = 0; i < logits.length; i++) {
    if (!allowed(i)) continue;
    if (!Number.isFinite(logits[i])) throw new Error('Non-finite macro policy logits');
    if (best === -1 || logits[i] > logits[best]) best = i;
    count++;
  }
  if (best === -1) throw new Error('Empty macro policy mask');
  if (temp <= 0 || count === 1) return best;
  const peak = logits[best];
  let sum = 0;
  for (let i = 0; i < logits.length; i++)
    if (allowed(i)) sum += Math.exp((logits[i] - peak) / temp);
  let draw = rng() * sum;
  for (let i = 0; i < logits.length; i++) {
    if (!allowed(i)) continue;
    best = i;
    draw -= Math.exp((logits[i] - peak) / temp);
    if (draw < 0) return i;
  }
  return best;
}

export function createMacroRanking(count, temp, rng) {
  const order = Array.from({ length: count }, (_, i) => i);
  const scores = new Float64Array(count);
  const noise = new Float64Array(count);
  let logits;
  const compare = (a, b) => {
    if (scores[a] !== scores[b]) return scores[b] - scores[a];
    // Equal scores can also arise from overflow at very low temperatures.
    return logits[b] - logits[a] || noise[b] - noise[a] || a - b;
  };
  return (values) => {
    logits = values;
    for (let i = 0; i < count; i++) {
      const logit = logits[i];
      if (!Number.isFinite(logit)) throw new Error('Non-finite macro policy logits');
      if (temp > 0) {
        const u = Math.max(Number.EPSILON, Math.min(1 - Number.EPSILON, rng()));
        noise[i] = -Math.log(-Math.log(u));
        scores[i] = logit / temp + noise[i];
      } else scores[i] = logit;
    }
    return order.sort(compare);
  };
}

function createMacroAgent(
  policy,
  { side, rng, temp, delayTemp, data, advanceOptions, profiler, lazyMask, onMacro },
) {
  const {
    createCancelClock,
    createMacroExecutor,
    extractMacroMasks,
    extractMacroExtraFeatures,
    hasMacroDecision,
    MACRO_COUNT,
    MACRO_EXTRA_DIM,
    DELAY_BUCKETS,
    isKnownForcedTick,
    createLazyPlanSession,
  } = policy.macroRuntime;
  const actionable = policy.actionableDecisions;
  const v4 = !!(policy.v4 || policy.v5);
  const v3 = policy.v3 || v4;
  const options = {
    data,
    charId: policy.charId,
    macroSchema: policy.macroSchema,
    actionable,
    advanceOptions,
    v3,
    v4,
    v5: policy.v5,
    myonDeliveryGate: policy.myonDeliveryGate,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint8Array(MACRO_COUNT),
  };
  const executorOptions = { ...options, side, exactHold: v3, holdCadence: policy.holdCadence };
  let executor = createMacroExecutor(executorOptions);
  const clock = v3 && createCancelClock();
  let hidden = new Float32Array(policy.hiddenDim);
  const self = new Float32Array(policy.selfDim ?? SELF_DIM_V2 + MACRO_EXTRA_DIM);
  const selfBase = self.subarray(0, SELF_DIM_V2);
  const selfExtra = self.subarray(SELF_DIM_V2);
  const rankMacros = lazyMask && createMacroRanking(MACRO_COUNT, temp, rng);
  let previous,
    previousWord,
    observingForced = false;
  const agent = {
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    macroDecisions: 0,
    macroCounts: new Uint32Array(MACRO_COUNT),
    attackCardChoices: 0,
    cancelDelayCounts: new Uint32Array(DELAY_BUCKETS.length),
    multiCancelDelayCounts: new Uint32Array(DELAY_BUCKETS.length),
    word(state) {
      if (state === previous) return previousWord;
      if (
        previous &&
        (state.currentRound !== previous.currentRound || state.frame < previous.frame)
      ) {
        executor = createMacroExecutor(executorOptions);
        hidden.fill(0);
        observingForced = false;
      }
      const player = state.players[side];
      agent.selfAction = player.actionId;
      if (clock) options.cancelContactAge = clock(state, side);
      if (executor.needsDecision(state)) {
        let maskStart = profiler && performance.now();
        const knownForced = actionable && isKnownForcedTick?.(state, side, policy.charId, data);
        const masks = knownForced || lazyMask ? null : extractMacroMasks(state, side, options);
        let forced =
          knownForced || (!lazyMask && actionable && !hasMacroDecision(state, side, masks));
        const observeForced = !observingForced && !policy.skipForcedObservation;
        if (profiler) profiler.p2MaskMs += performance.now() - maskStart;
        if (!forced || observeForced) {
          writeSelfFeaturesV2(state, side, selfBase);
          extractMacroExtraFeatures(state, side, options, selfExtra);
          const cards = policy.hasCardTokens ? extractHandCardTokens(state, side) : null;
          const features = macroEnvFeatures(state, side, policy.envDim ?? ENV_DIM_V2, data);
          let nnStart = profiler && performance.now();
          const result = policy.forward(
            self,
            features,
            player.actionId,
            state.players[1 - side].actionId,
            hidden,
            cards?.selfCards,
            cards?.oppCards,
          );
          if (profiler) profiler.p2NnMs += performance.now() - nnStart;
          let macroId, bits, cancel;
          if (lazyMask && !knownForced) {
            const candidates = rankMacros(result.macroLogits);
            maskStart = profiler && performance.now();
            const session = createLazyPlanSession(state, side, options);
            macroId = candidates.find(session.planSingleMacro);
            forced = actionable && !session.hasDecision(macroId);
            if (!forced) ({ bits, cancel } = session.completeMacro(macroId));
            if (profiler) profiler.p2MaskMs += performance.now() - maskStart;
          }
          if (!forced || observeForced) hidden = result.hNext;
          if (!forced) {
            // 先选宏，再用该宏的位掩码限制延迟桶；执行器将这次决策展开为后续各帧的输入字。
            if (!lazyMask) {
              macroId = sampleMasked(
                result.macroLogits,
                (i) => masks.macroMask[i] !== 0,
                temp,
                rng,
              );
              bits = masks.delayMask[macroId];
              cancel = masks.isCancelContext;
            }
            nnStart = profiler && bits !== 1 && performance.now();
            const logits = bits === 1 ? null : policy.delayLogits(result.output, macroId);
            if (profiler && bits !== 1) profiler.p2NnMs += performance.now() - nnStart;
            const index =
              bits === 1 ? 0 : sampleMasked(logits, (i) => (bits & (1 << i)) !== 0, delayTemp, rng);
            executor.startMacro(state, macroId, DELAY_BUCKETS[index]);
            onMacro?.(side, state, macroId);
            agent.macroDecisions++;
            agent.macroCounts[macroId]++;
            if (macroId === 51 && player.hand.cards[0]?.id >= 100) agent.attackCardChoices++;
            if (cancel && macroId >= 5 && macroId !== 52 && macroId !== 53) {
              agent.cancelDelayCounts[index]++;
              if (bits & (bits - 1)) agent.multiCancelDelayCounts[index]++;
            }
          }
        }
        observingForced = forced;
      }
      previous = state;
      previousWord = executor.nextWord(state);
      const action = encodeEgoAction(previousWord, player.direction);
      agent.dir9 = action.dir9;
      agent.buttons6 = action.buttons6;
      return previousWord;
    },
  };
  return agent;
}

export function matchWinner(p1Hp, p2Hp, opponentType) {
  if (p1Hp > p2Hp) return 'neural_p1';
  if (p2Hp > p1Hp) return opponentType === 'neural' ? 'neural_p2' : 'lua_p2';
  return 'draw';
}
