/**
 * 【agents/neural/ 神经策略层】将磁盘模型或训练进程发来的参数装配成策略。
 * 策略加载器和采样进程用这里的权重视图执行前向计算。
 */

// Published frame and macro checkpoints use separate observation arrays and packed tensors.
import { DELAY_BUCKETS, DELAY_COUNT } from '../../macro/vocabulary.ts';
import {
  ENV_DIM,
  ENV_DIM_V2,
  SELF_DIM,
  SELF_DIM_V2,
  MACRO_V3_SCHEMA,
  MACRO_V3_SELF_DIM,
  MACRO_V3_ENV_DIM,
  MACRO_V5_SCHEMA,
  MACRO_V5_SELF_DIM,
  MACRO_V5_ENV_DIM,
  MACRO_V4_SCHEMA,
  MACRO_V4_SELF_DIM,
  MACRO_V4_ENV_DIM,
  CARD_EMBED_VOCAB,
  CARD_EMBED_DIM,
  HAND_SLOTS,
  GENERIC_MACRO_V2_SCHEMA,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  GENERIC_MACRO_ENV_DIM,
} from '../../features/frame.ts';
import {
  actionFingerprint,
  assertLegacyObservationFingerprint,
  assertContractCompatible,
  type ModelFingerprints,
} from '../../contracts/index.ts';

import { layerNorm, siluInPlace, erf, gruStep } from './kernels.ts';
import { prepareLinear8 } from './linear-simd.ts';

export function verifyModelContracts(peer: ModelFingerprints) {
  for (const key of ['actionsFingerprint', 'observationFingerprint'] as const) {
    if (typeof peer?.[key] !== 'string') throw Error('Missing contract fingerprint ' + key);
  }
  assertContractCompatible(actionFingerprint(), peer.actionsFingerprint);
  assertLegacyObservationFingerprint(peer.observationFingerprint);
}
function linearFlat(
  x: ArrayLike<number>,
  flatW: Float32Array,
  bias: Float32Array,
  out = new Float32Array(bias.length),
) {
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
function linearJson(
  x: ArrayLike<number>,
  flatW: Float32Array,
  bias: Float32Array,
  out = new Float32Array(bias.length),
) {
  for (let r = 0; r < bias.length; r++) {
    let sum = bias[r];
    const offset = r * x.length;
    for (let c = 0; c < x.length; c++) sum += flatW[offset + c] * x[c];
    out[r] = sum;
  }
  return out;
}

function linearKernel(weights: object) {
  return Object.values(weights).some((value) => value instanceof Float64Array)
    ? linearJson
    : linearFlat;
}

function packRows(
  rows: number[][],
  ArrayType: typeof Float32Array | typeof Float64Array,
  width: number,
  shared: boolean,
) {
  const packed = shared
    ? ArrayType === Float32Array
      ? new Float32Array(new SharedArrayBuffer(width * 4))
      : new Float64Array(new SharedArrayBuffer(width * 8))
    : new ArrayType(width);
  let offset = 0;
  for (const row of rows) {
    packed.set(row, offset);
    offset += row.length;
  }
  return packed;
}

function packTensor(rows: number[][], embedding: boolean, shared: boolean) {
  const width = rows.reduce((length: number, row: number[]) => length + row.length, 0);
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
    if (!row.every((value: number, i: number) => Object.is(value, packed[offset + i]))) {
      return packRows(rows, Float64Array, width, shared);
    }
    offset += row.length;
  }
  return packed;
}

function packWeights(weights: Record<string, number[] | number[][]>, shared = false) {
  const packed: Record<string, ReturnType<typeof packTensor>> = {};
  for (const [key, values] of Object.entries(weights)) {
    const embedding = key.endsWith('_emb.weight');
    packed[key] = packTensor(
      (embedding || Array.isArray(values[0]) ? values : [values]) as number[][],
      embedding,
      shared,
    );
  }
  return packed;
}

// The first weight packet carries the model metadata and ordered tensor shapes.
// Subsequent packets contain only the Float32 data in the same order.
/** 拆出可选的 JSON 元数据和权重字节视图，后续更新包可只含权重。 */
export function readPolicyWeights(packet: Buffer) {
  const metadataEnd = 4 + packet.readUInt32LE(0);
  if (metadataEnd > packet.length) throw Error('Truncated actor weight metadata');
  return {
    model: metadataEnd === 4 ? null : JSON.parse(packet.toString('utf8', 4, metadataEnd)),
    bytes: packet.subarray(metadataEnd),
  };
}

// 二进制包以四字节小端长度标出 JSON 元数据；按 tensors 的顺序和形状切分后续 float32，嵌入矩阵按行取视图。
function flatModelSource({ tensors, ...metadata }: Record<string, any>, buffer: ArrayBufferLike) {
  const floats = new Float32Array(buffer);
  const packedWeights: Record<string, Float32Array | Float32Array[]> = {};
  let offset = 0;
  for (const [key, shape] of tensors) {
    const count = shape.reduce((a: number, b: number) => a * b, 1);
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

/** 按元数据中张量的顺序切分连续浮点数，长度必须恰好匹配。 */
export function loadFlatGRUPolicy(model: Record<string, any>, buffer: ArrayBufferLike) {
  return loadGRUPolicy(flatModelSource(model, buffer));
}

const normalizationKeys = ['selfMean', 'selfStd', 'envMean', 'envStd'];
function normalization(model: Record<string, any>) {
  return normalizationKeys.map((key) =>
    model.packedWeights ? model[key] : Float32Array.from(model[key]),
  );
}

/** 按温度从方向分数中选一个下标，随机源由调用方提供。 */
export function sampleDir(logits: Float32Array, temp: number, rng: () => number) {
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

/** 从模型参数构建前向计算和延迟预测接口。 */
export function loadPolicy(modelJson: Record<string, any>) {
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

  function forward(
    selfHist: Float32Array[],
    envHist: Float32Array[],
    selfActHist: number[],
    oppActHist: number[],
  ) {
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

/** 旧宏模型没有配方和契约指纹，评测与冻结对手共用这一判断。 */
export function isLegacyMacro(model: Record<string, unknown>) {
  return (
    model?.arch === 'gru_macro' &&
    model.recipe === undefined &&
    model.fingerprints === undefined &&
    model.contract === undefined
  );
}

/** 装配带循环记忆的策略，只给旧宏模型恢复训练时的腾空输入和基础持续帧数。 */
export function loadGRUPolicy(modelJson: Record<string, any>) {
  if (modelJson.fingerprints) verifyModelContracts(modelJson.fingerprints);
  const raw = modelJson.packedWeights ?? modelJson.weights;
  const { hiddenDim, delay, selfDim, envDim, selfVocab, oppVocab } = modelJson;
  const macro = modelJson.arch === 'gru_macro';
  if (macro) {
    const rows = raw['delay_head.2.weight'];
    const width = raw['delay_head.0.bias']?.length;
    if (
      !Array.isArray(modelJson.delayBuckets) ||
      modelJson.delayBuckets.length !== DELAY_COUNT ||
      DELAY_BUCKETS.some((frame, i) => modelJson.delayBuckets[i] !== frame) ||
      raw['delay_head.2.bias']?.length !== DELAY_COUNT ||
      !width ||
      (modelJson.packedWeights
        ? rows?.length !== DELAY_COUNT * width
        : !Array.isArray(rows) ||
          rows.length !== DELAY_COUNT ||
          rows.some((row) => row?.length !== width))
    )
      throw Error('Invalid macro delay buckets or delay head');
  }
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
            : { 1: [SELF_DIM, ENV_DIM], 2: [SELF_DIM_V2, ENV_DIM_V2] }[featureVersion as 1 | 2];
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
          table?.length === CARD_EMBED_VOCAB &&
          table.every((row: Record<string, any>) => row?.length === cardEmbedDim),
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
  // 共享和热更新权重必须逐次读原缓冲。仅冻结 JSON 的 float32 系数可以在装载时复制。
  const simd =
    process.env.SOKU_WASM_SIMD === '1' && !modelJson.packedWeights && linear === linearFlat;
  const fastEnc = simd
    ? prepareLinear8(w['enc.0.weight'], w['enc.0.bias'], input.length)
    : undefined;
  const fastIh = simd
    ? prepareLinear8(w['gru.weight_ih_l0'], w['gru.bias_ih_l0'], encoded.length)
    : undefined;
  const fastHh = simd
    ? prepareLinear8(w['gru.weight_hh_l0'], w['gru.bias_hh_l0'], hiddenDim)
    : undefined;

  function normalize(value: number, mean: number, std: number) {
    // V1 inference matches the legacy JSONL worker's feature rounding.
    const feature = featureVersion === 1 ? Math.fround(Math.round(value * 1e5) / 1e5) : value;
    return Math.fround(feature - mean) / std;
  }

  function forward(
    self: Float32Array,
    env: Float32Array,
    selfAct: number,
    oppAct: number,
    h: Float32Array | number[],
    selfCards?: ArrayLike<number>,
    oppCards?: ArrayLike<number>,
  ) {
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
          selfCardWeights[selfCards?.[slot] ?? 0] ?? selfCardWeights[0],
          selfDim + envDim + slot * cardEmbedDim,
        );
        input.set(
          oppCardWeights[oppCards?.[slot] ?? 0] ?? oppCardWeights[0],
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

    if (fastEnc) encoded.set(fastEnc(input));
    else linear(input, w['enc.0.weight'], w['enc.0.bias'], encoded);
    siluInPlace(layerNorm(encoded, w['enc.1.weight'], w['enc.1.bias'], encoded));
    if (fastIh) xGates.set(fastIh(encoded));
    else linear(encoded, w['gru.weight_ih_l0'], w['gru.bias_ih_l0'], xGates);
    if (fastHh) hGates.set(fastHh(h));
    else linear(h, w['gru.weight_hh_l0'], w['gru.bias_hh_l0'], hGates);
    // 门顺序与 PyTorch 一致：重置门、更新门、候选状态。循环传递 hNext，输出头使用其归一化结果。
    const hNext = gruStep(xGates, hGates, h);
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
  const fastDelay = simd
    ? prepareLinear8(w['delay_head.0.weight'], w['delay_head.0.bias'], delayInput.length)
    : undefined;
  // This schema's observation is built from fighter, environment and action
  // features before applying the legality mask to the output heads.
  const macroMaskIndependent = genericSchema;
  return {
    ...result,
    arch: 'gru_macro',
    ...(isLegacyMacro(modelJson)
      ? {
          legacyAirborneZero: true,
          basicHoldCadence: 4,
          ...(!genericSchema && {
            legacyActiveHold: true,
            defensePlanVersion: modelJson.defensePlanVersion ?? (featureVersion <= 4 ? 1 : 2),
          }),
        }
      : {}),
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
    delayLogits(output: Float32Array, macroId: number) {
      delayInput.set(output);
      delayInput.set(w['macro_emb.weight'][macroId], hiddenDim);
      const z = fastDelay
        ? fastDelay(delayInput)
        : linear(delayInput, w['delay_head.0.weight'], w['delay_head.0.bias'], delayHidden);
      for (let i = 0; i < z.length; i++) z[i] = z[i] * 0.5 * (1 + erf(z[i] / Math.SQRT2));
      return linear(z, w['delay_head.2.weight'], w['delay_head.2.bias']);
    },
  };
}

/** 读取 JSON 或二进制模型，shared 只对二进制权重启用共享内存。 */
export async function readModelSource(path: string, shared = false) {
  const { readFile } = await import('node:fs/promises');
  if (String(path).endsWith('.bin')) {
    const { model, bytes } = readPolicyWeights(await readFile(path));
    const buffer = shared ? new SharedArrayBuffer(bytes.length) : new ArrayBuffer(bytes.length);
    new Uint8Array(buffer).set(bytes);
    return flatModelSource(model, buffer);
  }
  return JSON.parse(await readFile(path, 'utf8'));
}

/** 将权重放入共享内存，让多个采样线程复用同一份参数。 */
export async function loadSharedModelSource(path: string) {
  const { weights, ...model } = await readModelSource(path, true);
  if (model.packedWeights) return model;
  if (model.arch === 'youmu-2c-jump') throw Error('Legacy 2C controller is archived');
  for (const key of normalizationKeys) {
    const values = model[key];
    model[key] = packRows([values], Float32Array, values.length, true);
  }
  return { ...model, packedWeights: packWeights(weights, true) };
}
