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
  MACRO_V3_SCHEMA, MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM, extractEnvFeaturesV2, macroEnvFeatures,
  MACRO_V4_SCHEMA, MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM, CARD_EMBED_VOCAB, HAND_SLOTS, extractHandCardTokens,
  extractSelfFeatures,
  extractSelfFeaturesV2,
  encodeEgoAction,
  toEgoWord,
} from './features.mjs';

export function makeRng(seed) {
  let s = (seed >>> 0) || 1;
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
  const unrolled = cols - cols % 4;
  const rowLimit = rows - rows % 4;
  // Reuse each input load across four rows. The addition order within each
  // row stays the same as the scalar dot product.
  for (let r = 0; r < rowLimit; r += 4) {
    const row0 = r * cols, row1 = row0 + cols, row2 = row1 + cols, row3 = row2 + cols;
    let sum0 = bias[r], sum1 = bias[r + 1], sum2 = bias[r + 2], sum3 = bias[r + 3];
    let c = 0;
    for (; c < unrolled; c += 4) {
      const x0 = x[c], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
      const i0 = row0 + c, i1 = row1 + c, i2 = row2 + c, i3 = row3 + c;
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

function packVector(values) {
  const packed = Float32Array.from(values);
  // Checkpoint exports already store float32 values. Preserve the precision of
  // hand-authored JSON weights that the original runtime evaluated as doubles.
  return values.every((v, i) => Object.is(v, packed[i])) ? packed : Float64Array.from(values);
}

function packWeights(weights) {
  const packed = {};
  for (const [key, values] of Object.entries(weights)) {
    packed[key] = key.endsWith('_emb.weight') ? values.map(row => Float32Array.from(row)) :
      packVector(Array.isArray(values[0]) ? values.flat() : values);
  }
  return packed;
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
  const w = packWeights(modelJson.weights);
  const selfMean = Float32Array.from(modelJson.selfMean);
  const selfStd = Float32Array.from(modelJson.selfStd);
  const envMean = Float32Array.from(modelJson.envMean);
  const envStd = Float32Array.from(modelJson.envStd);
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

    linearFlat(inputBuf, w['fc1.weight'], w['fc1.bias'], fc1);
    siluInPlace(layerNorm(fc1, w['ln1.weight'], w['ln1.bias'], fc1));
    linearFlat(fc1, w['fc2.weight'], w['fc2.bias'], fc2);
    siluInPlace(layerNorm(fc2, w['ln2.weight'], w['ln2.bias'], fc2));
    siluInPlace(linearFlat(fc2, w['fc3.weight'], w['fc3.bias'], fc3));
    return {
      dirLogits: linearFlat(fc3, w['dir_head.weight'], w['dir_head.bias']),
      btnLogits: linearFlat(fc3, w['btn_head.weight'], w['btn_head.bias']),
    };
  }

  return { forward, delay, maskPrevInput, version: modelJson.version ?? 'model' };
}

export function loadGRUPolicy(modelJson) {
  const raw = modelJson.weights;
  const { hiddenDim, delay, selfDim, envDim, selfVocab, oppVocab } = modelJson;
  const macro = modelJson.arch === 'gru_macro';
  const featureVersion = modelJson.featureVersion ?? 1;
  const schema = modelJson.macroSchema ?? modelJson.schema;
  const v3 = macro && (schema === MACRO_V3_SCHEMA || schema == null && featureVersion === 3);
  const v4 = macro && (schema === MACRO_V4_SCHEMA || schema == null && featureVersion === 4);
  const dims = v4 ? [MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM] : v3 ? [MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM] : macro && featureVersion === 2 ? [SELF_DIM_V2 + 16, envDim === 91 ? 91 : ENV_DIM_V2] :
    { 1: [SELF_DIM, ENV_DIM], 2: [SELF_DIM_V2, ENV_DIM_V2] }[featureVersion];
  if (!dims || dims[0] !== selfDim || dims[1] !== envDim) {
    throw new Error(`Unsupported GRU observation schema v${featureVersion} (${selfDim}, ${envDim})`);
  }
  const fixedOpponent = macro && (modelJson.oppActLayout === 'fixed-1024-unk0' || envDim === 91 || v3 || v4);
  if (fixedOpponent && (raw['opp_act_emb.weight'].length !== 1025 ||
      !Array.from({length:1024}, (_, id) => oppVocab[id] === id + 1).every(Boolean))) {
    throw new Error('Invalid fixed opponent action vocabulary');
  }
  const useActionMask = Boolean(modelJson.useActionMask);
  const maskPrevInput = featureVersion === 1 && Boolean(modelJson.maskPrevInput);
  const selfMean = Float32Array.from(modelJson.selfMean);
  const selfStd = Float32Array.from(modelJson.selfStd);
  const envMean = Float32Array.from(modelJson.envMean);
  const envStd = Float32Array.from(modelJson.envStd);
  const cardEmbedDim = 8;
  const cardWidth = v4 ? HAND_SLOTS * cardEmbedDim : 0;
  if (v4 && (featureVersion !== 4 || modelJson.cardVocabSize !== CARD_EMBED_VOCAB || modelJson.handSlots !== HAND_SLOTS ||
      (modelJson.cardEmbedDim ?? cardEmbedDim) !== cardEmbedDim ||
      ![raw['self_card_emb.weight'], raw['opp_card_emb.weight']].every(table => table?.length === CARD_EMBED_VOCAB &&
        table.every(row => row?.length === cardEmbedDim)) ||
      raw['enc.0.weight'][0]?.length !== selfDim + envDim + 48 + 2 * cardWidth)) {
    throw new Error('Invalid V4 card embedding layout');
  }
  const w = packWeights(raw);
  const selfCardWeights = w['self_card_emb.weight'], oppCardWeights = w['opp_card_emb.weight'];
  const input = new Float32Array(selfDim + envDim + 48 + 2 * cardWidth);
  const encoded = new Float32Array(w['enc.0.bias'].length);
  const xGates = new Float32Array(w['gru.bias_ih_l0'].length);
  const hGates = new Float32Array(w['gru.bias_hh_l0'].length);
  const frameOutput = macro ? undefined : new Float32Array(hiddenDim);
  const sigmoid = value => 1 / (1 + Math.exp(-value));

  function normalize(value, mean, std) {
    // V1 inference matches the legacy JSONL worker's feature rounding.
    const feature = featureVersion === 1 ? Math.fround(Math.round(value * 1e5) / 1e5) : value;
    return Math.fround(feature - mean) / std;
  }

  function forward(self, env, selfAct, oppAct, h, selfCards, oppCards) {
    for (let i = 0; i < selfDim; i++) {
      input[i] = maskPrevInput && i >= 19 && i < 29 ? 0 : normalize(self[i], selfMean[i], selfStd[i]);
    }
    for (let i = 0; i < envDim; i++) {
      input[selfDim + i] = normalize(env[i], envMean[i], envStd[i]);
    }
    if (v4) {
      for (let slot = 0; slot < HAND_SLOTS; slot++) {
        input.set(selfCardWeights[selfCards?.[slot]] ?? selfCardWeights[0], selfDim + envDim + slot * cardEmbedDim);
        input.set(oppCardWeights[oppCards?.[slot]] ?? oppCardWeights[0], selfDim + envDim + cardWidth + slot * cardEmbedDim);
      }
    }
    const offset = selfDim + envDim + 2 * cardWidth;
    input.set(w['self_act_emb.weight'][selfVocab[selfAct] ?? 0], offset);
    const oppToken = fixedOpponent ? (Number.isInteger(oppAct) && oppAct >= 0 && oppAct < 1024 ? oppAct + 1 : 0) :
      (oppVocab[oppAct] ?? 0);
    input.set(w['opp_act_emb.weight'][oppToken], offset + 24);

    linearFlat(input, w['enc.0.weight'], w['enc.0.bias'], encoded);
    siluInPlace(layerNorm(encoded, w['enc.1.weight'], w['enc.1.bias'], encoded));
    linearFlat(encoded, w['gru.weight_ih_l0'], w['gru.bias_ih_l0'], xGates);
    linearFlat(h, w['gru.weight_hh_l0'], w['gru.bias_hh_l0'], hGates);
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
    if (macro) return { macroLogits: linearFlat(output, w['macro_head.weight'], w['macro_head.bias']), output, hNext };
    return {
      dirLogits: linearFlat(output, w['dir_head.weight'], w['dir_head.bias']),
      btnLogits: linearFlat(output, w['btn_head.weight'], w['btn_head.bias']),
      hNext,
    };
  }

  const charId = modelJson.charId ?? 5;
  if(schema==='generic-macro-v2' && modelJson.macroMode!=='generic')
    throw Error('Generic macro schema requires macroMode generic');
  if (modelJson.macroMode==='generic' && (!macro || modelJson.charId==null || featureVersion!==2 || v3 || v4))
    throw Error('Generic macro models require a character ID and V2 features');
  if (!Number.isInteger(charId) || charId < 0 || charId >= 20) throw Error('Invalid model charId');
  const result = { forward, arch:'gru', charId, hiddenDim, delay, maskPrevInput:Boolean(modelJson.maskPrevInput),
    featureVersion, useActionMask, version: modelJson.version ?? 'model' };
  if (!macro) return result;
  const delayInput = new Float32Array(hiddenDim + 32);
  const delayHidden = new Float32Array(w['delay_head.0.bias'].length);
  return { ...result, arch: 'gru_macro', selfDim, envDim, v3, ...(v4 ? {v4, cardVocabSize: CARD_EMBED_VOCAB, handSlots: HAND_SLOTS} : {}),
    macroMode:modelJson.macroMode, macroSchema:v4 ? MACRO_V4_SCHEMA : v3 ? MACRO_V3_SCHEMA : schema, myonDeliveryGate: modelJson.myonDeliveryGate ?? (v3 || v4),
    delayLogits(output, macroId) {
      delayInput.set(output);
      delayInput.set(w['macro_emb.weight'][macroId], hiddenDim);
      const z = linearFlat(delayInput, w['delay_head.0.weight'], w['delay_head.0.bias'], delayHidden);
      for (let i = 0; i < z.length; i++) z[i] = z[i] * 0.5 * (1 + erf(z[i] / Math.SQRT2));
      return linearFlat(z, w['delay_head.2.weight'], w['delay_head.2.bias']);
    },
  };
}

function erf(x) {
  // Abramowitz and Stegun 7.1.26. Absolute error below 1.5e-7.
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const polynomial = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x));
}

export async function loadModel(path) {
  const { readFile } = await import('node:fs/promises');
  const model = JSON.parse(await readFile(path, 'utf8'));
  return decodeModel(model, async base => {
    const { dirname, resolve } = await import('node:path');
    return loadModel(resolve(dirname(path), base));
  });
}

export async function decodeModel(model, loadBase) {
  if (model.arch === 'gru_macro') {
    if ((model.actionRepeat ?? 1) !== 1 || (model.delay ?? 0) !== 0) throw new Error('Macro policies require one engine tick per word and causal observations');
    const policy = loadGRUPolicy(model);
    return { ...policy, actionRepeat: 1, actionableDecisions: model.actionableDecisions ?? (policy.v3 || policy.v4 || policy.macroMode==='generic'),
      holdCadence: model.holdCadence, skipForcedObservation: Boolean(model.skipForcedObservation),
      macroRuntime: await import(policy.macroMode==='generic'?'./generic-macros.mjs':'./macros.mjs') };
  }
  if (model.arch === 'youmu-2c-jump') {
    const base = await loadBase(model.base);
    if (base.featureVersion !== 2 || base.actionRepeat !== 1) throw new Error('2C controller requires a 60 Hz V2 policy');
    return { ...base, version: model.version, twoCJump: model };
  }
  const policy = model.arch === 'gru' ? loadGRUPolicy(model) : loadPolicy(model);
  return { ...policy, actionRepeat: model.actionRepeat ?? 1 };
}

export function createAgent(policy, {
  side, rng, actionRepeat = policy.actionRepeat ?? 1, temp, btnTemp,
  delayTemp, sampleBtns = true, btnThresh = 0.5, data, advanceOptions,
}) {
  if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
    throw new Error('actionRepeat must be a positive integer');
  }
  if (policy.arch === 'gru_macro') {
    if (actionRepeat !== 1) throw new Error('Macro policies require actionRepeat=1');
    return createMacroAgent(policy, { side, rng, temp: temp ?? 0.5, delayTemp: delayTemp ?? temp ?? btnTemp ?? 0.5,
      data, advanceOptions });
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
        const result = h === null
          ? policy.forward(selfHist, envHist, selfActHist, oppActHist)
          : policy.forward(selfHist[frame], envHist[envFrame], selfAct, oppActHist[envFrame], h);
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

function sampleMasked(logits, allowed, temp, rng) {
  let best = -1, count = 0;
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
  for (let i = 0; i < logits.length; i++) if (allowed(i)) sum += Math.exp((logits[i] - peak) / temp);
  let draw = rng() * sum;
  for (let i = 0; i < logits.length; i++) {
    if (!allowed(i)) continue;
    best = i;
    draw -= Math.exp((logits[i] - peak) / temp);
    if (draw < 0) return i;
  }
  return best;
}

function createMacroAgent(policy, { side, rng, temp, delayTemp, data, advanceOptions }) {
  const { createCancelClock, createMacroExecutor, extractMacroMasks, extractMacroExtraFeatures, hasMacroDecision, MACRO_COUNT,
    MACRO_EXTRA_DIM, DELAY_BUCKETS } = policy.macroRuntime;
  const actionable = policy.actionableDecisions;
  const v3 = policy.v3 || !!policy.v4;
  const options = { data, charId:policy.charId, actionable, advanceOptions, v3, v4:policy.v4, myonDeliveryGate: policy.myonDeliveryGate, macroMask: new Uint8Array(MACRO_COUNT), delayMask: new Uint8Array(MACRO_COUNT) };
  const executorOptions = { ...options, side, exactHold: v3, holdCadence: policy.holdCadence };
  let executor = createMacroExecutor(executorOptions);
  const clock = v3 && createCancelClock();
  let hidden = new Float32Array(policy.hiddenDim);
  const self = new Float32Array(policy.selfDim ?? SELF_DIM_V2 + MACRO_EXTRA_DIM);
  let previous, previousWord, observingForced = false;
  const agent = { dir9: 0, buttons6: 0, selfAction: 0, macroDecisions: 0, macroCounts: new Uint32Array(MACRO_COUNT),
    attackCardChoices: 0, cancelDelayCounts: new Uint32Array(DELAY_BUCKETS.length), multiCancelDelayCounts: new Uint32Array(DELAY_BUCKETS.length),
    word(state) {
      if (state === previous) return previousWord;
      if (previous && (state.currentRound !== previous.currentRound || state.frame < previous.frame)) {
        executor = createMacroExecutor(executorOptions);
        hidden.fill(0);
        observingForced = false;
      }
      const player = state.players[side];
      agent.selfAction = player.actionId;
      if (clock) options.cancelContactAge = clock(state, side);
      if (executor.needsDecision(state)) {
        const masks = extractMacroMasks(state, side, options);
        const { macroMask, delayMask } = masks;
        const forced = actionable && !hasMacroDecision(state, side, masks);
        if (!forced || !observingForced && !policy.skipForcedObservation) {
          self.set(extractSelfFeaturesV2(state, side));
          self.set(extractMacroExtraFeatures(state, side, options), SELF_DIM_V2);
          const cards = policy.v4 ? extractHandCardTokens(state, side) : null;
          const result = policy.forward(self, macroEnvFeatures(state, side, policy.envDim ?? ENV_DIM_V2, data),
            player.actionId, state.players[1 - side].actionId, hidden, cards?.selfCards, cards?.oppCards);
          hidden = result.hNext;
          if (!forced) {
            const macroId = sampleMasked(result.macroLogits, i => macroMask[i] !== 0, temp, rng);
            const bits = delayMask[macroId];
            const index = bits === 1 ? 0 : sampleMasked(policy.delayLogits(result.output, macroId),
              i => (bits & (1 << i)) !== 0, delayTemp, rng);
            executor.startMacro(state, macroId, DELAY_BUCKETS[index]);
            agent.macroDecisions++;
            agent.macroCounts[macroId]++;
            if (macroId === 51 && player.hand.cards[0]?.id >= 100) agent.attackCardChoices++;
            if (masks.isCancelContext && macroId >= 5 && macroId !== 52 && macroId !== 53) {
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
