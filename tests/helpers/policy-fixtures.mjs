const vector = (size, value = 0) => Array(size).fill(value);
const matrix = (rows, cols) =>
  Array.from({ length: rows }, (_, row) =>
    Array.from({ length: cols }, (_, col) => Math.fround((((row * 7 + col * 3) % 11) - 5) / 15)),
  );

function fixture(selfDim, envDim) {
  return {
    selfDim,
    envDim,
    selfMean: vector(selfDim),
    selfStd: vector(selfDim, 1),
    envMean: vector(envDim),
    envStd: vector(envDim, 1),
    selfVocab: { 7: 1 },
    oppVocab: { 11: 1 },
    delay: 0,
  };
}

function addLinear(weights, name, rows, cols) {
  weights[`${name}.weight`] = matrix(rows, cols);
  weights[`${name}.bias`] = vector(rows, 0.1);
}

function addNorm(weights, name, size) {
  weights[`${name}.weight`] = vector(size, 1);
  weights[`${name}.bias`] = vector(size, 0.15);
}

function recurrentFixture({ cards = false, charId = 2, kind = 'generic' } = {}) {
  const frame = kind === 'frame';
  const youmu = kind === 'youmu';
  const v4 = youmu && cards;
  const selfDim = frame ? 61 : v4 ? 138 : youmu ? 100 : cards ? 115 : 77;
  const envDim = frame ? 71 : v4 ? 190 : youmu ? 102 : 91;
  const json = {
    ...fixture(selfDim, envDim),
    delayBuckets: Array.from({ length: 16 }, (_, i) => i),
    arch: frame ? 'gru' : 'gru_macro',
    ...(kind === 'generic' ? { macroMode: 'generic' } : {}),
    macroSchema: frame
      ? undefined
      : youmu
        ? v4
          ? 'youmu-allchar-macro-v4'
          : 'youmu-allchar-macro-v3'
        : cards
          ? 'generic-macro-v3'
          : 'generic-macro-v2',
    featureVersion: v4 ? 4 : youmu || cards ? 3 : 2,
    charId,
    hiddenDim: 5,
    oppVocab: Object.fromEntries(Array.from({ length: 1024 }, (_, i) => [i, i + 1])),
    weights: {},
  };
  const w = json.weights;
  w['self_act_emb.weight'] = matrix(2, 24);
  w['opp_act_emb.weight'] = matrix(1025, 24);
  w['macro_emb.weight'] = matrix(55, 32);
  w['gru.weight_ih_l0'] = matrix(15, 7);
  w['gru.weight_hh_l0'] = matrix(15, 5);
  w['gru.bias_ih_l0'] = vector(15, Math.fround(0.1));
  w['gru.bias_hh_l0'] = vector(15, Math.fround(0.2));
  if (cards) {
    Object.assign(json, {
      cardVocabSize: 257,
      cardEmbedDim: 8,
      handSlots: 5,
      actionableDecisions: true,
    });
    for (const side of ['self', 'opp']) {
      w[`${side}_card_emb.weight`] = matrix(257, 8);
      w[`${side}_card_emb.weight`][0].fill(0);
    }
  }
  addLinear(w, 'enc.0', 7, json.selfDim + json.envDim + 48 + (cards ? 80 : 0));
  if (frame) {
    addLinear(w, 'dir_head', 9, 5);
    addLinear(w, 'btn_head', 6, 5);
  }
  addLinear(w, 'macro_head', 55, 5);
  addLinear(w, 'delay_head.0', 7, 5 + 32);
  addLinear(w, 'delay_head.2', 16, 7);
  addNorm(w, 'enc.1', 7);
  addNorm(w, 'out_ln', 5);
  return json;
}

export { vector, matrix, fixture, addLinear, addNorm, recurrentFixture };
