import assert from 'node:assert/strict';
import test from 'node:test';
import { ENV_DIM, SELF_DIM } from '../ml/features.mjs';
import { loadGRUPolicy, loadPolicy } from '../ml/policy-runtime.mjs';

const vector = (size, value = 0) => Array(size).fill(value);
const matrix = (rows, cols) => Array.from({length: rows}, (_, row) =>
  Array.from({length: cols}, (_, col) => Math.fround(((row * 7 + col * 3) % 11 - 5) / 15)));

function fixture(selfDim, envDim) {
  return { selfDim, envDim, selfMean: vector(selfDim), selfStd: vector(selfDim, 1),
    envMean: vector(envDim), envStd: vector(envDim, 1), selfVocab: {7: 1}, oppVocab: {11: 1}, delay: 0 };
}

function addLinear(weights, name, rows, cols) {
  weights[`${name}.weight`] = matrix(rows, cols);
  weights[`${name}.bias`] = vector(rows, 0.1);
}

function addNorm(weights, name, size) {
  weights[`${name}.weight`] = vector(size, 1);
  weights[`${name}.bias`] = vector(size, 0.15);
}

test('V1 MLP preserves dot product order, non-float32 bias, tails and previous outputs', () => {
  const json = { ...fixture(SELF_DIM, ENV_DIM), historyOffsets: [0], weights: {} };
  const w = json.weights;
  w['self_act_emb.weight'] = matrix(2, 16);
  w['opp_act_emb.weight'] = matrix(2, 16);
  addLinear(w, 'fc1', 5, SELF_DIM + ENV_DIM + 32);
  addLinear(w, 'fc2', 7, 5);
  addLinear(w, 'fc3', 9, 7);
  addLinear(w, 'dir_head', 9, 9);
  addLinear(w, 'btn_head', 6, 9);
  addNorm(w, 'ln1', 5);
  addNorm(w, 'ln2', 7);
  const own = new Float32Array(SELF_DIM).fill(0.75);
  const env = new Float32Array(ENV_DIM).fill(-0.25);
  const policy = loadPolicy(json);
  const first = policy.forward([own], [env], [7], [11]);

  function linear(x, name) {
    return Float32Array.from(w[`${name}.weight`], (row, r) =>
      row.reduce((sum, value, c) => sum + value * x[c], w[`${name}.bias`][r]));
  }
  function norm(x, name) {
    const mean = x.reduce((a, b) => a + b, 0) / x.length;
    const variance = x.reduce((a, b) => a + (b - mean) * (b - mean), 0) / x.length;
    const inv = 1 / Math.sqrt(variance + 1e-5);
    return x.map((v, i) => (v - mean) * inv * w[`${name}.weight`][i] + w[`${name}.bias`][i]);
  }
  const silu = x => x.map(v => v / (1 + Math.exp(-v)));
  const input = Float32Array.of(...own, ...env, ...w['self_act_emb.weight'][1], ...w['opp_act_emb.weight'][1]);
  const fc1 = silu(norm(linear(input, 'fc1'), 'ln1'));
  const fc2 = silu(norm(linear(fc1, 'fc2'), 'ln2'));
  const fc3 = silu(linear(fc2, 'fc3'));
  const second = policy.forward([own.fill(0.25)], [env], [0], [11]);
  assert.notStrictEqual(first.dirLogits, second.dirLogits);
  assert.notStrictEqual(first.btnLogits, second.btnLogits);
  assert.deepEqual(first.dirLogits, linear(fc3, 'dir_head'));
  assert.deepEqual(first.btnLogits, linear(fc3, 'btn_head'));
});

test('macro forward state and delay logits survive interleaved calls to one policy', () => {
  const json = { ...fixture(77, 91), arch: 'gru_macro', macroMode: 'generic', macroSchema: 'generic-macro-v2',
    featureVersion: 2, charId: 2, hiddenDim: 5,
    oppVocab: Object.fromEntries(Array.from({length: 1024}, (_, i) => [i, i + 1])), weights: {} };
  const w = json.weights;
  w['self_act_emb.weight'] = matrix(2, 24);
  w['opp_act_emb.weight'] = matrix(1025, 24);
  w['macro_emb.weight'] = matrix(55, 32);
  w['gru.weight_ih_l0'] = matrix(15, 7);
  w['gru.weight_hh_l0'] = matrix(15, 5);
  w['gru.bias_ih_l0'] = vector(15, Math.fround(0.1));
  w['gru.bias_hh_l0'] = vector(15, Math.fround(0.2));
  addLinear(w, 'enc.0', 7, 77 + 91 + 48);
  addLinear(w, 'macro_head', 55, 5);
  addLinear(w, 'delay_head.0', 7, 5 + 32);
  addLinear(w, 'delay_head.2', 6, 7);
  addNorm(w, 'enc.1', 7);
  addNorm(w, 'out_ln', 5);
  const policy = loadGRUPolicy(json);
  const own = new Float32Array(77).fill(0.5), env = new Float32Array(91);
  const h = new Float32Array(5).fill(0.25);
  const first = policy.forward(own, env, 7, 11, h);
  const original = structuredClone(first);
  const delay = policy.delayLogits(first.output, 3);
  const originalDelay = delay.slice();
  const second = policy.forward(own.fill(0.75), env, 0, 3, first.hNext);
  const nextDelay = policy.delayLogits(second.output, 4);
  assert.deepEqual(h, new Float32Array(5).fill(0.25));
  for (const key of ['hNext', 'output', 'macroLogits']) assert.notStrictEqual(first[key], second[key]);
  assert.notStrictEqual(first.hNext, h);
  assert.notStrictEqual(delay, nextDelay);
  assert.deepEqual(first, original);
  assert.deepEqual(delay, originalDelay);
  assert.deepEqual(policy.delayLogits(first.output, 3), originalDelay);
});
