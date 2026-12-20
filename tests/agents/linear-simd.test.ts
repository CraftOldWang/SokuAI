import { migratedActor } from '../helpers/migrated-actor.ts';
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeRng } from '../../agents/random.ts';
import { interleaveRows, linearInterleaved } from '../../agents/neural/kernels.ts';
import { prepareLinear8 } from '../../agents/neural/linear-simd.ts';
import { createAgent, loadModel } from '../../agents/neural/policy.ts';
import { loadMatchData, replayStepper, startMatch, fingerprint } from '../../battle/engine.ts';

test('SIMD preserves double addition order and row layout across layers and calls', (t) => {
  const rng = makeRng(413322);
  const floats = (size: number) => Float32Array.from({ length: size }, () => rng() * 2 - 1);
  assert.equal(prepareLinear8(floats(16), floats(2), 8), undefined);
  assert.equal(prepareLinear8(floats(8), floats(8), 2), undefined);
  for (const [width, rows] of [
    [1, 8],
    [13, 8],
    [33, 16],
    [288, 128],
    [192, 576],
    [256, 768],
    [1148, 256],
  ]) {
    const matrix = floats(width * rows),
      b = floats(rows),
      packed = interleaveRows(matrix, rows);
    const first = prepareLinear8(matrix, b, width),
      second = prepareLinear8(packed, b, width, true);
    if (!first || !second) return t.skip('WebAssembly SIMD unavailable');
    assert.throws(() => first(floats(width + 1)), /width/);
    for (let i = 0; i < 8; i++) {
      const x = floats(width);
      if (i === 1) x.fill(-0);
      if (i === 2) for (let j = 0; j < width; j++) x[j] *= j % 3 === 0 ? 1e15 : 1e-12;
      const expected = linearInterleaved(x, packed, b);
      assert.deepEqual(first(x), expected);
      assert.deepEqual(second(x), expected);
    }
  }
});

test('frozen v5 and generic opponents emit identical sampled inputs with SIMD', async () => {
  const data = await loadMatchData([0, 5]);
  const seed = 72453;
  const old = process.env.SOKU_WASM_SIMD;
  async function trace(enabled: boolean) {
    process.env.SOKU_WASM_SIMD = enabled ? '1' : '0';
    const state = startMatch(data, 5, seed, 14, 0),
      tick = replayStepper(state, data);
    const agents = await Promise.all(
      [
        'models/youmu_ppo_macro_v5_3_final.json',
        'models/reimu_ppo_macro_v3_4_normal_final.json',
      ].map(async (file, i) =>
        createAgent(await loadModel(migratedActor(file)), {
          data,
          side: i === 0 ? 0 : 1,
          rng: makeRng(seed + i),
          temp: 0.55,
          opponentPlannerMode: 'static',
          youmuPlannerMode: 'static',
        }),
      ),
    );
    const words = [];
    for (let k = 0; k < 720; k++) {
      const left = agents[0].word(state, k),
        right = agents[1].word(state, k);
      words.push(left, right);
      tick(left, right);
    }
    return { words, end: fingerprint(state, true) };
  }
  try {
    const control = await trace(false);
    assert.deepEqual(await trace(true), control);
  } finally {
    if (old === undefined) delete process.env.SOKU_WASM_SIMD;
    else process.env.SOKU_WASM_SIMD = old;
  }
});

for (const failure of ['ENOENT', 'EACCES', 'invalid', 'Memory', 'Instance', 'missing export']) {
  test('SIMD falls back once on ' + failure, async (t) => {
    const { prepareLinear8: prepare } = await import(
      '../../agents/neural/linear-simd.ts?failure=' + encodeURIComponent(failure)
    );
    const warn = t.mock.method(console, 'warn', () => {});
    function fail(): never {
      throw new Error(failure);
    }
    if (failure === 'Memory' || failure === 'Instance') {
      t.mock.method(WebAssembly, failure, fail);
    } else if (failure === 'missing export') {
      t.mock.method(fs, 'readFileSync', () => Buffer.from('0061736d01000000', 'hex'));
    } else {
      t.mock.method(fs, 'readFileSync', failure === 'invalid' ? () => Buffer.alloc(2) : fail);
    }
    for (let i = 0; i < 2; i++)
      assert.equal(prepare(new Float32Array(8), new Float32Array(8), 1), undefined);
    assert.equal(warn.mock.callCount(), 1);
  });
}
