import assert from 'node:assert/strict';
import test from 'node:test';
import { pairedStreams } from '../../ml/train/paired-match.ts';

test('paired admission preserves agent streams across swaps and disperses adjacent seeds', () => {
  const draw = (pair: number) => {
    const { match, candidate, target } = pairedStreams(pair);
    return [match / 2 ** 32, candidate(), target()];
  };
  const samples = Array.from({ length: 1024 }, (_, i) => draw(1000107 + i));
  assert.deepEqual(draw(1000107), samples[0]);
  assert.equal(new Set(samples.slice(0, 20).flat()).size, 60);
  for (const column of [0, 1, 2]) {
    const values = samples.map((s) => s[column]);
    assert.ok(Math.max(...values.slice(0, 20)) - Math.min(...values.slice(0, 20)) > 0.65);
    for (let bin = 0; bin < 8; bin++) {
      const n = values.filter((v) => Math.floor(v * 8) === bin).length;
      assert.ok(n > 80 && n < 176);
    }
  }
});
