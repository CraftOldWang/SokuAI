import { test } from 'node:test';
import assert from 'node:assert/strict';
import { excludeWeb, trGroup, skillCards, archive } from '../../tools/build-training-manifest.ts';
import { excluded, type Fence } from '../../ml/datasets/snapshots/replay-filter.ts';
const rows = ['a', 'b', 'c'].map((id, i) => ({
  id,
  file: id + '.rep',
  set: 's' + i,
  source: 'web',
  bytes: i + 1,
  characters: [1, 5],
  oppId: 1,
}));
test('exclude whole set and size before reading any selection', () => {
  const f: Fence = {
    sets: new Set(),
    sizes: new Set(),
    ids: new Set(),
    hashes: new Set(),
    modern: rows,
  };
  excludeWeb(f, [...rows, { ...rows[1], set: 's0' }], new Set(['s0']), false);
  assert.equal(excluded({ file: 'copy.rep', bytes: 2 }, f), true);
  assert.equal(excluded(rows[2], f), false);
  excludeWeb(f, rows, new Set(), true);
  assert.equal(excluded({ file: 'elsewhere.rep', bytes: 3 }, f), true);
  assert.equal(trGroup('x/20100520_1.rep'), trGroup('x/100520_3.rep'));
  assert.notEqual(trGroup('x/20100520_1.rep'), trGroup('x/20100521_1.rep'));
});

test('skill substitutions preserve multiplicity and traversal rejects protected paths before IO', () => {
  assert.equal(skillCards([203, 105, 11, 103, 105, 200, 199]), '103,105,105,199');
  assert.equal(skillCards([100, 103, 104, 105, 108, 200], 5), '104,105,108');
  assert.throws(() => archive('synthetic/HELD-OUT').next(), /Protected/);
});
