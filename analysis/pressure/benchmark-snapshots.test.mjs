import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { heldOutRows } from './benchmark-snapshots.mjs';

const { benchmarkSets } = await import('../../ml/replay-sets.mjs');
const root = fileURLToPath(
  new URL('../../output/external-replays/soku-top10-high/', import.meta.url),
);
const manifest = JSON.parse(await readFile(join(root, 'manifest.json'), 'utf8'));

test('the 550-replay manifest keeps the baseline held-out sets and ordered snapshot keys', async () => {
  const baselineUrl = new URL(
    '../../output/analysis/pressure-benchmark-baseline.json',
    import.meta.url,
  );
  const { snapshots } = JSON.parse(await readFile(baselineUrl, 'utf8'));
  const baselineSets = new Set(snapshots.map((key) => key.set));

  assert.equal(baselineSets.size, 14);
  assert.equal(snapshots.length, 80);

  const { rows, snapshotKeys } = await heldOutRows(root, manifest, []);
  assert.deepEqual(new Set(rows.map((row) => row.set)), baselineSets);
  assert.deepEqual(
    rows,
    manifest.replays.filter((row) => baselineSets.has(row.set)),
  );
  assert.deepEqual(snapshotKeys, snapshots);
});

test('null and missing baselines fall back to the dynamic split', async () => {
  const smallManifest = { replays: manifest.replays.slice(0, 12) };
  const sets = benchmarkSets(smallManifest.replays);
  const expected = smallManifest.replays.filter((row) => sets.has(String(row.set)));
  assert.ok(expected.length > 0 && expected.length < smallManifest.replays.length);

  for (const baselinePath of [null, join(root, 'missing-pressure-benchmark-baseline.json')]) {
    const { rows, snapshotKeys } = await heldOutRows(root, smallManifest, [], baselinePath);
    assert.deepEqual(rows, expected);
    assert.equal(snapshotKeys, null);
  }
});
