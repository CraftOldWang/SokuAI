// V4.2 历史专项基准入口。
// 评估检查点并写出压制、连段、受身及留出核验结果。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';

const root = 'output/analysis/';
const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
const stem = 'youmu_ppo_macro_v4_2';
const paths = [stem, stem + '_final'].map((name) => resolve(inferenceModelPath(name)));
const pressure = await import('./pressure/eval-pressure-benchmark.mjs');
const combo = await import('./combo/eval-combo-benchmark.mjs');
const tech = await import('./tech-catch/eval-tech-benchmark.mjs');
const old = Object.fromEntries(
  await Promise.all(
    ['pressure', 'combo', 'tech-catch'].map(async (kind) => [
      kind,
      await json(root + kind + '-benchmark-v4-1.json'),
    ]),
  ),
);
const pools = await Promise.all(
  [
    'pressure-train-snapshots-top10',
    'combo-train-snapshots-v4-top10',
    'specialist-train-snapshots-top10',
  ].map(async (name) => [name, await json(root + name + '.json')]),
);
const held = Object.values(old).flatMap((report) => report.snapshots);
const heldSets = new Set([
  ...held.map((row) => String(row.set)),
  ...old.combo.heldSets.map(String),
  ...old['tech-catch'].heldSets.map(String),
]);
const heldIds = new Set([
  ...held.map((row) => row.replay),
  ...old.combo.heldReplays.map((row) => row.id),
  ...old['tech-catch'].heldReplays.map((row) => row.id),
]);
const overlap = (rows) =>
  rows.filter((row) => heldSets.has(String(row.set)) || heldIds.has(row.replay ?? row.id));
const leakage = Object.fromEntries(
  pools.map(([name, { snapshots }]) => {
    assert.deepEqual(
      overlap(snapshots).map(({ replay, set }) => ({ replay, set })),
      [],
      name,
    );
    return [name, { snapshots: snapshots.length, overlap: 0 }];
  }),
);
const pressurePin = resolve(root + 'pressure-benchmark-v4-1.json');
const pressureOut = resolve(root + 'pressure-benchmark-v4-2');
const verifyOnly = process.argv.includes('--verify-only');
if (!verifyOnly) {
  await pressure.run({
    paths,
    baselinePath: pressurePin,
    out: pressureOut,
    humanBandsPath: resolve('benchmarks/baselines/human-elo-pressure-bands.json'),
  });
  await tech.run({ modelPaths: paths, out: resolve(root + 'tech-catch-benchmark-v4-2') });
}
const combined = verifyOnly
  ? await json(root + 'combo-benchmark-v4-2.json')
  : await combo.run(paths, { save: false, pinned: old.combo.snapshots, audit: true });
const reports = {
  pressure: await json(pressureOut + '.json'),
  combo: combined,
  'tech-catch': await json(root + 'tech-catch-benchmark-v4-2.json'),
};
for (const [kind, report] of Object.entries(reports)) {
  for (const key of [
    'snapshots',
    'heldSets',
    'heldReplays',
    'seed',
    'horizon',
    'version',
    'protocol',
  ])
    assert.deepEqual(report[key], old[kind][key], kind + '.' + key);
  for (const [index, path] of paths.entries())
    report.models[index].sha256 = createHash('sha256')
      .update(await readFile(path))
      .digest('hex');
  await writeFile(root + kind + '-benchmark-v4-2.json', JSON.stringify(report, null, 2) + '\n');
}
await writeFile(root + 'combo-benchmark-v4-2.md', combo.markdown(combined));
const corpus = 'data/web-collect-rep/soku-top10-high/';
const manifest = await json(corpus + 'manifest.json');
const byId = new Map(manifest.replays.map((row) => [row.id, row]));
const hash = (file) =>
  readFile(file).then((bytes) => createHash('sha256').update(bytes).digest('hex'));
const heldById = new Map(old['tech-catch'].heldReplays.map((row) => [row.id, row.sha256]));
assert.deepEqual([...heldIds].sort(), [...heldById.keys()].sort());
const heldHashes = new Set(heldById.values());
for (const [id, sha] of heldById) assert.equal(await hash(corpus + byId.get(id).file), sha, id);
const bc = await json('output/ml-data/youmu-top10-high1500-macro-v4/meta.json');
const training = new Set([
  ...bc.replayIds,
  ...pools.flatMap(([, pool]) => pool.snapshots.map((r) => r.replay)),
]);
for (const id of training) {
  const row = byId.get(id);
  assert.ok(row, id);
  assert.equal(heldSets.has(String(row.set)), false, id);
  assert.equal(heldIds.has(id), false, id);
  assert.equal(heldHashes.has(await hash(corpus + row.file)), false, id);
}
await writeFile(
  root + 'ppo-macro-v4-2-holdout.json',
  JSON.stringify(
    {
      snapshots: [80, 60, 40],
      heldSets: heldSets.size,
      heldReplayIds: heldIds.size,
      verifiedHeldReplayHashes: heldHashes.size,
      trainingSnapshotPools: leakage,
      bcReplayIds: bc.replayIds.length,
      trainingReplaysChecked: training.size,
      replayHashOverlap: 0,
    },
    null,
    2,
  ) + '\n',
);
