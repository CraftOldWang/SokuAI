// 链路 2 旧版衣玖对局 BC 参考集脚本：核对妖梦对衣玖的录像、内容摘要和留出集。
// 通过审计后调用 v4 宏导出器，再核对导出录像 ID；--audit-only 只执行审计。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';

const topPath = 'output/external-replays/soku-top10-high/manifest.json';
const ikuPath = 'output/external-replays/soku-iku-high/manifest.json';
const originalPath = 'output/external-replays/soku-cleista/manifest.json';
const report = 'output/analysis/pressure-benchmark-baseline.json';
const basePath = 'output/ml-data/youmu-top10-high1500-macro-v4/meta.json';
const out = 'output/ml-data/youmu-iku-high100-macro-v4';
const json = async (path) => JSON.parse(await readFile(path, 'utf8'));
const absoluteFiles = (manifest, path) =>
  manifest.replays.map((row) => ({ ...row, file: resolve(dirname(path), row.file) }));
const top = absoluteFiles(await json(topPath), topPath);
const original = absoluteFiles(await json(originalPath), originalPath);
const selected = absoluteFiles(await json(ikuPath), ikuPath).filter(
  (row) => row.bucket === 'vs_youmu',
);
const { snapshots } = await json(report);
const held = new Set(snapshots.map((row) => String(row.set)));
const topById = new Map(top.map((row) => [row.id, row]));
assert.equal(held.size, 14);
assert.equal(selected.length, 100);
assert.equal(new Set(selected.map((row) => row.id)).size, 100);
for (const row of snapshots) assert.equal(topById.get(row.replay)?.set, row.set);
const { episodes, replayIds } = await json(basePath);
assert.ok(replayIds.every((id) => topById.has(id) && !held.has(String(topById.get(id).set))));
assert.ok(episodes.every((ep) => !held.has(String(ep.group))));
const hash = async (row) =>
  createHash('sha256')
    .update(await readFile(row.file))
    .digest('hex');
const topHashes = new Set();
const heldHashes = new Set();
for (const row of top) {
  const digest = await hash(row);
  topHashes.add(digest);
  if (held.has(String(row.set))) heldHashes.add(digest);
}
for (const row of original) if (held.has(String(row.set))) heldHashes.add(await hash(row));
for (const id of replayIds) assert.ok(!heldHashes.has(await hash(topById.get(id))), id);
const ikuHashes = new Set();
for (const row of selected) {
  assert.deepEqual(
    [...row.characters].sort((left, right) => left - right),
    [5, 13],
  );
  assert.ok(row.set != null && !held.has(String(row.set)) && !topById.has(row.id), row.id);
  const digest = await hash(row);
  assert.ok(!topHashes.has(digest) && !ikuHashes.has(digest), row.id);
  ikuHashes.add(digest);
}
const sharedSets = new Set(top.map((row) => String(row.set)));
console.log(
  JSON.stringify({
    selected: selected.length,
    heldSets: held.size,
    heldOverlap: 0,
    topReplayOverlap: 0,
    topSharedSetRows: selected.filter((row) => sharedSets.has(String(row.set))).length,
  }),
);
if (process.argv.includes('--audit-only')) process.exit(0);
const manifest = resolve(dirname(ikuPath), 'youmu-bc-reference-selection.json');
await writeFile(
  manifest,
  JSON.stringify({ replays: [...selected, ...top.filter((row) => held.has(String(row.set)))] }),
);
const run = spawnSync(
  process.execPath,
  [
    'ml/export-macro-dataset.mjs',
    '--replays',
    manifest,
    '--schema',
    'v4',
    '--benchmark-report',
    report,
    '--out',
    out,
    '--workers',
    '4',
  ],
  { stdio: 'inherit' },
);
if (run.status !== 0) throw run.error ?? Error(`Macro export exited with ${run.status}`);
const exported = await json(resolve(out, 'meta.json'));
assert.deepEqual([...exported.replayIds].sort(), selected.map((row) => row.id).sort());
