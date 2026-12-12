import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
// 链路六 · 以压制基准和固定录像清单划分连段训练集与评测集，返回可复用的排除条件。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { baselinePath, manifestPath } from '../../../scenarios/snapshots/provenance.ts';

export const highRoot = dirname(fileURLToPath(manifestPath));
export const output = fileURLToPath(new URL('../../../output/analysis/', import.meta.url));
export async function readJson<T = Record<string, any>>(path: string | URL): Promise<T> {
  return JSON.parse(await readFile(path, 'utf8'));
}
type Manifest = import('../../../scenarios/snapshots/types.ts').ReplaySources;
export const sha256 = (bytes: string | Uint8Array) =>
  createHash('sha256').update(bytes).digest('hex');

// Read one manifest generation. Pin replay bytes as well as the sets, so later
// additions to a held set never enlarge the benchmark or enter the training pool.
export async function readSplit(
  exclusionPath?: typeof import('../../../scenarios/snapshots/provenance.ts').exclusionPath,
) {
  const [manifest, baseline, pins] = await Promise.all([
    readJson<Manifest['manifest']>(manifestPath),
    readJson<Manifest['pressure']>(baselinePath),
    readJson<Manifest['pins']>(
      exclusionPath ? exclusionPath('held-out-replays.json') : partition('held-out-replays.json'),
    ),
  ]);
  const sets = new Set(baseline.snapshots.map((s) => String(s.set)));
  assert.equal(sets.size, 14);
  assert.deepEqual(new Set(pins.map((p) => String(p.set))), sets);
  const pinnedIds = new Set(pins.map((p) => p.id));
  const rows = manifest.replays.filter((r) => r.verified?.ok === true);
  const byId = new Map(rows.map((r) => [r.id, r]));
  assert.equal(byId.size, rows.length, 'Duplicate validated replay ID');
  for (const s of baseline.snapshots) {
    const r = byId.get(s.replay);
    assert.ok(
      pinnedIds.has(s.replay) && r && String(r.set) === String(s.set) && r.oppId === s.opponent,
      s.replay,
    );
  }
  const benchmark = pins.map((p) => {
    const r = byId.get(p.id);
    assert.ok(
      r && String(r.set) === String(p.set) && /^[a-f0-9]{64}$/.test(p.sha256),
      'Invalid held-out pin ' + p.id,
    );
    r.sha256 = p.sha256;
    return r;
  });
  assert.equal(new Set(benchmark.map((r) => r.sha256)).size, 27);
  assert.equal(benchmark.length, 27);
  const held = rows.filter((r) => sets.has(String(r.set)));
  assert.deepEqual(new Set(held.map((row) => row.id)), pinnedIds);
  const ids = new Set(held.map((r) => r.id)),
    hashes = new Set(held.map((r) => r.sha256));
  const sizes = new Set(held.map((row) => row.bytes)),
    excludedIds = new Set();
  // 按比赛组、录像 ID、摘要和字节数排除候选，防止留出录像以另一条记录进入训练集。
  const overlaps = (r: Partial<import('../../../scenarios/snapshots/types.ts').Replay>) =>
    sets.has(String(r.set)) ||
    ids.has(r.id ?? '') ||
    hashes.has(r.sha256) ||
    sizes.has(r.bytes ?? -1) ||
    excludedIds.has(r.id);
  for (const row of rows) {
    assert.ok(
      row.id && row.set != null && Number.isSafeInteger(row.bytes) && row.bytes > 0,
      'Missing replay provenance',
    );
    if (overlaps(row)) continue;
    const path = resolve(highRoot, row.file);
    const { size } = await stat(path);
    if (sizes.has(size)) {
      excludedIds.add(row.id);
      continue;
    }
    assert.equal(size, row.bytes, row.id);
    row.sha256 = sha256(await readFile(path));
  }
  return {
    sets,
    ids,
    hashes,
    overlaps,
    benchmark,
    byId,
    validated: rows.length,
    train: rows.filter((r) => !overlaps(r)),
  };
}
