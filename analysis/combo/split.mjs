import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { baselinePath, manifestPath } from '../pressure/training-snapshot-pool.mjs';

export const highRoot = dirname(fileURLToPath(manifestPath));
export const output = fileURLToPath(new URL('../../output/analysis/', import.meta.url));
export const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

// Read one manifest generation. Pin replay bytes as well as the sets, so later
// additions to a held set never enlarge the benchmark or enter the training pool.
export async function readSplit() {
  const [manifest, baseline, pins] = await Promise.all([
    readJson(manifestPath), readJson(baselinePath), readJson(new URL('./held-out-replays.json', import.meta.url))
  ]);
  const sets = new Set(baseline.snapshots.map(s => String(s.set)));
  assert.equal(sets.size, 14);
  assert.deepEqual(new Set(pins.map(p => String(p.set))), sets);
  const pinnedIds=new Set(pins.map(p=>p.id));
  const rows = manifest.replays.filter(r => r.verified?.ok === true);
  const byId = new Map(rows.map(r => [r.id, r]));
  assert.equal(byId.size, rows.length, 'Duplicate validated replay ID');
  for (const s of baseline.snapshots) {
    const r = byId.get(s.replay);
    assert.ok(pinnedIds.has(s.replay) && r && String(r.set) === String(s.set) && r.oppId === s.opponent, s.replay);
  }
  for (const row of rows) {
    assert.ok(row.id && row.set != null, 'Missing replay provenance');
    row.sha256 = sha256(await readFile(resolve(highRoot, row.file)));
  }
  const benchmark = pins.map(p => {
    const r = byId.get(p.id);
    assert.ok(r && String(r.set) === String(p.set) && r.sha256 === p.sha256, 'Changed held-out replay ' + p.id);
    return r;
  });
  assert.equal(new Set(benchmark.map(r => r.sha256)).size, 27);
  assert.equal(benchmark.length, 27);
  const held = rows.filter(r => sets.has(String(r.set)));
  const ids = new Set(held.map(r => r.id)), hashes = new Set(held.map(r => r.sha256));
  const overlaps = r => sets.has(String(r.set)) || ids.has(r.id) || hashes.has(r.sha256);
  return {sets, ids, hashes, overlaps, benchmark, byId, validated:rows.length, train:rows.filter(r => !overlaps(r))};
}
