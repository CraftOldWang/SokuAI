// 链路五 · 为教练基线筛选录像，隔离留出集、校验文件，再按角色和比赛组安排抽样顺序。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { open, readFile, readdir, stat } from 'node:fs/promises';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { CLASSIC_REPLAY_ROOT, resolveReplayPath } from '../../ml/replay-io.mjs';
export const root = resolve(import.meta.dirname, '../..');
export const archive = CLASSIC_REPLAY_ROOT;
export const out = join(root, 'output/analysis');
export const names = { 0: 'Reimu', 2: 'Sakuya', 5: 'Youmu', 6: 'Remilia', 7: 'Yuyuko', 13: 'Iku' };
export const json = async (p) => JSON.parse(await readFile(p, 'utf8'));
export const sha = (b) => createHash('sha256').update(b).digest('hex');
export const tutorial = (p) => /(?:^|[/\\])其他[/\\]04 wiki攻略心得(?:[/\\]|$)/iu.test(p);
const rel = (p) => relative(root, p).replaceAll('\\', '/');
export async function loadFence(exclusionPath = (name) => join(root, 'benchmarks/held-out', name)) {
  const dir = join(root, 'data/web-collect-rep');
  const [pins, pressure, combo, dirs] = await Promise.all([
    json(exclusionPath('held-out-replays.json')),
    json(exclusionPath('pressure-benchmark-baseline.json')),
    json(exclusionPath('combo-benchmark-baseline.json')),
    readdir(dir),
  ]);
  const sources = await Promise.all(
    dirs.sort().map(async (source) => {
      const base = join(dir, source);
      return (await json(join(base, 'manifest.json'))).replays.map((row) => ({
        ...row,
        source,
        file: rel(resolve(base, row.file)),
      }));
    }),
  );
  return buildFence(pins, pressure, combo, sources.flat());
}
export function buildFence(pins, pressure, combo, modern) {
  const sets = new Set(),
    ids = new Set(),
    hashes = new Set(),
    sizes = new Set();
  assert.ok(
    pins.length && pressure.snapshots.length && combo.heldReplays.length && combo.snapshots.length,
  );
  for (const set of combo.heldSets) sets.add(String(set));
  for (const p of [...pins, ...pressure.snapshots, ...combo.heldReplays, ...combo.snapshots]) {
    assert.ok(p.set != null && (p.id || p.replay));
    sets.add(String(p.set));
    ids.add(p.replay ?? p.id);
    if (p.sha256) hashes.add(p.sha256);
    const bytes = p.bytes ?? p.size;
    if (bytes != null) {
      assert.ok(Number.isSafeInteger(bytes) && bytes > 0);
      sizes.add(bytes);
    }
  }
  for (const r of modern) if (sets.has(String(r.set))) ids.add(r.id);
  for (const id of ids) {
    const matches = modern.filter((r) => r.id === id);
    assert.ok(matches.length, 'No size pin for ' + id);
    for (const r of matches) {
      assert.ok(Number.isSafeInteger(r.bytes) && r.bytes > 0);
      sizes.add(r.bytes);
    }
  }
  for (const p of [...pins, ...combo.heldReplays]) {
    assert.match(p.sha256, /^[a-f0-9]{64}$/);
    assert.ok(
      modern.some((r) => r.id === p.id && String(r.set) === String(p.set)),
      'Missing pinned identity ' + p.id,
    );
  }
  assert.deepEqual(
    new Set(pins.map((p) => String(p.set))),
    new Set(pressure.snapshots.map((p) => String(p.set))),
  );
  return { sets, ids, hashes, sizes, modern };
}
export function excluded(r, fence) {
  return (
    tutorial(r.file) ||
    fence.sets.has(String(r.set)) ||
    fence.ids.has(r.id) ||
    fence.ids.has(basename(r.file, '.rep')) ||
    fence.sizes.has(r.bytes) ||
    fence.hashes.has(r.sha256)
  );
}
// Size is a conservative pre-read exclusion even for renamed, byte-identical copies.
export async function safeRead(r, fence, headerOnly = false) {
  if (excluded(r, fence)) return null;
  const file = resolveReplayPath(root, r.file);
  const metadata = await stat(file);
  // 读取载荷前先核对磁盘大小，防止换名的留出录像被采入。
  if (fence.sizes.has(metadata.size) || (r.bytes != null && r.bytes !== metadata.size)) return null;
  const handle = await open(file, 'r');
  try {
    const verified = await handle.stat(),
      size = verified.size;
    if (!verified.isFile() || fence.sizes.has(size) || (r.bytes != null && size !== r.bytes))
      return null;
    if (headerOnly) {
      const b = Buffer.alloc(Math.min(size, 2100));
      await handle.read(b, 0, b.length, 0);
      if (b.length < 30 || b.readUInt32LE() !== 210) return null;
      const pos = 23 + 2 * b.readUInt32LE(16);
      return pos < b.length ? { bytes: size, characters: [b[14], b[pos]] } : null;
    }
    const bytes = await handle.readFile(),
      digest = sha(bytes);
    assert.equal(bytes.length, size);
    assert.ok(!fence.hashes.has(digest), 'Holdout size fence inconsistent');
    if (r.sha256) assert.equal(digest, r.sha256);
    return { bytes, digest };
  } finally {
    await handle.close();
  }
}
function rank(r) {
  return sha('coach-pro-v1/' + r.file);
}
function ranked(rows) {
  return rows
    .map((r) => [rank(r), r])
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map((x) => x[1]);
}
export async function candidates(fence) {
  const seen = new Set(),
    modern = [],
    screening = {
      modernRepeatedId: 0,
      modernUnverified: 0,
      modernFence: 0,
      classicProbes: 0,
      classicHeaderOrFenceRejected: 0,
      classicOtherCharacters: 0,
    };
  for (const r of ranked(fence.modern)) {
    if (!r.verified?.ok) {
      screening.modernUnverified++;
      continue;
    }
    if (excluded(r, fence)) {
      screening.modernFence++;
      continue;
    }
    if (seen.has(r.id)) {
      screening.modernRepeatedId++;
      continue;
    }
    seen.add(r.id);
    modern.push(r);
  }
  const paths = [],
    dirs = [archive];
  let tutorialExcluded = 0;
  while (dirs.length) {
    const dir = dirs.pop();
    for (const e of await readdir(dir, { withFileTypes: true })) {
      const p = join(dir, e.name);
      if (e.isDirectory()) dirs.push(p);
      else if (e.isFile() && /\.rep$/i.test(e.name)) {
        if (tutorial(p)) tutorialExcluded++;
        else paths.push({ file: rel(p), source: 'classic' });
      }
    }
  }
  const classic = [];
  // Random filenames first, then sample round-robin by actual opponent and set.
  for (const r of ranked(paths).slice(0, 12000)) {
    screening.classicProbes++;
    const h = await safeRead(r, fence, true);
    if (!h || !h.characters.every((id) => id < 20)) {
      screening.classicHeaderOrFenceRejected++;
      continue;
    }
    if (h.characters.some((id) => Object.hasOwn(names, id)))
      classic.push({ ...r, ...h, id: r.file });
    else screening.classicOtherCharacters++;
  }
  return {
    modern,
    classic,
    screening,
    tutorialExcluded,
    archiveFiles: paths.length + tutorialExcluded,
  };
}
export function stratified(rows, char) {
  const groups = new Map();
  for (const r of rows) {
    const side = r.characters.findIndex(
      (id, s) => id === char && (r.source === 'classic' || r.ratings?.[s] >= 2300),
    );
    if (side < 0) continue;
    const opp = r.characters[1 - side],
      group = groups.get(opp) ?? [];
    groups.set(opp, group);
    group.push({ row: r, side, opp });
  }
  for (const group of groups.values()) {
    const seen = new Map();
    for (const x of group) {
      const key = x.row.set ?? dirname(x.row.file);
      x.setRank = seen.get(key) ?? 0;
      seen.set(key, x.setRank + 1);
    }
    group.sort((a, b) => a.setRank - b.setRank);
  }
  const queues = [...groups.values()],
    result = [];
  for (let i = 0; queues.some((q) => i < q.length); i++)
    for (const q of queues) if (q[i]) result.push(q[i]);
  return result;
}
