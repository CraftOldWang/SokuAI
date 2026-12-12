import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
// 链路五 · 为教练基线筛选录像，隔离留出集、校验文件，再按角色和比赛组安排抽样顺序。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { open, readFile, readdir, stat } from 'node:fs/promises';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { CLASSIC_REPLAY_ROOT, resolveReplayPath } from '../replay-io.ts';
export const root = resolve(import.meta.dirname, '../../..');
export const archive = CLASSIC_REPLAY_ROOT;
export const out = join(root, 'output/analysis');
export const names: Record<number, string> = {
  0: 'Reimu',
  2: 'Sakuya',
  5: 'Youmu',
  6: 'Remilia',
  7: 'Yuyuko',
  13: 'Iku',
};
export const json = async (p: string | URL) => JSON.parse(await readFile(p, 'utf8'));
export const sha = (b: string | Uint8Array) => createHash('sha256').update(b).digest('hex');
export const tutorial = (p: string) => /(?:^|[/\\])其他[/\\]04 wiki攻略心得(?:[/\\]|$)/iu.test(p);
export const rel = (p: string) => relative(root, p).replaceAll('\\', '/');
export async function loadFence(exclusionPath = partition) {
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
      return (await json(join(base, 'manifest.json'))).replays.map((row: Record<string, any>) => ({
        ...row,
        source,
        file: rel(resolve(base, row.file)),
      }));
    }),
  );
  return buildFence(pins, pressure, combo, sources.flat());
}
interface ExcludedReplay {
  set: string | number;
  id?: string;
  replay?: string;
  sha256?: string;
  bytes?: number;
  size?: number;
}
type Pinned = ExcludedReplay & { id: string; sha256: string };
export type ReplayFile = {
  file: string;
  id?: string;
  set?: string | number;
  bytes?: number;
  sha256?: string;
};
export type ModernReplay = import('../../../scenarios/snapshots/types.ts').Replay & {
  source: string;
};
export function buildFence(
  pins: Pinned[],
  pressure: { snapshots: ExcludedReplay[] },
  combo: { heldReplays: Pinned[]; heldSets: (number | string)[]; snapshots: ExcludedReplay[] },
  modern: ModernReplay[],
) {
  const sets = new Set<string>(),
    ids = new Set<string>(),
    hashes = new Set<string>(),
    sizes = new Set<number>();
  assert.ok(
    pins.length && pressure.snapshots.length && combo.heldReplays.length && combo.snapshots.length,
  );
  for (const set of combo.heldSets) sets.add(String(set));
  for (const p of [...pins, ...pressure.snapshots, ...combo.heldReplays, ...combo.snapshots]) {
    assert.ok(p.set != null && (p.id || p.replay));
    sets.add(String(p.set));
    ids.add(p.replay ?? p.id!);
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
    new Set(pressure.snapshots.map((p: Record<string, any>) => String(p.set))),
  );
  return { sets, ids, hashes, sizes, modern };
}
export type Fence = ReturnType<typeof buildFence>;
export function excluded(r: ReplayFile, fence: Fence) {
  return (
    tutorial(r.file) ||
    fence.sets.has(String(r.set)) ||
    fence.ids.has(r.id ?? '') ||
    fence.ids.has(basename(r.file, '.rep')) ||
    fence.sizes.has(r.bytes ?? -1) ||
    fence.hashes.has(r.sha256 ?? '')
  );
}
// Size is a conservative pre-read exclusion even for renamed, byte-identical copies.
export async function safeRead(r: ReplayFile, fence: Fence, headerOnly = false) {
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
function rank(r: ReplayFile) {
  return sha('coach-pro-v1/' + r.file);
}
export function ranked<T extends ReplayFile>(rows: T[]) {
  return rows
    .map((r) => [rank(r), r] as const)
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map((x) => x[1]);
}
