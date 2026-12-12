import type { ManifestRow, ReplayArgs, Selection } from './replay-io.ts';
import { inputPath } from '../../scenarios/snapshots/provenance.ts';
// 链路 2｜selectMacroReplays 选出供宏导出使用的录像及视角；有清单时按整组 set 排除基准数据。
import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { basename, dirname, resolve } from 'node:path';
import {
  DEFAULT_REPLAY_ROOT,
  parseReplayBinary,
  resolveReplayPath,
  selectCharacterReplays,
  selectReplays,
} from './replay-io.ts';

// The benchmark owns complete sets. Both mirror perspectives and every round
// inherit the same partition, independently of manifest order or export limit.
export function benchmarkSets(rows: Pick<ManifestRow, 'set' | 'oppId'>[]) {
  const held = new Set<string>();
  const rank = (set: string) =>
    createHash('sha256')
      .update('pressure-v1/' + set)
      .digest('hex');
  for (const group of Map.groupBy(rows, (r) => r.oppId).values()) {
    const sets = [
      ...new Set(
        group.map((r) => {
          if (r.set == null) throw Error('Replay manifest entry has no set');
          return String(r.set);
        }),
      ),
    ];
    sets.sort((a, b) => rank(a).localeCompare(rank(b)));
    for (const set of sets.slice(0, Math.ceil(sets.length / 4))) held.add(set);
  }
  return held;
}

export async function selectMacroReplays(
  args: ReplayArgs,
  loadExclusions?: Parameters<typeof selectCharacterReplays>[1],
): Promise<{ selected: Selection[]; skipped: Record<string, number>; heldSets?: string[] }> {
  let path: string | null = inputPath(args.replaysRoot);
  if (resolve(path) === DEFAULT_REPLAY_ROOT) path = resolve(path, 'soku-top10-high/manifest.json');
  if ((await stat(path)).isDirectory()) {
    const candidates = [resolve(path, 'manifest.json')];
    if (basename(path) === 'replays') candidates.push(resolve(path, '../manifest.json'));
    path = null;
    for (const candidate of candidates) {
      if (
        await stat(candidate).catch((e) => {
          if (e.code !== 'ENOENT') throw e;
        })
      ) {
        path = candidate;
        break;
      }
    }
    if (!path) {
      if (args.benchmarkReport || args.minElo !== undefined || args.excludePinnedBeforeRead)
        throw Error('Benchmark and Elo filters require a replay manifest');
      return selectReplays(args);
    }
  }
  if (args.minElo !== undefined || args.excludePinnedBeforeRead) {
    const { selected, skipped, heldSets } = await selectCharacterReplays(
      {
        ...args,
        manifest: path,
        limit: 0,
      },
      loadExclusions,
    );
    // 角色筛选按侧返回。先按录像合并合格侧，再应用数量上限，镜像双视角只占一个录像名额。
    const replays = Array.from(Map.groupBy(selected, (row) => row.replayId).values(), (sides) => ({
      ...sides[0],
      eligibleSides: sides.map((row) => row.side),
    }));
    return { selected: args.limit ? replays.slice(0, args.limit) : replays, skipped, heldSets };
  }
  const manifest: { replays: ManifestRow[] } = JSON.parse(await readFile(path, 'utf8'));
  const selected = [],
    seen = new Set();
  const skipped = { heldOut: 0, duplicate: 0, filtered: 0 };
  // Interleave matchups so small capped exports also exercise different sets.
  let held = benchmarkSets(manifest.replays);
  if (args.benchmarkReport) {
    const { snapshots } = JSON.parse(await readFile(inputPath(args.benchmarkReport), 'utf8'));
    if (!Array.isArray(snapshots) || !snapshots.length)
      throw Error('Benchmark report has no snapshots');
    const replaySets = new Map(manifest.replays.map((row) => [row.id, String(row.set)]));
    held = new Set(
      snapshots.map(({ replay, set }) => {
        if (set == null || replaySets.get(replay) !== String(set)) {
          throw Error('Benchmark snapshot does not match the replay manifest: ' + replay);
        }
        return String(set);
      }),
    );
  }
  const groups = Map.groupBy(manifest.replays, (row) => row.oppId);
  for (let i = 0; i < Math.max(...Array.from(groups.values(), (g) => g.length)); i++) {
    for (const group of groups.values()) {
      const row = group[i];
      if (!row) continue;
      if (held.has(String(row.set))) {
        skipped.heldOut++;
        continue;
      }
      const target = args.targetChar ?? 5;
      const side =
        args.playerFilter === 'any'
          ? row.characters.indexOf(target)
          : row.names!.findIndex((name, i) => name.startsWith('夕熵') && row.characters[i] === 5);
      const mirror = row.characters.every((id) => id === target);
      if (side < 0 || (args.mirrorsOnly && !mirror) || !row.verified?.ok) {
        skipped.filtered++;
        continue;
      }
      const file = resolveReplayPath(dirname(path), row.file);
      const bytes = await readFile(inputPath(file));
      const hash = createHash('sha256').update(bytes).digest('hex');
      if (seen.has(hash)) {
        skipped.duplicate++;
        continue;
      }
      const replay = parseReplayBinary(bytes);
      if (
        row.bytes !== bytes.length ||
        row.verified.frameCount !== replay.frameCount ||
        [replay.player1, replay.player2].some((p, i) => p.character.id !== row.characters[i])
      )
        throw Error('Replay/manifest mismatch: ' + row.id);
      seen.add(hash);
      selected.push({
        path: file,
        replayId: row.id,
        group: String(row.set),
        side,
        mirror,
        oppCharId: row.characters[1 - side],
        recordedFrames: replay.frameCount,
      });
      if (args.limit && selected.length >= args.limit) return { selected, skipped };
    }
  }
  if (!selected.length) throw Error('No matching training replays in manifest');
  return { selected, skipped };
}
