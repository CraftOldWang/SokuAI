import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
import { readReplay } from '../replay-io.ts';
import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
// 链路六 · 从留出录像取得压制评测快照；已有基准时按原定位键重建样本。
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { observer, walk, guard, zone, fighting, ids } from '../../analyzers/replay.ts';
import { forkObserver, chooseJab } from '../../analyzers/branches.ts';

// Load the pressure observer before modules that also import the battle engine.
const { persistentMyon, coverShots } = await import('../../../macro/mechanics/myon.ts');

export const defaultBaselinePath = partition('pressure-benchmark-baseline.json');

export async function heldOutRows(
  root: string,
  manifest: Record<string, any>,
  legacyMetaPaths: string[],
  baselinePath: string | null = defaultBaselinePath,
) {
  const baseline =
    baselinePath === null
      ? null
      : await readFile(baselinePath, 'utf8').catch((error) => {
          if (error.code !== 'ENOENT') throw error;
          return null;
        });
  if (baseline !== null) {
    const { snapshots: snapshotKeys } = JSON.parse(baseline);
    if (!Array.isArray(snapshotKeys) || !snapshotKeys.length)
      throw Error('Benchmark baseline has no snapshots');
    const byId = new Map<string, Record<string, any>>(
      manifest.replays.map((row: Record<string, any>) => [row.id, row]),
    );
    const sets = new Set(
      snapshotKeys.map(({ replay, set, opponent }) => {
        const row = byId.get(replay);
        if (set == null || !row || String(row.set) !== String(set) || row.oppId !== opponent) {
          throw Error('Benchmark snapshot does not match the replay manifest: ' + replay);
        }
        return String(set);
      }),
    );
    return {
      rows: manifest.replays.filter((row: Record<string, any>) => sets.has(String(row.set))),
      snapshotKeys,
    };
  }

  // Exclude a whole set if either historical BC dataset contains a replay in it.
  const known = new Set();
  for (const path of legacyMetaPaths) {
    const meta = JSON.parse(await readFile(path, 'utf8'));
    for (const id of meta.replayIds) known.add(id);
  }
  const { benchmarkSets } = await import('../replay-sets.ts');
  const sets = benchmarkSets(manifest.replays);
  const held = manifest.replays.filter((r: Record<string, any>) => sets.has(String(r.set)));
  if (!known.size) return { rows: held, snapshotKeys: null };
  const excluded = new Set();
  for (const r of held) {
    const hash = createHash('sha256')
      .update(await readFile(resolve(root, r.file)))
      .digest('hex')
      .slice(0, 16);
    if (known.has(hash) || known.has(r.id)) excluded.add(r.set);
  }
  return {
    rows: held.filter((r: Record<string, any>) => !excluded.has(r.set)),
    snapshotKeys: null,
  };
}

function captureSnapshot(
  base: ReturnType<typeof observer>,
  data: BattleData,
  state: BattleState,
  row: Record<string, any>,
  side: Side,
  kind: string,
  cell: any,
  contact: any,
) {
  const key: Record<string, any> = {
    kind,
    opponent: row.oppId,
    set: row.set,
    replay: row.id,
    side,
    round: state.currentRound,
    frame: state.frame,
    zone: cell,
    guard: state.players[1 - side].actionId,
    source: contact?.source ?? 412,
  };
  const snapshot = structuredClone(state),
    history = forkObserver(base, data, snapshot);
  const jab =
    (kind === 'corner' || kind === 'mid') &&
    chooseJab(snapshot, data, history, key, ['5A', '4A', '2A', '6A', '3A']);
  if (jab) key.jab = jab.input;
  globalThis.pressureTap = base.tap;
  return { key, snapshot, history, jab };
}

async function collectPinnedSnapshots(
  root: string,
  rows: Record<string, any>[],
  data: BattleData,
  keys: Record<string, any>[],
) {
  const byId = new Map<string, Record<string, any>>(rows.map((row) => [row.id, row]));
  const samples = new Map();
  for (const [id, replayKeys] of Map.groupBy(keys, (key) => key.replay)) {
    const row = byId.get(id);
    if (!row) throw Error('Missing replay ' + id);
    const replay = await readReplay(resolve(root, row.file), row);
    const base = observer(data);
    const byFrame = Map.groupBy(replayKeys, (key) => key.frame);
    try {
      walk(replay, data, base, (state: BattleState) => {
        const frameKeys = byFrame.get(state.frame);
        if (!frameKeys || state.matchState !== fighting) return;
        for (const key of frameKeys) {
          const p = state.players[key.side],
            q = state.players[1 - key.side];
          if (p?.characterId !== 5 || q.characterId !== key.opponent) continue;
          const contact = base.sides[key.side].contacts.at(-1);
          const blocked = contact?.f === state.frame && guard(q.actionId);
          const sample = captureSnapshot(
            base,
            data,
            state,
            row,
            key.side,
            key.kind,
            zone(q.positionX),
            blocked ? contact : null,
          );
          if (!isDeepStrictEqual(sample.key, key)) {
            throw Error(
              `Benchmark snapshot changed: expected ${JSON.stringify(key)}, got ${JSON.stringify(sample.key)}`,
            );
          }
          samples.set(key, sample);
        }
        byFrame.delete(state.frame);
        return byFrame.size > 0;
      });
    } finally {
      globalThis.pressureTap = null;
    }
  }
  return keys.map((key) => {
    if (!samples.has(key))
      throw Error(
        `Cannot reproduce benchmark snapshot: ${key.replay} frame ${key.frame} side ${key.side} (${key.kind})`,
      );
    return samples.get(key);
  });
}

export async function collectSnapshots(
  root: string,
  rows: Record<string, any>[],
  data: BattleData,
  snapshotKeys: Record<string, any>[] | null = null,
) {
  if (snapshotKeys !== null) return collectPinnedSnapshots(root, rows, data, snapshotKeys);
  const samples: Record<string, any>[] = [];
  for (const opponent of ids) {
    const counts = { mid: 0, corner: 0, wrong: 0, busy: 0 };
    const complete = () => Object.values(counts).every((n) => n === 2);
    for (const r of rows.filter((r) => r.oppId === opponent)) {
      const base = observer(data),
        replay = await readReplay(resolve(root, r.file), r);
      const last = new Map();
      walk(replay, data, base, (state: BattleState) => {
        if (state.matchState !== fighting) return;
        for (const side of [0, 1] as const) {
          const p = state.players[side],
            q = state.players[1 - side];
          if (p.characterId !== 5 || q.characterId !== opponent) continue;
          const contact = base.sides[side].contacts.at(-1);
          const blocked = contact?.f === state.frame && guard(q.actionId);
          const cell = zone(q.positionX);
          const busy =
            persistentMyon(state, side)?.sequenceId === 5 &&
            coverShots(state, side).length > 0 &&
            base.sides[side].command?.id === 412;
          for (const [kind, eligible] of [
            [cell, blocked],
            ['wrong', blocked && q.actionId >= 159 && [302, 304].includes(contact?.source)],
            ['busy', busy],
          ] as const) {
            if (!eligible || counts[kind] >= 2 || state.frame - (last.get(kind) ?? -Infinity) < 180)
              continue;
            counts[kind]++;
            last.set(kind, state.frame);
            samples.push(
              captureSnapshot(base, data, state, r, side, kind, cell, blocked ? contact : null),
            );
          }
        }
        return !complete();
      });
      if (complete()) break;
    }
    // 首次采集要求每个对手在版中、版边各有两个样本，缺一即报错。
    if (counts.mid !== 2 || counts.corner !== 2)
      throw Error('Insufficient pressure snapshots for matchup ' + opponent);
  }
  return samples;
}
