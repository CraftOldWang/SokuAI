import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
import type { Side, BattleData, BattleState } from '../../../battle/types.ts';
// 链路六 · 从训练录像选取命中确认快照，按对手、起手类别和配额组池，并核查与留出样本的重叠。
import assert from 'node:assert/strict';
import { rename, stat, writeFile } from 'node:fs/promises';
import { dirname, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { deserialize } from 'node:v8';
import { inflateRawSync } from 'node:zlib';
import { isDeepStrictEqual } from 'node:util';
import { loadMatchData } from '../../analyzers/replay.ts';
import { forkObserver } from '../../analyzers/branches.ts';
import { pack, poolFormat, top10 } from '../snapshots/training-snapshot-pool.ts';
import { confirmable, scan, special, validStart } from './openings.ts';
import { highRoot, output, readJson, readSplit, sha256 } from './split.ts';
import { readRivalSelection } from './rival-replay-selection.ts';

const { weatherOffset } = await import('../../../battle/queries/replay.ts');

// The unmodified worker validates these five enum strings, then samples by
// opponent. Their combo meaning is recorded per row in the companion audit.
export const wireCategory: Record<string, string> = Object.freeze({
  mid_ground: 'mid_guard',
  mid_air: 'myon_2c_cover',
  corner_ground: 'corner_guard',
  corner_air: 'wrong_block',
  special_starter: 'tk_setup',
});
const buckets = Object.keys(wireCategory);
export const poolPath = resolve(output, 'combo-train-snapshots-top10.json');
export const auditPath = resolve(output, 'combo-train-snapshots-top10-audit.json');
export const v4PoolPath = resolve(output, 'combo-train-snapshots-v4-top10.json');
export const unpack = (row: Record<string, any>) =>
  deserialize(inflateRawSync(Buffer.from(row.packed, 'base64')));
const tally = (map: Record<string, any>, key: string) => map.set(key, (map.get(key) ?? 0) + 1);
const compare = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
const snapshotId = (digest: string, side: Side, frame: number) => [digest, side, frame].join('/');
const spellPriority = new Map([
  [203, 0],
  [202, 1],
  [205, 2],
]);
const priority = (id: number) => spellPriority.get(id) ?? spellPriority.size;

// 复评时按已保存的定位键取回原帧，让各模型面对同一次起手机会。
export async function collectPinned(
  split: Record<string, any>,
  data: BattleData,
  keys: Record<string, any>[],
) {
  const samples = new Map();
  for (const [id, replayKeys] of Map.groupBy(keys, (key) => key.replay)) {
    const row = split.benchmark.find((replay: Record<string, any>) => replay.id === id);
    assert.ok(row, `Pinned combo replay missing from holdout: ${id}`);
    const sides = [...new Set(replayKeys.map((key) => key.side))];
    await scan(highRoot, row, sides, data, {
      onOpening(c, state, obs) {
        const pinned = replayKeys.find(
          (key) => key.side === c.side && key.frame === c.frame && key.round === c.round,
        );
        if (!pinned) return;
        const { bucket, zone, starter, finisher, x, air, damage, hits, limit, hp, sha256, ...key } =
          pinned;
        const q = state.players[1 - c.side];
        assert.ok(
          isDeepStrictEqual(
            {
              set: row.set,
              opponent: q.characterId,
              zone: c.zone,
              x: c.x,
              air: c.air,
              damage: c.damage,
              hits: c.hits,
              limit: c.limit,
              hp: q.hp,
              sha256: row.sha256,
            },
            {
              set: pinned.set,
              opponent: pinned.opponent,
              zone,
              x,
              air,
              damage,
              hits,
              limit,
              hp,
              sha256,
            },
          ),
          `Pinned combo state changed: ${id} frame ${c.frame}`,
        );
        const sourceDrift =
          starter !== c.starter || finisher !== c.finisher
            ? { starter: c.starter, finisher: c.finisher }
            : null;
        samples.set(pinned, {
          key,
          meta: { bucket, zone, starter, finisher, x, air, damage, hits, limit, hp, sha256 },
          record: pack(key as Parameters<typeof pack>[0], state),
          history: forkObserver(obs, data, state),
          sourceDrift,
        });
      },
    });
  }
  return keys.map((key) => {
    assert.ok(samples.has(key), `Pinned combo opening missing: ${key.replay} frame ${key.frame}`);
    return samples.get(key);
  });
}

function replaySides(row: Record<string, any>, targetChar: number, opponent: any) {
  return [0, 1].filter(
    (side) => row.characters[side] === targetChar && row.characters[1 - side] === opponent,
  );
}

export function eligibleSpells(state: BattleState, side: Side) {
  const player = state.players[side];
  if (player.characterId !== 5) return [];
  const hand = player.hand.cards;
  const weather = player.mem
    ? new DataView(player.mem.buffer, player.mem.byteOffset, player.mem.byteLength).getInt32(
        weatherOffset,
        true,
      )
    : state.weather?.active;
  return hand
    .slice(0, 3)
    .flatMap(({ id, cost }, slot) => {
      const effectiveCost = weather === 11 ? 1 : Math.max(1, cost - (weather === 2 ? 1 : 0));
      return id >= 200 && hand.length >= effectiveCost
        ? [{ id, slot, cost, effectiveCost, handSize: hand.length, weather }]
        : [];
    })
    .sort(
      (a: Record<string, any>, b: Record<string, any>) =>
        priority(a.id) - priority(b.id) || a.slot - b.slot,
    );
}

// Alternate sets before returning to another game from the same set.
function orderRows(rows: Record<string, any>[]) {
  const ordered = rows.toSorted((a: Record<string, any>, b: Record<string, any>) =>
    compare(sha256(a.id), sha256(b.id)),
  );
  const groups = [...Map.groupBy(ordered, (r) => String(r.set)).values()];
  return Array.from({ length: Math.max(0, ...groups.map((g) => g.length)) }, (_, i) =>
    groups.flatMap((g) => g[i] ?? []),
  ).flat();
}

export function chooseComboStarts(
  cells: Map<string, Record<string, any>[]>,
  quota: number,
  limit?: number,
) {
  const picked = [],
    starters = new Map(),
    replays = new Map();
  for (let i = 0; i < quota; i++) {
    if (limit && ![...cells.values()].some((rows) => rows.length)) break;
    for (const [cell, rows] of cells) {
      if (limit && !rows.length) continue;
      assert.ok(rows.length, 'Insufficient combo starts in ' + cell);
      rows.sort(
        (a: Record<string, any>, b: Record<string, any>) =>
          (starters.get(a.meta.starter) ?? 0) - (starters.get(b.meta.starter) ?? 0) ||
          (replays.get(a.key.replay) ?? 0) - (replays.get(b.key.replay) ?? 0) ||
          compare(a.rank, b.rank),
      );
      const s = rows.shift()!;
      tally(starters, s.meta.starter);
      tally(replays, s.key.replay);
      picked.push(s);
      if (picked.length === limit) return picked;
    }
  }
  return picked;
}

async function collectRivals(rows: Record<string, any>[], data: BattleData, limit: number) {
  const samples = [];
  const sources = Map.groupBy(rows, (row) => row.source);
  for (const [index, [source, sourceRows]] of [...sources].entries()) {
    const quota = Math.floor(limit / sources.size) + Number(index < limit % sources.size);
    if (quota === 0) continue;
    const matchups = new Map(),
      cells = new Map();
    for (const row of sourceRows)
      for (const side of row.eligibleSides) {
        const opponent = row.characters[1 - side];
        if (!matchups.has(opponent)) matchups.set(opponent, new Set());
        matchups.get(opponent).add(row);
      }
    const order = [...matchups].map(([opponent, group]) => [opponent, orderRows([...group])]);
    for (const bucket of buckets)
      for (const [opponent] of order) cells.set(opponent + '/' + bucket, []);
    let candidates = 0,
      visited = 0;
    for (let i = 0; i < Math.max(...order.map(([, group]) => group.length)); i++) {
      for (const [opponent, group] of order) {
        const row = group[i];
        if (!row) continue;
        const sides = row.eligibleSides.filter(
          (side: Side) => row.characters[1 - side] === opponent,
        );
        await scan(highRoot, row, sides, data, {
          onOpening(c, state) {
            if (!validStart(c, state, (id) => id >= 300 && id < 600)) return;
            const bucket =
              c.starter === 305 || c.starter >= 500
                ? 'special_starter'
                : c.zone + '_' + (c.air ? 'air' : 'ground');
            const key = {
              opponent,
              set: row.set,
              replay: row.id,
              side: c.side,
              frame: c.frame,
              round: c.round,
              category: wireCategory[bucket],
            };
            const meta = {
              source,
              bucket,
              zone: c.zone,
              starter: c.starter,
              finisher: c.finisher,
              x: c.x,
              air: c.air,
              damage: c.damage,
              hits: c.hits,
              limit: c.limit,
              hp: state.players[1 - c.side].hp,
              sha256: row.sha256,
            };
            const rank = sha256([row.id, c.side, c.round, c.frame].join('/'));
            cells
              .get(opponent + '/' + bucket)
              .push({ key, meta, rank, record: pack(key as Parameters<typeof pack>[0], state) });
            candidates++;
          },
        });
        visited++;
      }
      if (i >= 2 && candidates >= quota * 3) break;
    }
    const picked = chooseComboStarts(cells, quota, quota);
    assert.equal(picked.length, quota, 'Insufficient combo starts in ' + source);
    samples.push(...picked);
    console.log(source, 'games', visited, 'candidates', candidates, 'selected', picked.length);
  }
  return samples;
}

export async function collect(
  split: Record<string, any>,
  data: BattleData,
  benchmark = false,
  { targetChar = 5, spellConfirmQuota = 0 } = {},
) {
  const result: Record<string, any>[] = [],
    quota = benchmark ? 3 : 5;
  const spellQuotas = [Math.ceil(spellConfirmQuota / 2), Math.floor(spellConfirmQuota / 2)];
  const spells: Record<string, any>[][] = [[], []];
  const replays = benchmark ? split.benchmark : split.train;
  const opponents = top10.filter((opponent) =>
    replays.some((row: Record<string, any>) => replaySides(row, targetChar, opponent).length),
  );
  assert.ok(opponents.length, `No eligible Top-10 matchups for character ${targetChar}`);
  const starterFilter =
    targetChar === 5 ? confirmable.has.bind(confirmable) : (id: number) => id >= 300 && id < 600;
  const isSpecial =
    targetChar === 5 ? special.has.bind(special) : (id: number) => id === 305 || id >= 500;
  for (const opponent of opponents) {
    const cells = new Map<string, Record<string, any>[]>(
      (benchmark ? ['mid', 'corner'] : buckets).map((k) => [k, []]),
    );
    const rows = orderRows(
      replays.filter((row: Record<string, any>) => replaySides(row, targetChar, opponent).length),
    );
    const spellStarts = spells.map((group) => group.length);
    let visited = 0;
    let baseReady = false;
    for (const row of rows) {
      const sides = replaySides(row, targetChar, opponent);
      await scan(highRoot, row, sides, data, {
        onOpening(c, state, obs) {
          if (!validStart(c, state, starterFilter)) return;
          const q = state.players[1 - c.side];
          const bucket = isSpecial(c.starter)
            ? 'special_starter'
            : c.zone + '_' + (c.air ? 'air' : 'ground');
          const cell = benchmark ? c.zone : bucket;
          const key = {
            opponent,
            set: row.set,
            replay: row.id,
            side: c.side,
            frame: c.frame,
            round: c.round,
            category: benchmark ? cell : wireCategory[bucket],
          };
          const meta = {
            bucket,
            zone: c.zone,
            starter: c.starter,
            finisher: c.finisher,
            x: c.x,
            air: c.air,
            damage: c.damage,
            hits: c.hits,
            limit: c.limit,
            hp: q.hp,
            sha256: row.sha256,
          };
          const rank = sha256([row.id, c.side, c.round, c.frame].join('/'));
          if (!baseReady)
            cells.get(cell)!.push({
              key,
              meta,
              rank,
              record: pack(key as Parameters<typeof pack>[0], state),
              history: benchmark ? forkObserver(obs, data, state) : null,
            });
          if (!spellConfirmQuota) return;
          const eligible = eligibleSpells(state, c.side);
          for (const [group, spell] of [
            eligible.find((s) => s.slot === 0),
            eligible.find((s) => s.slot > 0),
          ].entries()) {
            if (!spell || !spellQuotas[group]) continue;
            const spellKey = { ...key, spellConfirmSlot: spell.slot, spellConfirmCardId: spell.id };
            spells[group].push({
              key: spellKey,
              meta: { ...meta, bucket: 'spell_confirm', spell },
              rank,
              record: pack(spellKey, state),
            });
          }
        },
      });
      visited++;
      // Gather alternatives across multiple games before choosing diverse starts.
      baseReady =
        !benchmark && visited >= 6 && [...cells.values()].every((a) => a.length >= quota * 2);
      if (
        baseReady &&
        spells.every(
          (group, i) =>
            group.length - spellStarts[i] >= 2 * Math.ceil(spellQuotas[i] / opponents.length),
        )
      )
        break;
    }
    console.log(
      benchmark ? 'Benchmark' : 'Train',
      opponent,
      'games',
      visited,
      Object.fromEntries([...cells].map(([k, v]) => [k, v.length])),
    );
    result.push(...chooseComboStarts(cells, quota));
  }
  const selected = new Set(
    result.map(({ key, meta }) => snapshotId(meta.sha256, key.side, key.frame)),
  );
  const available = ({ key, meta }: Record<string, any>) =>
    !selected.has(snapshotId(meta.sha256, key.side, key.frame));
  for (const [group, candidates] of spells.entries()) {
    const matchupCounts = new Map(),
      replayCounts = new Map();
    for (let i = 0; i < spellQuotas[group]; i++) {
      candidates.sort(
        (a, b) =>
          priority(a.meta.spell.id) - priority(b.meta.spell.id) ||
          (matchupCounts.get(a.key.opponent) ?? 0) - (matchupCounts.get(b.key.opponent) ?? 0) ||
          (replayCounts.get(a.key.replay) ?? 0) - (replayCounts.get(b.key.replay) ?? 0) ||
          compare(a.rank, b.rank),
      );
      const row = candidates.find(available);
      assert.ok(
        row,
        `Insufficient spell confirms at ${group === 0 ? 'slot 0' : 'slots 1–2'} (${i}/${spellQuotas[group]})`,
      );
      tally(matchupCounts, row.key.opponent);
      tally(replayCounts, row.key.replay);
      selected.add(snapshotId(row.meta.sha256, row.key.side, row.key.frame));
      result.push(row);
    }
  }
  return result;
}

export function verifyOverlap(
  records: Record<string, any>[],
  split: Record<string, any>,
  targetChar = 5,
) {
  const overlap = { set: 0, replay: 0, sha256: 0 };
  const seen = new Set();
  for (const s of records) {
    const r = split.byId.get(s.replay);
    assert.ok(
      r && r.set === s.set && replaySides(r, targetChar, s.opponent).includes(s.side),
      s.replay,
    );
    const id = snapshotId(r.sha256, s.side, s.frame);
    assert.ok(!seen.has(id), 'Duplicate snapshot ' + id);
    seen.add(id);
    overlap.set += Number(split.sets.has(String(s.set)));
    overlap.replay += Number(split.ids.has(s.replay));
    overlap.sha256 += Number(split.hashes.has(r.sha256));
  }
  assert.deepEqual(overlap, { set: 0, replay: 0, sha256: 0 });
  return overlap;
}

export function comboHoldout(baseline: Record<string, any>) {
  const sets = new Set(baseline.heldSets.map(String)),
    ids = new Set(),
    hashes = new Set(),
    snapshots = new Set();
  for (const row of baseline.heldReplays) {
    sets.add(String(row.set));
    ids.add(row.id);
    hashes.add(row.sha256);
  }
  for (const row of baseline.snapshots) {
    sets.add(String(row.set));
    ids.add(row.replay);
    hashes.add(row.sha256);
    snapshots.add(snapshotId(row.sha256, row.side, row.frame));
  }
  return { sets, ids, hashes, snapshots };
}

export function verifyComboOverlap(samples: Record<string, any>[], holdout: Record<string, any>) {
  const overlap = { set: 0, replay: 0, sha256: 0, snapshot: 0 };
  for (const { key, meta } of samples) {
    overlap.set += Number(holdout.sets.has(String(key.set)));
    overlap.replay += Number(holdout.ids.has(key.replay));
    overlap.sha256 += Number(holdout.hashes.has(meta.sha256));
    overlap.snapshot += Number(holdout.snapshots.has(snapshotId(meta.sha256, key.side, key.frame)));
  }
  assert.deepEqual(overlap, { set: 0, replay: 0, sha256: 0, snapshot: 0 });
  return overlap;
}

export async function run({
  targetChar = 5,
  spellConfirmQuota = 0,
  destination,
  manifest,
  snapshotLimit,
}: {
  targetChar?: number;
  destination?: string;
  manifest?: string;
  snapshotLimit?: number;
  spellConfirmQuota?: number;
  [key: string]: unknown;
} = {}) {
  assert.ok(Number.isInteger(targetChar) && targetChar >= 0, 'Invalid --target-char');
  assert.ok(
    Number.isSafeInteger(spellConfirmQuota) && spellConfirmQuota >= 0,
    'Invalid --spell-confirm-quota',
  );
  assert.ok(
    !spellConfirmQuota || targetChar === 5,
    '--spell-confirm-quota requires Youmu (--target-char 5)',
  );
  assert.ok(
    !manifest || (targetChar !== 5 && Number.isSafeInteger(snapshotLimit) && snapshotLimit! > 0),
    '--manifest requires a rival --target-char and positive --snapshot-limit',
  );
  assert.ok(manifest || snapshotLimit === undefined, '--snapshot-limit requires --manifest');
  const path =
    destination ??
    (spellConfirmQuota
      ? v4PoolPath
      : targetChar === 5
        ? poolPath
        : resolve(output, `combo-train-snapshots-char-${targetChar}-top10.json`));
  const auditFile = path.replace(/(?:\.json)?$/, '-audit.json');
  const [split, baseline] = manifest
    ? await readRivalSelection(manifest, targetChar).then((split) => [split, split.combo] as const)
    : await Promise.all([readSplit(), readJson(partition('combo-benchmark-baseline.json'))]);
  const holdout = comboHoldout(baseline);
  split.train = split.train.filter(
    (r: Record<string, any>) =>
      !holdout.sets.has(String(r.set)) && !holdout.ids.has(r.id) && !holdout.hashes.has(r.sha256),
  );
  const data = await loadMatchData(
    manifest
      ? split.train.flatMap((row: Record<string, any>) => row.characters)
      : [...top10, targetChar],
  );
  const samples = manifest
    ? await collectRivals(split.train, data, snapshotLimit!)
    : await collect(split, data, false, { targetChar, spellConfirmQuota });
  const snapshots = samples.map((s) => s.record),
    overlap = verifyOverlap(snapshots, split, targetChar);
  const comboOverlap = verifyComboOverlap(samples, holdout);
  const counts: Record<string, any> = {},
    byBucket: Record<string, any> = {};
  for (const { key, meta } of samples) {
    const disk = (counts[key.opponent] ??= {}),
      human = (byBucket[key.opponent] ??= {});
    disk[key.category] = (disk[key.category] ?? 0) + 1;
    human[meta.bucket] = (human[meta.bucket] ?? 0) + 1;
  }
  const spellConfirmBySlot = Object.groupBy(
    samples.filter((s) => s.meta.spell),
    (s) => s.meta.spell.slot,
  );
  const spellCounts = Object.fromEntries(
    Object.entries(spellConfirmBySlot).map(([slot, rows]) => [slot, rows?.length]),
  );
  const replayManifest = manifest
    ? relative(dirname(resolve(path)), resolve(manifest))
        .split(sep)
        .join('/')
    : undefined;
  const json = JSON.stringify({
    format: poolFormat,
    ...(targetChar === 5 ? {} : { targetChar }),
    replayManifest,
    counts,
    snapshots,
  });
  await writeFile(path + '.partial', json);
  await rename(path + '.partial', path);
  const audit = {
    targetChar,
    validated: split.validated,
    eligibleReplays: split.train.filter((r: Record<string, any>) =>
      r.characters.includes(targetChar),
    ).length,
    heldSets: split.sets.size,
    heldReplays: split.ids.size,
    heldComboSnapshots: holdout.snapshots.size,
    bytes: (await stat(path)).size,
    poolSha256: sha256(json),
    overlap,
    comboOverlap,
    wireCategory,
    spellCounts,
    byBucket,
    snapshots: samples.map((s) => ({ ...s.key, ...s.meta })),
  };
  await writeFile(auditFile, JSON.stringify(audit, null, 2) + '\n');
  console.log(
    snapshots.length,
    'snapshots;',
    audit.bytes,
    'bytes; spell slots',
    spellCounts,
    '; pressure overlap',
    overlap,
    '; combo overlap',
    comboOverlap,
  );
  return audit;
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const { values } = parseArgs({
    options: {
      'target-char': { type: 'string', default: '5' },
      'spell-confirm-quota': { type: 'string', default: '0' },
      output: { type: 'string' },
      manifest: { type: 'string' },
      'snapshot-limit': { type: 'string' },
    },
  });
  for (const option of ['target-char', 'spell-confirm-quota'])
    assert.match(values[option as keyof typeof values]!, /^\d+$/, `Invalid --${option}`);
  const limit = values['snapshot-limit'];
  if (limit !== undefined) assert.match(limit, /^\d+$/, 'Invalid --snapshot-limit');
  await run({
    targetChar: Number(values['target-char']),
    spellConfirmQuota: Number(values['spell-confirm-quota']),
    destination: values.output,
    manifest: values.manifest,
    snapshotLimit: limit === undefined ? undefined : Number(limit),
  });
}
