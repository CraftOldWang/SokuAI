// 链路六 · 负责训练快照的打包、加载与还原，支持按对手采样和多线程共享同一份压缩数据。
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { deserialize, serialize } from 'node:v8';
import { deflateRawSync, inflateRawSync } from 'node:zlib';

export const top10 = Object.freeze([0, 2, 3, 5, 6, 7, 9, 14, 17, 18]);
export const categories = Object.freeze([
  'corner_guard',
  'mid_guard',
  'wrong_block',
  'myon_2c_cover',
  'tk_setup',
]);
export const manifestPath = new URL(
  '../../data/web-collect-rep/soku-top10-high/manifest.json',
  import.meta.url,
);
export const baselinePath = new URL(
  '../../benchmarks/held-out/pressure-benchmark-baseline.json',
  import.meta.url,
);
export const defaultPool = new URL(
  '../../output/analysis/pressure-train-snapshots-top10.json',
  import.meta.url,
);
export const poolFormat = 'pressure-training/v1';

export async function readPartition(source = manifestPath, benchmark = baselinePath) {
  const [manifest, baseline] = await Promise.all(
    [source, benchmark].map(async (path) => JSON.parse(await readFile(path, 'utf8'))),
  );
  const byId = new Map(manifest.replays.map((row) => [row.id, row]));
  if (
    byId.size !== manifest.replays.length ||
    manifest.replays.some(
      (r) => !r.id || r.set == null || (source === manifestPath && !r.verified?.ok),
    )
  ) {
    throw Error('Invalid or duplicate replay in training manifest');
  }
  const sets = new Set();
  for (const { set, replay, opponent } of baseline.snapshots) {
    const source = byId.get(replay);
    if (set == null || String(source?.set) !== String(set) || source?.oppId !== opponent) {
      throw Error('Benchmark provenance mismatch: ' + replay);
    }
    sets.add(String(set));
  }
  if (sets.size !== 14) throw Error('Expected 14 held-out benchmark sets');
  const heldIds = new Set(manifest.replays.filter((r) => sets.has(String(r.set))).map((r) => r.id));
  function check({ replay, set, opponent, side }) {
    const row = byId.get(replay);
    if (
      !row?.verified?.ok ||
      sets.has(String(set)) ||
      heldIds.has(replay) ||
      String(row.set) !== String(set) ||
      ![0, 1].includes(side) ||
      row.oppId !== opponent ||
      row.characters[side] !== 5 ||
      row.characters[1 - side] !== opponent
    )
      throw Error('Excluded or mismatched training snapshot: ' + replay);
  }
  return {
    rows: manifest.replays.filter((r) => r.verified?.ok && !heldIds.has(r.id)),
    sets,
    heldIds,
    heldRows: manifest.replays.filter((r) => heldIds.has(r.id)),
    check,
  };
}

export async function readBenchmarkExclusions() {
  const { sets, heldIds, heldRows } = await readPartition();
  if (
    heldIds.size !== 27 ||
    heldRows.some((row) => !Number.isSafeInteger(row.bytes) || row.bytes <= 0)
  ) {
    throw Error('Expected 27 held-out replay IDs with known payload sizes');
  }
  const heldSizes = new Set(heldRows.map((row) => row.bytes));
  return { sets, heldIds, heldSizes };
}

// Each compressed record owns its engine arrays. A reset inflates just one record.
export function pack(key, state) {
  return { ...key, packed: deflateRawSync(serialize({ key, state })).toString('base64') };
}

export async function loadTrainingPool(
  path = defaultPool,
  { specialist = false, combo = false, generic = false, normal = false, verifiedSha256 } = {},
) {
  const bytes = await readFile(path);
  // An independently audited pool can be used without reopening the holdouts.
  if (
    verifiedSha256 !== undefined &&
    createHash('sha256').update(bytes).digest('hex') !== verifiedSha256
  ) {
    throw Error('Verified training pool SHA-256 mismatch');
  }
  const pool = JSON.parse(bytes);
  if (normal || pool.format === 'normal-rival/v1') {
    if (
      !normal ||
      !verifiedSha256 ||
      pool.format !== 'normal-rival/v1' ||
      !pool.snapshots?.length ||
      ![0, 2, 6, 7, 13].includes(pool.targetChar)
    )
      throw Error('Expected a pinned normal rival snapshot bank');
    const allowed = {
      punish: ['big_recovery', 'blocked_623c', 'loop_escape'],
      post_escape: [
        'post_2dd',
        'post_28',
        'post_6d',
        'fake_gap_28',
        'uncovered_3a',
        'uncovered_6a',
      ],
      initiative: ['initiative'],
      hitconfirm: ['hitconfirm'],
    };
    for (const row of pool.snapshots) {
      if (
        row.targetChar !== pool.targetChar ||
        !allowed[row.category]?.includes(row.tag) ||
        ![0, 1].includes(row.side) ||
        !Number.isInteger(row.opponent) ||
        row.opponent < 0 ||
        row.opponent >= 20 ||
        !Number.isInteger(row.frame) ||
        !Number.isInteger(row.round) ||
        !row.replay ||
        !/^[a-f0-9]{64}$/.test(row.sha256)
      )
        throw Error('Invalid normal rival snapshot descriptor');
    }
    const restore = ({ packed, ...key }) =>
      restoreSnapshot(Buffer.from(packed, 'base64'), key, pool.targetChar);
    return {
      targetChar: pool.targetChar,
      groups: Map.groupBy(pool.snapshots, (r) => r.opponent),
      rows: pool.snapshots,
      at: (i) => restore(pool.snapshots[i]),
      restore,
    };
  }
  if (pool.format === 'grpo-snapshots/v1') {
    const { verifyGrpoRows } = await import('./grpo-snapshot-pool.mjs');
    if (!pool.snapshots?.length) throw Error('Empty GRPO snapshot pool');
    if (verifiedSha256 === undefined) {
      if (pool.source === 'classic-modern-master-v5.2') {
        const { verifyMasterPoolRows } = await import('../master-replay-pool.mjs');
        await verifyMasterPoolRows(pool.snapshots);
      } else await verifyGrpoRows(pool.snapshots);
    }
    const groups = Map.groupBy(pool.snapshots, (row) => row.opponent);
    const restore = ({ packed, ...key }) =>
      restoreSnapshot(Buffer.from(packed, 'base64'), key, key.targetChar);
    return {
      groups,
      rows: pool.snapshots,
      restore,
      at: (i) => restore(pool.snapshots[i]),
      opponentModel:
        pool.opponentModel &&
        resolve(dirname(path instanceof URL ? fileURLToPath(path) : path), pool.opponentModel),
      sample(char, rng) {
        const rows = groups.get(char);
        return restore(rows[Math.floor(rng() * rows.length)]);
      },
    };
  }
  if (pool.format !== poolFormat || !pool.snapshots?.length)
    throw Error('Unsupported training pool');
  const targetChar = pool.targetChar ?? 5;
  const rival = targetChar !== 5;
  if (
    rival &&
    (!generic ||
      specialist ||
      !Number.isInteger(targetChar) ||
      typeof pool.replayManifest !== 'string')
  ) {
    throw Error('Rival combo pool requires a generic episode and replay provenance');
  }
  if (verifiedSha256 !== undefined && !(rival && combo))
    throw Error('Expected a verified rival combo pool');
  const split =
    verifiedSha256 !== undefined
      ? null
      : rival
        ? await (
            await import('../combo/rival-replay-selection.mjs')
          ).readRivalSelection(
            resolve(dirname(path instanceof URL ? fileURLToPath(path) : path), pool.replayManifest),
            targetChar,
          )
        : await readPartition();
  const groups = new Map();
  const drills = specialist ? await import('../../ml/specialist-drill.mjs') : null;
  const allowedCategories = drills ? Object.keys(drills.specialistProfiles) : categories;
  const provenance =
    split && (specialist || pool.snapshots.some((row) => row.category === 'guard_crush_followup'))
      ? await (await import('../combo/split.mjs')).readSplit()
      : null;
  for (const row of pool.snapshots) {
    const synthetic = drills?.remiliaCategories.includes(row.category);
    if (rival && split) {
      const replay = split.byId.get(row.replay);
      if (
        !replay ||
        replay.set !== row.set ||
        !replay.eligibleSides.includes(row.side) ||
        replay.characters[1 - row.side] !== row.opponent
      )
        throw Error('Excluded or mismatched rival snapshot: ' + row.replay);
    } else if (split && synthetic) {
      const id = `v4-3-remilia-seed-${row.seed}`;
      if (
        !Number.isInteger(row.seed) ||
        row.seed < 101 ||
        row.seed > 160 ||
        row.set !== id ||
        row.replay !== id ||
        row.side !== 0 ||
        row.opponent !== 6 ||
        !/^[a-f0-9]{64}$/.test(row.sha256) ||
        provenance.overlaps({ id: row.replay, set: row.set, sha256: row.sha256 })
      )
        throw Error('Invalid Remilia simulation provenance');
    } else if (split) {
      split.check(row);
      if (provenance?.overlaps(provenance.byId.get(row.replay)))
        throw Error('Held-out training replay');
    }
    const crush = combo && row.category === 'guard_crush_followup';
    if (
      (!crush && !allowedCategories.includes(row.category)) ||
      (!rival && !top10.includes(row.opponent))
    )
      throw Error('Invalid reset pool category or opponent');
    if (!groups.has(row.opponent)) groups.set(row.opponent, []);
    groups.get(row.opponent).push(row);
  }
  function restore(row) {
    const { packed, ...descriptor } = row;
    return restoreSnapshot(Buffer.from(packed, 'base64'), descriptor, targetChar);
  }
  return {
    groups,
    restore,
    targetChar,
    sample(char, rng) {
      const rows = groups.get(char);
      if (!rows?.length) throw Error('No training snapshots for opponent ' + char);
      return restore(rows[Math.floor(rng() * rows.length)]);
    },
  };
}

export function restoreSnapshot(packed, descriptor, targetChar) {
  const { key, state } = deserialize(inflateRawSync(packed));
  if (
    Object.keys(key).length !== Object.keys(descriptor).length ||
    Object.entries(descriptor).some(([k, v]) => !isDeepStrictEqual(key[k], v)) ||
    state.frame !== key.frame ||
    state.currentRound !== key.round ||
    state.players[key.side].characterId !== targetChar ||
    state.players[1 - key.side].characterId !== key.opponent
  )
    throw Error('Snapshot cache mismatch');
  const defender = state.players[1 - key.side];
  if (
    (key.category === 'guard_crush_followup' && ![143, 145].includes(defender.actionId)) ||
    (key.category === '22b_crush' && ![143, 145].includes(defender.actionId)) ||
    (key.category === 'remilia_22b' && ![560, 564].includes(defender.actionId)) ||
    (key.category === 'remilia_22b_defense' && defender.actionId !== 560) ||
    (key.category === 'remilia_564_punish' && defender.actionId !== 564)
  )
    throw Error('Invalid drill starting action');
  return { state, key };
}

export async function loadSharedTrainingPool(path, options) {
  const pool = await loadTrainingPool(path, options);
  const groups = new Map(),
    records = [];
  const original = pool.rows && new Map(pool.rows.map((row, index) => [row, index]));
  const indices = original && new Int32Array(pool.rows.length);
  let bytes = 0;
  for (const [char, rows] of pool.groups) {
    const start = records.length;
    for (const row of rows) {
      const { packed, ...descriptor } = row;
      if (indices) indices[original.get(row)] = records.length;
      const key = Buffer.from(JSON.stringify(descriptor));
      const state = Buffer.from(packed, 'base64');
      records.push([key, state]);
      bytes += key.length + state.length;
    }
    groups.set(char, [start, rows.length]);
  }
  const data = new Uint8Array(new SharedArrayBuffer(bytes));
  const offsets = new Uint32Array(new SharedArrayBuffer((records.length * 2 + 1) * 4));
  let offset = 0,
    i = 0;
  for (const record of records) {
    for (const part of record) {
      offsets[i++] = offset;
      data.set(part, offset);
      offset += part.length;
    }
  }
  offsets[i] = offset;
  return {
    data,
    offsets,
    groups,
    targetChar: pool.targetChar,
    indices,
    opponentModel: pool.opponentModel,
  };
}

// 工作线程按偏移表定位压缩记录，再按对手对应的区间采样。
export function attachTrainingPool({ data, offsets, groups, targetChar, indices, opponentModel }) {
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  function restore(index) {
    if (!Number.isInteger(index) || index < 0 || 2 * index + 2 >= offsets.length)
      throw Error('Invalid snapshot index');
    const i = 2 * index;
    const descriptor = JSON.parse(bytes.toString('utf8', offsets[i], offsets[i + 1]));
    return restoreSnapshot(
      bytes.subarray(offsets[i + 1], offsets[i + 2]),
      descriptor,
      targetChar ?? descriptor.targetChar,
    );
  }
  return {
    groups,
    opponentModel,
    at: indices && ((i) => restore(indices[i])),
    sample(char, rng) {
      const group = groups.get(char);
      if (!group) throw Error('No training snapshots for opponent ' + char);
      return restore(group[0] + Math.floor(rng() * group[1]));
    },
  };
}
