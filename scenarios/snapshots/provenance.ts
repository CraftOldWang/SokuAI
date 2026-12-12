/**
 * 【scenarios/ 场景层】核对训练快照来自哪些回放、合成练习或自对弈。
 * 快照池加载时比对独立摘要和分区清单，筛除来源冲突的记录。
 */

import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  sourceTypes,
  type SourceType,
  type LegacyKey,
  type LegacyRow,
  type Guard,
  type ReplaySources,
  type Replay,
  type Pin,
} from './types.ts';
import { remiliaCategories } from '../drills/index.ts';

import assert from 'node:assert/strict';
/** 对原始字节或文本计算十六进制 SHA-256，供文件身份比对。 */
export function sha256(bytes: Uint8Array | string) {
  return createHash('sha256').update(bytes).digest('hex');
}
/** 整池字节匹配外部审计摘要才标记 independently_audited，未提供摘要返回 unverified。 */
export function checkPoolProvenance(bytes: Uint8Array, verifiedSha256?: string) {
  if (verifiedSha256 === undefined) return 'unverified' as const;
  if (sha256(bytes) !== verifiedSha256) throw Error('Verified training pool SHA-256 mismatch');
  return 'independently_audited' as const;
}
/** 优先校验显式 sourceType，旧记录按类别推断生成方式，整池可信度另看 provenance。 */
export function snapshotSource(row: LegacyKey): SourceType {
  if (row.sourceType !== undefined) {
    if (!sourceTypes.includes(row.sourceType)) throw Error('Invalid snapshot sourceType');
    return row.sourceType;
  }
  return remiliaCategories.includes(row.category) ||
    row.category === 'remilia_22b' ||
    rivalTags.includes(row.category)
    ? 'synthetic_drill'
    : 'human_replay';
}
/** 用回放摘要、席位、回合与帧号定位同一回放中的唯一观察点。 */
export function replayIdentity(row: LegacyKey) {
  if (!row.sha256 || !/^[0-9a-f]{64}$/.test(row.sha256)) throw Error('Invalid replay SHA-256');
  return [row.sha256, row.side, row.round, row.frame].join('/');
}
/** 检查对局组、回放标识或内容摘要是否任一命中排除集合。 */
export function overlaps(
  row: { id?: string; replay?: string; set: string | number; sha256?: string },
  split: Guard,
) {
  return (
    split.sets.has(String(row.set)) ||
    split.ids.has(row.id ?? row.replay ?? '') ||
    split.hashes.has(row.sha256 ?? '')
  );
}
/** 统一文件 URL 和本地路径，拒绝直接指向受保护回放目录的输入。 */
export function inputPath(path: string | URL) {
  const absolute = resolve(path instanceof URL ? fileURLToPath(path) : path);
  if (/(?:^|[\\/])benchmarks[\\/]held-out(?:[\\/]|$)/i.test(absolute))
    throw Error('Protected path. Supply an independent exclusion manifest');
  return absolute;
}
/** 先检查输入路径，再以 UTF-8 读取并解析清单。 */
export async function readJson<T>(path: string | URL): Promise<T> {
  return JSON.parse(await readFile(inputPath(path), 'utf8'));
}
// Exclusion metadata must be supplied separately from benchmark payloads.
const partitionDir = process.env.TH123_PARTITION_DIR ?? process.env.TH123_TEST_PARTITION;
const partitionFile = (name: string) =>
  partitionDir
    ? pathToFileURL(resolve(partitionDir, name))
    : new URL('../../data/partitions/' + name, import.meta.url);
export const manifestPath = partitionDir
  ? partitionFile('manifest.json')
  : new URL('../../data/web-collect-rep/soku-top10-high/manifest.json', import.meta.url);
/** 将允许的排除清单名解析到独立分区目录。 */
export function exclusionPath(
  name:
    'pressure-benchmark-baseline.json' | 'held-out-replays.json' | 'combo-benchmark-baseline.json',
) {
  return inputPath(partitionFile(name));
}
export const baselinePath = partitionFile('pressure-benchmark-baseline.json');
export const grpoFormat = 'grpo-snapshots/v1';
export const youmuTags = ['22b_crush', 'remilia_22b', 'combo_confirm'];
export const rivalTags = [
  'air_gap',
  'charged_3a_uncovered',
  'charged_3a_covered',
  '236c_gap',
  '236b_gap',
];

/** 交叉核对回放清单和压制基线，返回可用行、排除集合及逐行检查函数。 */
export async function readPartition(
  source: string | URL = manifestPath,
  benchmark: string | URL = baselinePath,
) {
  const manifest = await readJson<ReplaySources['manifest']>(source);
  const baseline = await readJson<ReplaySources['pressure']>(benchmark);
  const byId = new Map(manifest.replays.map((row) => [row.id, row]));
  if (
    byId.size !== manifest.replays.length ||
    manifest.replays.some(
      (r) => !r.id || r.set == null || (source === manifestPath && !r.verified?.ok),
    )
  ) {
    throw Error('Invalid or duplicate replay in training manifest');
  }
  const sets = new Set<string>();
  for (const { set, replay, opponent } of baseline.snapshots) {
    const source = byId.get(replay);
    if (set == null || !source || String(source.set) !== String(set) || source.oppId !== opponent) {
      throw Error('Benchmark provenance mismatch: ' + replay);
    }
    sets.add(String(set));
  }
  if (sets.size !== 14) throw Error('Expected 14 held-out benchmark sets');
  const heldIds = new Set(manifest.replays.filter((r) => sets.has(String(r.set))).map((r) => r.id));
  function check({
    replay,
    set,
    opponent,
    side,
  }: Pick<LegacyKey, 'replay' | 'set' | 'opponent' | 'side'>) {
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

/** 整理需排除的对局组、回放编号及文件大小，先确认记录数和大小有效。 */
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

/** 从独立清单装配同时覆盖压制与连段基线的回放索引。 */
export async function protectedReplayIndex() {
  return createReplayIndex({
    manifest: await readJson<ReplaySources['manifest']>(manifestPath),
    pressure: await readJson<ReplaySources['pressure']>(baselinePath),
    pins: await readJson<Pin[]>(partitionFile('held-out-replays.json')),
    combo: await readJson<ReplaySources['combo']>(partitionFile('combo-benchmark-baseline.json')),
    replayRoot: fileURLToPath(new URL('.', manifestPath)),
  });
}
/** 根据传入清单建立候选索引，按需读取合格回放并核验内容。 */
export function createReplayIndex({ manifest, pressure, pins, combo, replayRoot }: ReplaySources) {
  const pressureSets = new Set(pressure.snapshots.map((row) => String(row.set)));
  const rows = new Map(manifest.replays.map((row) => [row.id, row]));
  const held = manifest.replays.filter((row) => pressureSets.has(String(row.set)));
  assert.equal(rows.size, manifest.replays.length);
  assert.equal(pressureSets.size, 14);
  assert.equal(held.length, 27);
  assert.equal(pins.length, 27);
  assert.equal(combo.snapshots.length, 60);
  assert.deepEqual(new Set(held.map((row) => row.id)), new Set(pins.map((row) => row.id)));
  for (const pin of pins) assert.equal(String(rows.get(pin.id)!.set), String(pin.set));
  for (const row of pressure.snapshots) {
    assert.ok(rows.has(row.replay) && pressureSets.has(String(rows.get(row.replay)!.set)));
    assert.equal(String(rows.get(row.replay)!.set), String(row.set));
  }
  const sizeOf = (row: Replay | undefined) => {
    assert.ok(row);
    assert.ok(Number.isSafeInteger(row.bytes) && row.bytes > 0, row.id);
    return row.bytes;
  };
  const pressureGuard = {
    sets: pressureSets,
    ids: new Set(pins.map((row) => row.id)),
    hashes: new Set(pins.map((row) => row.sha256)),
  };
  const comboGuard: Guard = {
    sets: new Set(combo.heldSets.map(String)),
    ids: new Set(),
    hashes: new Set(),
  };
  for (const row of [...combo.heldReplays, ...combo.snapshots]) {
    comboGuard.sets.add(String(row.set));
    comboGuard.ids.add('id' in row ? row.id : row.replay);
    comboGuard.hashes.add(row.sha256);
  }
  const sizes = new Set([...held, ...[...comboGuard.ids].map((id) => rows.get(id))].map(sizeOf));
  const eligible = (row: Replay | undefined): row is Replay =>
    row?.verified?.ok === true &&
    !overlaps(row, pressureGuard) &&
    !overlaps(row, comboGuard) &&
    !sizes.has(sizeOf(row));
  const reads = new Map<string, string>();
  async function read(id: string) {
    const row = rows.get(id);
    if (!eligible(row)) throw Error('Excluded replay before payload read: ' + id);
    const path = inputPath(resolve(replayRoot, row.file));
    const { size } = await stat(path);
    if (sizes.has(size) || size !== row.bytes)
      throw Error('Excluded replay by on-disk size: ' + id);
    const payload = await readFile(path);
    const digest = sha256(payload);
    if (
      payload.length !== size ||
      overlaps({ ...row, sha256: digest }, pressureGuard) ||
      overlaps({ ...row, sha256: digest }, comboGuard)
    )
      throw Error('Replay provenance changed: ' + id);
    reads.set(id, digest);
    return { row, payload, digest };
  }
  function verify(snapshots: LegacyKey[]) {
    const count = (split: Guard) => ({
      set: snapshots.filter((row) => split.sets.has(String(row.set))).length,
      replayId: snapshots.filter((row) => split.ids.has(row.replay)).length,
      sha256: snapshots.filter((row) => split.hashes.has(row.sha256 ?? '')).length,
    });
    const result = { pressure: count(pressureGuard), combo: count(comboGuard) };
    for (const value of Object.values(result))
      assert.deepEqual(value, { set: 0, replayId: 0, sha256: 0 });
    return {
      ...result,
      heldSets: pressureSets.size,
      heldReplayIds: pins.length,
      heldComboSnapshots: combo.snapshots.length,
      excludedSizes: sizes.size,
    };
  }
  return { rows, eligible, read, reads, verify };
}

/** 按来源和训练标签核验 GRPO 快照，返回审计统计。 */
export async function verifyGrpoRows(
  rows: LegacyKey[],
  index?: ReturnType<typeof createReplayIndex>,
) {
  index ??= await protectedReplayIndex();
  const seen = new Set<string>(),
    digests = new Map<string, string>();
  const audit = index.verify(rows);
  for (const row of rows) {
    const { replay, side, frame, round, category, targetChar, opponent, sha256: hash } = row;
    assert.ok(
      hash &&
        targetChar !== undefined &&
        /^[a-f0-9]{64}$/.test(hash) &&
        (side === 0 || side === 1) &&
        Number.isSafeInteger(frame) &&
        frame > 0 &&
        Number.isSafeInteger(round) &&
        round >= 0 &&
        Number.isInteger(opponent) &&
        opponent >= 0 &&
        opponent < 20,
      replay,
    );
    // 用录像摘要、视角、回合和帧定位同一快照，改名无法绕过去重。
    const id = replayIdentity(row);
    assert.ok(!seen.has(id), 'Duplicate GRPO snapshot: ' + id);
    seen.add(id);
    if (index.rows.has(replay)) {
      const source = index.rows.get(replay);
      assert.ok(
        snapshotSource(row) === 'human_replay' &&
          index.eligible(source) &&
          targetChar === 5 &&
          ['22b_crush', 'combo_confirm'].includes(category) &&
          String(source.set) === String(row.set) &&
          source.characters[side] === targetChar &&
          source.characters[1 - side] === opponent,
        'Invalid replay snapshot: ' + replay,
      );
      if (!digests.has(replay)) digests.set(replay, (await index.read(replay)).digest);
      assert.equal(hash, digests.get(replay), replay);
    } else {
      assert.ok(
        snapshotSource(row) === 'synthetic_drill' &&
          replay === row.set &&
          ((category === 'remilia_22b' &&
            targetChar === 5 &&
            opponent === 6 &&
            /^v4-3-remilia-seed-\d+$/.test(replay)) ||
            (rivalTags.includes(category) &&
              [0, 2, 6, 7, 13].includes(targetChar) &&
              opponent === 5 &&
              new RegExp(`^v4-3-counterplay-${targetChar}-\\d+$`).test(replay))),
        'Invalid simulation snapshot: ' + replay,
      );
    }
  }
  return audit;
}

/** 逐行核对压制池的回放摘要或合成种子，自对弈记录要求整池独立审计。 */
export async function verifyPressureRows(rows: LegacyRow[]) {
  const split = await readPartition();
  const source = new Map(split.rows.map((row) => [row.id, row]));
  const pins = await readJson<Pin[]>(partitionFile('held-out-replays.json'));
  const hashes = new Set(pins.map((pin) => pin.sha256));
  assert.equal(hashes.size, 27);
  assert.equal(pins.length, 27);
  const held = new Map(split.heldRows.map((row) => [row.id, row]));
  for (const pin of pins) {
    assert.match(pin.sha256, /^[0-9a-f]{64}$/);
    assert.equal(String(held.get(pin.id)?.set), String(pin.set));
  }
  assert.deepEqual(new Set(pins.map((pin) => pin.id)), split.heldIds);
  const sizes = new Set(split.heldRows.map((row) => row.bytes));
  const checked = new Map<string, string>();
  for (const row of rows) {
    if (snapshotSource(row) === 'synthetic_drill') {
      const id = 'v4-3-remilia-seed-' + row.seed;
      if (
        !remiliaCategories.includes(row.category) ||
        row.seed === undefined ||
        !Number.isInteger(row.seed) ||
        row.seed < 101 ||
        row.seed > 160 ||
        row.set !== id ||
        row.replay !== id ||
        row.side !== 0 ||
        row.opponent !== 6 ||
        !row.sha256 ||
        hashes.has(row.sha256) ||
        split.sets.has(id) ||
        split.heldIds.has(id)
      )
        throw Error('Invalid Remilia simulation provenance');
      continue;
    }
    if (snapshotSource(row) !== 'human_replay') throw Error('Self-play requires an audited pool');
    split.check(row);
    const replay = source.get(row.replay)!;
    if (!checked.has(row.replay)) {
      if (sizes.has(replay.bytes) || !Number.isSafeInteger(replay.bytes) || replay.bytes <= 0)
        throw Error('Excluded replay size');
      const file = inputPath(resolve(fileURLToPath(new URL('.', manifestPath)), replay.file));
      assert.equal((await stat(file)).size, replay.bytes);
      const bytes = await readFile(file);
      const hash = sha256(bytes);
      if (
        bytes.length !== replay.bytes ||
        hashes.has(hash) ||
        (replay.sha256 && hash !== replay.sha256)
      )
        throw Error('Replay provenance changed');
      checked.set(row.replay, hash);
    }
    if (row.sha256 && row.sha256 !== checked.get(row.replay))
      throw Error('Replay SHA-256 mismatch');
  }
}
