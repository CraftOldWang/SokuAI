// 链路六 · 为 GRPO 快照池核对录像来源、留出集和模拟样本的角色及类别。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { baselinePath, manifestPath } from './training-snapshot-pool.mjs';

export const grpoFormat = 'grpo-snapshots/v1';
export const youmuTags = ['22b_crush', 'remilia_22b', 'combo_confirm'];
export const rivalTags = [
  'air_gap',
  'charged_3a_uncovered',
  'charged_3a_covered',
  '236c_gap',
  '236b_gap',
];
const readJson = async (path) => JSON.parse(await readFile(path, 'utf8'));
export const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const root = fileURLToPath(new URL('.', manifestPath));

export async function protectedReplayIndex() {
  const [manifest, pressure, pins, combo] = await Promise.all([
    readJson(manifestPath),
    readJson(baselinePath),
    readJson(new URL('../../benchmarks/held-out/held-out-replays.json', import.meta.url)),
    readJson(new URL('../../benchmarks/held-out/combo-benchmark-baseline.json', import.meta.url)),
  ]);
  return createReplayIndex({ manifest, pressure, pins, combo, replayRoot: root });
}

export function createReplayIndex({ manifest, pressure, pins, combo, replayRoot }) {
  const pressureSets = new Set(pressure.snapshots.map((row) => String(row.set)));
  const rows = new Map(manifest.replays.map((row) => [row.id, row]));
  const held = manifest.replays.filter((row) => pressureSets.has(String(row.set)));
  assert.equal(rows.size, manifest.replays.length);
  assert.equal(pressureSets.size, 14);
  assert.equal(held.length, 27);
  assert.equal(pins.length, 27);
  assert.equal(combo.snapshots.length, 60);
  assert.deepEqual(new Set(held.map((row) => row.id)), new Set(pins.map((row) => row.id)));
  for (const pin of pins) assert.equal(String(rows.get(pin.id).set), String(pin.set));
  for (const row of pressure.snapshots) {
    assert.ok(rows.has(row.replay) && pressureSets.has(String(rows.get(row.replay).set)));
    assert.equal(String(rows.get(row.replay).set), String(row.set));
  }
  const sizeOf = (row) => {
    assert.ok(Number.isSafeInteger(row.bytes) && row.bytes > 0, row.id);
    return row.bytes;
  };
  const pressureGuard = {
    sets: pressureSets,
    ids: new Set(pins.map((row) => row.id)),
    hashes: new Set(pins.map((row) => row.sha256)),
  };
  const comboGuard = {
    sets: new Set(combo.heldSets.map(String)),
    ids: new Set(),
    hashes: new Set(),
  };
  for (const row of [...combo.heldReplays, ...combo.snapshots]) {
    comboGuard.sets.add(String(row.set));
    comboGuard.ids.add(row.id ?? row.replay);
    comboGuard.hashes.add(row.sha256);
  }
  const sizes = new Set([...held, ...[...comboGuard.ids].map((id) => rows.get(id))].map(sizeOf));
  function overlaps(row, split) {
    return (
      split.sets.has(String(row.set)) ||
      split.ids.has(row.id ?? row.replay) ||
      split.hashes.has(row.sha256)
    );
  }
  const eligible = (row) =>
    row?.verified?.ok === true &&
    !overlaps(row, pressureGuard) &&
    !overlaps(row, comboGuard) &&
    !sizes.has(sizeOf(row));
  const reads = new Map();
  async function read(id) {
    const row = rows.get(id);
    if (!eligible(row)) throw Error('Excluded replay before payload read: ' + id);
    const path = resolve(replayRoot, row.file);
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
  function verify(snapshots) {
    const count = (split) => ({
      set: snapshots.filter((row) => split.sets.has(String(row.set))).length,
      replayId: snapshots.filter((row) => split.ids.has(row.replay)).length,
      sha256: snapshots.filter((row) => split.hashes.has(row.sha256)).length,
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

export async function verifyGrpoRows(rows, index) {
  index ??= await protectedReplayIndex();
  const seen = new Set(),
    digests = new Map();
  const audit = index.verify(rows);
  for (const row of rows) {
    const { replay, side, frame, round, category, targetChar, opponent, sha256: hash } = row;
    assert.ok(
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
    const id = `${hash}/${side}/${round}/${frame}`;
    assert.ok(!seen.has(id), 'Duplicate GRPO snapshot: ' + id);
    seen.add(id);
    if (index.rows.has(replay)) {
      const source = index.rows.get(replay);
      assert.ok(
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
