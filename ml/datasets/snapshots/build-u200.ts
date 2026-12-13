/** Build the Track 2 continuation pool from the two training catalogs, then audit every row.
 * Run extract-u200-iku.ts first. No benchmark payloads or generated game states are inputs.
 */
import assert from 'node:assert/strict';
import { readFileSync, realpathSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { initializeReplay, loadMatchData, replayStepper } from '../../../battle/engine.ts';
import { MATCH_PHASE } from '../../../battle/constants/common.ts';
import { LocalSimulatorRuntime } from '../../../battle/runtime.ts';
import {
  canAttemptBorderEscape,
  collectProjectileThreatSummary,
  createProjectileThreatScratch,
  getTopCardAffordable,
  isGuardAction,
  isWakeupAction,
} from '../../../battle/queries/index.ts';
import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
import {
  grpoFormat,
  inputPath,
  packSnapshot,
  replayIdentity,
  sha256,
  unpackSnapshot,
  loadTrainingPool,
  type Replay,
  type SnapshotRow,
} from '../../../scenarios/snapshots/index.ts';
import { parseReplayBinary } from '../replay-io.ts';
import { loadU200ReplayFence, verifyU200IkuSnapshots } from './extract-u200-iku.ts';

const root = resolve(import.meta.dirname, '../../..');
const original = resolve(root, 'output/overnight-2026-12-13');
const track = resolve(root, 'output/track2');
const out = resolve(track, 'human_snapshots');
const opponents = [0, 2, 5, 6, 7];
const quotas = new Map<string, number>([
  ['guard_2dd', 20],
  ['sakuya_projectile', 10],
  ['sakuya_wakeup', 10],
  ['mirror_aerial', 10],
  ['mirror_anti_air', 10],
  ['mid_306', 10],
  ['mid_307', 10],
  ['mid_415', 10],
]);
for (const phase of ['precast', 'blocked'])
  for (const hand of ['absent', 'buried', 'affordable']) quotas.set(phase + '_623c_' + hand, 5);

// Buried cancels rarely reach contact in the training split. Keep ten examples per hand condition.
quotas.set('precast_623c_buried', 9);
quotas.set('blocked_623c_buried', 1);

async function sources() {
  const pool = readFileSync(resolve(original, 'human_snapshots/pool.json'));
  const manifest = readFileSync(resolve(original, 'r3-manifest.json'));
  const { selection, split } = JSON.parse(
    readFileSync(resolve(track, 'bc_dataset/verification.json'), 'utf8'),
  );
  const previous = JSON.parse(pool.toString()) as { snapshots: SnapshotRow[] };
  const audit = JSON.parse(readFileSync(resolve(original, 'human_snapshots/audit.json'), 'utf8'));
  assert.equal(sha256(pool), audit.sha256);
  assert.equal(sha256(manifest), audit.manifestSha256);
  assert.equal(sha256(manifest), selection.sha256);
  assert.equal(selection.overlap, 0);
  const base = previous.snapshots;
  assert.equal(base.length, 200);
  for (const id of opponents) assert.equal(base.filter((r) => r.opponent === id).length, 40);
  const fence = await loadU200ReplayFence();
  const { replays } = JSON.parse(manifest.toString()) as { replays: Replay[] };
  assert.equal(replays.length, 300);
  const training = replays.filter(
    (r) =>
      opponents.includes(r.oppId) &&
      split.trainSets.includes(String(r.set)) &&
      !split.valSets.includes(String(r.set)) &&
      !fence.excludedSets.has(String(r.set)) &&
      !fence.excludedIds.has(r.id) &&
      !fence.excludedSizes.has(r.bytes) &&
      !fence.excludedHashes.has(r.sha256!),
  );
  function read(row: Replay) {
    const file = inputPath(resolve(original, row.file));
    assert.match(row.id, /^[\w-]+$/);
    assert.equal(
      file,
      resolve(root, 'data/web-collect-rep/soku-top10-high/replays', row.id + '.rep'),
    );
    assert.equal(file, realpathSync(file));
    assert.ok(row.verified?.ok);
    assert.equal(statSync(file).size, row.bytes);
    const bytes = readFileSync(file);
    assert.equal(bytes.length, row.bytes);
    assert.equal(sha256(bytes), row.sha256);
    const replay = parseReplayBinary(bytes);
    assert.equal(replay.frameCount, row.verified.frameCount);
    assert.deepEqual([replay.player1.character.id, replay.player2.character.id], row.characters);
    assert.deepEqual([replay.player1.deck.length, replay.player2.deck.length], [20, 20]);
    return replay;
  }
  const byId = new Map(training.map((r) => [r.id, r]));
  const verified = new Set<string>();
  for (const key of base) {
    const row = byId.get(key.replay);
    assert.ok(row, key.replay);
    assert.equal(key.sourceType, 'human_replay');
    assert.equal(key.set, row.set);
    assert.equal(key.sha256, row.sha256);
    assert.equal(row.characters[key.side], 5);
    assert.equal(row.characters[1 - key.side], key.opponent);
    if (!verified.has(row.id)) read(row);
    verified.add(row.id);
  }
  return {
    base,
    training,
    read,
    validationSets: new Set<string>(split.valSets),
    baseSha256: audit.sha256,
    excludedSets: fence.excludedSets.size,
    excludedIds: fence.excludedIds.size,
    excludedSizes: fence.excludedSizes.size,
  };
}

function branch(state: BattleState, data: BattleData, side: Side, be: boolean) {
  const sim = new LocalSimulatorRuntime(structuredClone(state), data);
  const forward = state.players[side].direction === 1 ? 8 : 4;
  const motion = be ? [130, 2, 130] : [forward, 2, forward | 2 | 64];
  for (let i = 0; i < (be ? 3 : 35); i++) {
    const word = motion[i] ?? 0,
      guard = be ? 0 : forward;
    const result = sim.step(side ? guard : word, side ? word : guard);
    if (
      result.engineEvents?.some((e) =>
        be
          ? e.kind === 'borderEscape' && e.side === side
          : e.kind === 'blockedContact' && e.actionId === 521 && e.side !== side,
      )
    )
      return true;
  }
  return false;
}
const scratch = createProjectileThreatScratch();

function situation(
  state: BattleState,
  data: BattleData,
  side: Side,
  wanted: (category: string) => boolean,
) {
  const p = state.players[side],
    q = state.players[1 - side];
  const distance = Math.abs(p.positionX - q.positionX);
  const free = (a: number) => a < 50 || (a >= 200 && a <= 214);
  if (
    (p.actionId === 521 && p.hitstop > 0 && p.collisionType === 2 && isGuardAction(q.actionId)) ||
    (free(p.actionId) &&
      !p.hitstop &&
      p.positionY === 0 &&
      distance <= 110 &&
      q.positionY === 0 &&
      (free(q.actionId) || isGuardAction(q.actionId)) &&
      state.frame % 4 === 0)
  ) {
    const slot = p.hand.cards.findIndex((card) => card.id === 202 || card.id === 205);
    const hand =
      slot < 0
        ? 'absent'
        : slot > 0
          ? 'buried'
          : getTopCardAffordable(state, p)
            ? 'affordable'
            : null;
    const blocked = p.actionId === 521;
    const category = (blocked ? 'blocked' : 'precast') + '_623c_' + hand;
    if (hand && wanted(category) && (blocked || branch(state, data, side, false))) return category;
  }
  if (
    wanted('guard_2dd') &&
    !p.hitstop &&
    canAttemptBorderEscape({ state, data }, p) &&
    p.positionY === 0 &&
    branch(state, data, side, true)
  )
    return 'guard_2dd';
  if (q.characterId === 2) {
    if (isWakeupAction(p.actionId) && distance <= 280) return 'sakuya_wakeup';
    if (
      wanted('sakuya_projectile') &&
      free(p.actionId) &&
      !p.hitstop &&
      state.objectManagers[1 - side].order.length
    ) {
      const v = collectProjectileThreatSummary(state, data, side, scratch);
      if (v[0] && scratch.nearestDistances[0] < 240 && v[1] * 1280 * v[3] + v[2] * 600 * v[4] < 0)
        return 'sakuya_projectile';
    }
  }
  if (
    q.characterId === 5 &&
    !p.hitstop &&
    !q.hitstop &&
    distance < 245 &&
    q.positionY > 40 &&
    q.positionY < 220
  ) {
    if (free(p.actionId) && free(q.actionId) && p.positionY > 40) return 'mirror_aerial';
    if (
      p.positionY === 0 &&
      free(p.actionId) &&
      q.speedY < 0 &&
      (free(q.actionId) || [306, 307, 308].includes(q.actionId))
    )
      return 'mirror_anti_air';
  }
  if (
    distance >= 100 &&
    distance <= 250 &&
    [306, 307, 415].includes(p.actionId) &&
    p.currentFrame <= 1 &&
    !p.hitstop &&
    (free(q.actionId) || isGuardAction(q.actionId))
  )
    return 'mid_' + p.actionId;
  return null;
}

function extract({ base, training, read }: Awaited<ReturnType<typeof sources>>, data: BattleData) {
  const rows: SnapshotRow[] = [],
    remaining = new Map(quotas);
  for (const r of training) {
    if (!remaining.size) break;
    // Skip matches that cannot supply any of the remaining character-specific situations.
    if (
      ![...remaining.keys()].some((k) =>
        k.startsWith('sakuya_') ? r.oppId === 2 : k.startsWith('mirror_') ? r.oppId === 5 : true,
      )
    )
      continue;
    const replay = read(r),
      state = initializeReplay(replay, data, {});
    let guardSide: number | undefined;
    const step = replayStepper(state, data, {
      event(e) {
        if (e.kind === 'blockedContact' && e.actionId === 521) guardSide = e.side;
      },
    });
    const used = new Set<string>(),
      taken = base.filter((k) => k.replay === r.id).map((k) => k.frame);
    const wanted = (category: string) => remaining.has(category) && !used.has(category);
    while (
      state.inputIndex < replay.frameCount &&
      state.matchState !== MATCH_PHASE.MATCH_END &&
      [...remaining.keys()].some(wanted)
    ) {
      assert.ok(state.frame < replay.frameCount + 10000);
      guardSide = undefined;
      step(
        replay.player1.inputWords[state.inputIndex],
        replay.player2.inputWords[state.inputIndex],
      );
      if (
        state.matchState !== MATCH_PHASE.FIGHTING ||
        state.players.some((p) => p.hp < 500) ||
        taken.some((f) => Math.abs(f - state.frame) < 45)
      )
        continue;
      for (const side of [0, 1] as const) {
        if (r.characters[side] !== 5) continue;
        const category = situation(state, data, side, wanted);
        if (
          !category ||
          !wanted(category) ||
          (category.startsWith('blocked_') && guardSide !== 1 - side)
        )
          continue;
        rows.push(
          packSnapshot(
            {
              sourceType: 'human_replay',
              targetChar: 5,
              side,
              opponent: r.oppId,
              category,
              tag: category,
              replay: r.id,
              set: r.set,
              sha256: r.sha256,
              frame: state.frame,
              round: state.currentRound,
            },
            state,
          ),
        );
        const need = remaining.get(category)! - 1;
        if (need) remaining.set(category, need);
        else remaining.delete(category);
        used.add(category);
        taken.push(state.frame);
        break;
      }
    }
  }
  assert.equal(
    remaining.size,
    0,
    'Unfilled quotas: ' + JSON.stringify(Object.fromEntries(remaining)),
  );
  return rows;
}

function checkNumbers(value: unknown, seen = new WeakSet<object>()) {
  if (typeof value === 'number') assert.ok(Number.isFinite(value), 'Non-finite battle state');
  if (!value || typeof value !== 'object' || seen.has(value)) return;
  seen.add(value);
  if (ArrayBuffer.isView(value)) {
    if (value instanceof Float32Array || value instanceof Float64Array)
      assert.ok(value.every(Number.isFinite));
    return;
  }
  const children =
    value instanceof Map
      ? value.entries()
      : value instanceof Set
        ? value.values()
        : Object.values(value);
  for (const child of children) checkNumbers(child, seen);
}

function validate(rows: SnapshotRow[], data: BattleData) {
  const keys = new Set<string>();
  const counts = new Map<string, number>();
  let minHP = Infinity;
  for (const row of rows) {
    const identity = replayIdentity(row);
    assert.ok(!keys.has(identity), identity);
    keys.add(identity);
    assert.equal(row.sourceType, 'human_replay');
    assert.equal(row.targetChar, 5);
    assert.ok([...opponents, 13].includes(row.opponent));
    const { state } = unpackSnapshot(row);
    const runtime = new LocalSimulatorRuntime(state, data);
    runtime.loadSnapshot(runtime.saveSnapshot());
    if (quotas.has(row.category)) {
      assert.equal(
        situation(runtime.borrowFrameState(), data, row.side, (c) => c === row.category),
        row.category,
        identity,
      );
    }
    for (let frame = 0; frame <= 5; frame++) {
      if (frame) runtime.step(0, 0);
      const live = runtime.borrowFrameState();
      assert.equal(live.frame, row.frame + frame, identity);
      assert.equal(live.players[row.side].characterId, 5);
      assert.equal(live.players[1 - row.side].characterId, row.opponent);
      checkNumbers(live);
      for (const p of live.players) {
        assert.ok(Number.isFinite(p.hp) && p.hp > 0, identity);
        minHP = Math.min(minHP, p.hp);
      }
    }
    const key = [row.opponent, row.category, row.sourceType].join('/');
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  for (const [category, n] of quotas)
    assert.equal(rows.filter((r) => r.category === category).length, n, category);
  const breakdown = Array.from(counts, ([key, count]) => {
    const [id, category, sourceType] = key.split('/');
    return { characterId: Number(id), category, sourceType, count };
  }).sort((a, b) => a.characterId - b.characterId || a.category.localeCompare(b.category));
  return { restored: keys.size, advancedFrames: keys.size * 5, minHP, errors: 0, breakdown };
}

const data = await loadMatchData([...opponents, 13]);
const source = await sources();
const file = resolve(out, 'pool_u200.json');
const verifyOnly = process.argv.includes('--verify');
const candidate = verifyOnly ? file : file + '.tmp';
if (!verifyOnly) {
  const { snapshots: iku } = JSON.parse(readFileSync(resolve(out, 'iku_u200.json'), 'utf8')) as {
    snapshots: SnapshotRow[];
  };
  const snapshots = [...source.base, ...iku, ...extract(source, data)];
  writeFileSync(
    candidate,
    JSON.stringify({ format: grpoFormat, targetChar: 5, source: 'human_replay', snapshots }),
  );
}
const bytes = readFileSync(candidate);
const digest = sha256(bytes);
if (verifyOnly) {
  const recipe = JSON.parse(
    readFileSync(resolve(root, 'ml/train/recipes/youmu_ppo_track2_u200.json'), 'utf8'),
  );
  assert.equal(resolve(root, recipe.snapshotPoolPath), file);
  assert.equal(digest, recipe.snapshotPoolSha256);
}
const { snapshots } = JSON.parse(bytes.toString()) as { snapshots: SnapshotRow[] };
assert.ok(snapshots.every((s) => !source.validationSets.has(String(s.set))));
assert.deepEqual(snapshots.slice(0, 200), source.base);
const iku = snapshots.slice(200, 240);
assert.equal(iku.length, 40);
const partition = await verifyU200IkuSnapshots(iku);
const audited = new Set<string>();
for (const row of snapshots.slice(240)) {
  const replay = source.training.find((r) => r.id === row.replay);
  assert.ok(replay && quotas.has(row.category));
  assert.equal(row.sha256, replay.sha256);
  assert.equal(row.set, replay.set);
  assert.equal(row.opponent, replay.oppId);
  if (!audited.has(replay.id)) source.read(replay);
  audited.add(replay.id);
}
const pool = await loadTrainingPool(candidate, {
  verifiedSha256: digest,
  sourceType: 'human_replay',
});
assert.equal(pool.rows.length, snapshots.length);
const report = {
  sha256: digest,
  bytes: bytes.length,
  baseSha256: source.baseSha256,
  training: {
    excludedSets: source.excludedSets,
    excludedIds: source.excludedIds,
    excludedSizes: source.excludedSizes,
    heldOutOverlap: 0,
    bcValOverlap: 0,
  },
  iku: partition,
  targets: Object.fromEntries(quotas),
  ...validate(snapshots, data),
};
if (!verifyOnly) {
  renameSync(candidate, file);
  writeFileSync(resolve(out, 'audit_u200.json'), JSON.stringify(report, null, 2));
}
console.log(JSON.stringify(report, null, 2));
