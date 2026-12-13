import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { getMoveFrameTiming, getMoveHitboxes } from '../../battle/queries/index.ts';
import {
  createMoveGeometryScratch,
  EDGE_SOURCE,
  projectMoveBoxes,
  writeMoveEdgeGap,
} from '../../battle/queries/move-geometry.ts';
import {
  getIndexedSequenceRemaining,
  logMoveTime,
  prepareMoveTiming,
  registerMoveActions,
  writeMoveTimingScalars,
} from '../../battle/queries/move-timing.ts';
import type { ActionSequence, AttackBox, BattleData, Box, MoveFrame } from '../../battle/types.ts';

const data = await loadMatchData();
const state = startMatch(data);
const template = data.actionSequences(5, 300);
assert.equal(template.kind, 'ok');
const base = template.sequences[0];
const baseFrame = base.frames?.[0];
assert.ok(baseFrame);

const hurtBox = (left: number, top: number, right: number, bottom: number): Box => ({
  left,
  top,
  right,
  bottom,
});
const attackBox = (left: number, top: number, right: number, bottom: number): AttackBox => ({
  ...hurtBox(left, top, right, bottom),
  hasExtra: 0,
  extra: null,
});
const body = hurtBox(-5, -10, 5, 0);
const strike = attackBox(0, -10, 25, 0);

function frame(
  duration: number,
  attackBoxes: AttackBox[] = [],
  hurtBoxes: Box[] = [body],
  override: Partial<MoveFrame['frameFlags']> = {},
): MoveFrame {
  return {
    ...baseFrame!,
    duration,
    attackBoxes,
    hurtBoxes,
    frameFlags: {
      ...baseFrame!.frameFlags,
      guardAvailable: false,
      cancellable: false,
      highJumpCancellable: false,
      atkAsHit: false,
      ...override,
    },
  };
}

function sequence(frames: MoveFrame[], isLoop = false): ActionSequence {
  return {
    ...base,
    frames,
    isLoop,
    poses: frames.map((entry) => ({
      ...base.poses[0],
      duration: entry.duration,
      hitBoxes: entry.attackBoxes,
      hurtBoxes: entry.hurtBoxes,
      flags: entry.frameFlags,
      cancellable: entry.frameFlags.cancellable,
      highJumpCancellable: entry.frameFlags.highJumpCancellable,
    })),
  };
}

function withSequences(
  sequences: ActionSequence[],
  origin: 'sourced' | 'placeholder' = 'sourced',
): BattleData {
  return {
    ...data,
    actionSequences(characterId, actionId) {
      return actionId === 300
        ? { kind: 'ok', origin, resolvedActionId: actionId, sequences }
        : data.actionSequences(characterId, actionId);
    },
  };
}

test('Youmu 5A timing uses the real sequence and an indexed guard fallback', () => {
  const self = { ...state.players[0], actionId: 300, poseId: 0, poseFrame: 0 };
  const out = new Float32Array(33);
  const scratch = createMoveGeometryScratch();
  writeMoveTimingScalars(data, self, state.players[1], out, 0, scratch);
  assert.deepEqual(Array.from(out.subarray(0, 5)), [6, 6, 3, 18, 0].map(logMoveTime));
  assert.equal(getIndexedSequenceRemaining(data, self), 18);
  assert.strictEqual(prepareMoveTiming(data), prepareMoveTiming(data));
  assert.equal(getIndexedSequenceRemaining(data, { ...self, poseId: 99 }), -1);
  assert.equal(logMoveTime(65535), 1);
  assert.equal(logMoveTime(99999), 1);
});

test('loop wrap and multihit gaps use frame time and index every move once', () => {
  const hit = frame(2, [strike]);
  const fixture = withSequences([
    sequence([frame(3), hit, frame(4), hit, frame(6)], true),
    sequence([frame(7)], true),
  ]);
  const out = new Float32Array(33);
  const scratch = createMoveGeometryScratch();
  const self = { ...state.players[0], actionId: 300, poseId: 2, poseFrame: 1 };
  const opp = state.players[1];
  const lookup = fixture.actionSequences;
  let moveLookups = 0;
  fixture.actionSequences = (character, action) => {
    if (action === 300) moveLookups++;
    return lookup(character, action);
  };
  registerMoveActions(fixture, [[5, [300]]]);
  assert.equal(moveLookups, 0);
  writeMoveTimingScalars(fixture, self, opp, out, 0, scratch);
  assert.deepEqual(Array.from(out.subarray(0, 6)), [...[3, 3, 2, 11, 0].map(logMoveTime), 1]);
  assert.equal(out[30], EDGE_SOURCE.NEXT_ATTACK);
  self.poseId = 4;
  self.poseFrame = 2;
  writeMoveTimingScalars(fixture, self, opp, out, 0, scratch);
  assert.deepEqual(Array.from(out.subarray(0, 5)), [3, 7, 0, 4, 4].map(logMoveTime));
  self.sequenceId = 1;
  self.poseId = 0;
  writeMoveTimingScalars(fixture, self, opp, out, 0, scratch);
  assert.deepEqual(Array.from(out.subarray(0, 6)), [-1, -1, 0, logMoveTime(5), logMoveTime(5), 1]);
  assert.equal(out[30], EDGE_SOURCE.CURRENT_HURT);
  assert.equal(moveLookups, 1);
});

test('synthetic tails, placeholders and missing frames leave timing unavailable', () => {
  const real = sequence([frame(2, [strike])]);
  const synthetic = sequence([frame(0, [], [])], true);
  const empty = sequence([]);
  const out = new Float32Array(33);
  const scratch = createMoveGeometryScratch();
  const self = { ...state.players[0], actionId: 300, sequenceId: 1, poseId: 0, poseFrame: 0 };
  const fixture = withSequences([real, synthetic, empty]);
  for (const sequenceId of [1, 2, 4]) {
    self.sequenceId = sequenceId;
    writeMoveTimingScalars(fixture, self, state.players[1], out, 0, scratch);
    assert.deepEqual(Array.from(out.subarray(0, 6)), [-1, -1, -1, -1, -1, 0]);
    assert.equal(out[13], Math.fround(25 / 1280));
    assert.equal(out[30], EDGE_SOURCE.MISSING);
  }
  for (const testFixture of [
    withSequences([real], 'placeholder'),
    withSequences([{ ...real, frames: null }]),
  ]) {
    assert.equal(getIndexedSequenceRemaining(testFixture, { ...self, sequenceId: 0 }), -1);
  }
  // Youmu's last action has real sequences followed by synthetic loop tails.
  const realAssetAction = { ...self, actionId: 999 };
  assert.ok(getIndexedSequenceRemaining(data, { ...realAssetAction, sequenceId: 8 }) > 0);
  assert.equal(getIndexedSequenceRemaining(data, { ...realAssetAction, sequenceId: 9 }), -1);
  assert.equal(getMoveFrameTiming(data, 5, 999, 9), null);
  assert.equal(getMoveHitboxes(data, 5, 999, 9), null);
});

test('effective framePoseId, atkAsHit, mirrored facing and geometry fallback order', () => {
  const attacking = frame(4, [strike]);
  const defending = frame(4, [attackBox(-5, -10, 5, 0)], [hurtBox(-50, -10, 50, 0)], {
    atkAsHit: true,
  });
  const fixture = withSequences([sequence([frame(3), attacking, defending])]);
  const self = {
    ...state.players[0],
    actionId: 300,
    poseId: 0,
    poseFrame: 0,
    positionX: 100,
    direction: 1 as const,
  };
  const opp = {
    ...state.players[1],
    actionId: 300,
    poseId: 0,
    framePoseId: 2,
    positionX: 140,
    direction: -1 as const,
  };
  const out = new Float32Array(33);
  const scratch = createMoveGeometryScratch();
  writeMoveTimingScalars(fixture, self, opp, out, 0, scratch);
  assert.deepEqual([scratch.source, scratch.gapX, scratch.gapY], [EDGE_SOURCE.NEXT_ATTACK, 10, 0]);
  writeMoveTimingScalars(fixture, { ...self, framePoseId: 1 }, opp, out, 0, scratch);
  assert.deepEqual(
    [scratch.source, scratch.gapX, scratch.gapY],
    [EDGE_SOURCE.CURRENT_ATTACK, 10, 0],
  );
  writeMoveTimingScalars(
    fixture,
    { ...self, direction: -1, framePoseId: 1, positionX: 140 },
    { ...opp, direction: 1, positionX: 100 },
    out,
    0,
    scratch,
  );
  assert.deepEqual(
    [scratch.source, scratch.gapX, scratch.gapY],
    [EDGE_SOURCE.CURRENT_ATTACK, 10, 0],
  );
  writeMoveEdgeGap(self, opp, frame(3), undefined, defending, scratch);
  assert.deepEqual([scratch.source, scratch.gapX, scratch.gapY], [EDGE_SOURCE.CURRENT_HURT, 30, 0]);
  writeMoveEdgeGap(self, opp, frame(3), undefined, frame(3, [], []), scratch);
  assert.deepEqual([scratch.source, scratch.gapX, scratch.gapY], [EDGE_SOURCE.MISSING, 0, 0]);
});

test('engine axis projection uses the live transform and closest ties follow box order', () => {
  const self = { ...state.players[0], positionX: 100, positionY: 200, direction: 1 as const };
  const out = new Int32Array(4);
  const boxes = [attackBox(2, -4, 8, 0)];
  projectMoveBoxes(self, boxes, true, true, out, 90, 2, -1);
  assert.deepEqual(Array.from(out), [101, 105, 195, 201]);
  projectMoveBoxes({ ...self, direction: -1 }, boxes, true, true, out, 90, 2, -1);
  assert.deepEqual(Array.from(out), [95, 99, 195, 201]);
  const extra = { ...attackBox(0, 0, 10, 4), hasExtra: 1, extra: hurtBox(4, -3, 6, 7) };
  projectMoveBoxes(self, [extra], true, true, out, 90, 2, -1);
  assert.deepEqual(Array.from(out), [100, 110, 193, 203]);

  const scratch = createMoveGeometryScratch();
  writeMoveEdgeGap(
    { ...self, positionX: 0, positionY: 0 },
    { ...self, positionX: 100, positionY: 0 },
    frame(4, [attackBox(90, 4, 97, 8), attackBox(90, 3, 96, 8)]),
    undefined,
    frame(4, [], [hurtBox(0, -4, 4, 0)]),
    scratch,
  );
  assert.deepEqual([scratch.gapX, scratch.gapY], [3, 4]);
});
