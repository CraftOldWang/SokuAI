import type { ActionSequence, BattleData, MoveFrame, PlayerState } from '../types.ts';
import { getRemainingCollisions } from './index.ts';
import { GRAZE_DISABLED } from './combat-fields.ts';
import { writeMoveEdgeGap, type MoveGeometryScratch } from './move-geometry.ts';

const MAX_TIME = 65535;
const logTime = new Float32Array(MAX_TIME + 1);
for (let i = 0; i < logTime.length; i++) {
  logTime[i] = Math.log1p(i) / Math.log(65536);
}

/** Convert frame counts to a shared scale. The unavailable sentinel remains -1. */
export function logMoveTime(frames: number): number {
  if (!Number.isFinite(frames) || frames === -1) return frames;
  return logTime[Math.trunc(Math.min(MAX_TIME, Math.max(0, frames)))];
}

const POSE_START = 0;
const POSE_NEXT_HIT = 1;
const POSE_NEXT_ACTIVE = 2;
const POSE_ACTIVE_REMAINING = 3;
const POSE_SEQUENCE_REMAINING = 4;
const POSE_RECOVERY_REMAINING = 5;
const POSE_STRIDE = 6;
const FORWARD = 0;
const BACK = 1;
const UP = 2;
const DOWN = 3;
const DAMAGE = 4;
const HITSTOP_ATTACKER = 5;
const HITSTOP_DEFENDER = 6;
const BLOCKSTOP_ATTACKER = 7;
const BLOCKSTOP_DEFENDER = 8;
const ANY_CANCELLABLE = 9;
const ANY_HIGH_JUMP_CANCELLABLE = 10;

interface IndexedSequence {
  readonly frames: readonly MoveFrame[];
  readonly timing: Int32Array;
  readonly startup: number;
  readonly loops: boolean;
}

interface IndexedMove {
  readonly maxima: Float32Array;
  readonly sequences: ReadonlyArray<IndexedSequence | undefined>;
}

type ActionIds = Iterable<readonly [characterId: number, actionIds: Iterable<number>]>;

export interface MoveTimingIndex {
  readonly moves: Map<number, Map<number, IndexedMove | undefined>>;
}

const pending = new WeakMap<BattleData, ActionIds>();
const indexes = new WeakMap<BattleData, MoveTimingIndex>();

/** Associate engine asset IDs without decoding moves for legacy consumers. */
export function registerMoveActions(data: BattleData, actionIds: ActionIds): void {
  pending.set(data, actionIds);
}

/** Build once per data provider. Without an asset catalog, index each queried move on demand. */
export function prepareMoveTiming(data: BattleData): MoveTimingIndex {
  let index = indexes.get(data);
  if (!index) {
    index = { moves: new Map() };
    indexes.set(data, index);
  }
  const actionIds = pending.get(data);
  if (actionIds) {
    pending.delete(data);
    for (const [characterId, ids] of actionIds) {
      for (const actionId of ids) indexMove(index, data, characterId, actionId);
    }
  }
  return index;
}

function compileSequence(
  sequence: ActionSequence,
  maxima: Float32Array,
): IndexedSequence | undefined {
  const { frames, poses } = sequence;
  if (!frames?.length || frames.length !== poses.length) return;

  // Synthetic tails are exposed as sourced sequences with zero-duration frames.
  let total = 0;
  let firstActive = -1;
  let startup = -1;
  const timing = new Int32Array(poses.length * POSE_STRIDE);
  for (let i = 0; i < poses.length; i++) {
    const pose = poses[i];
    timing[i * POSE_STRIDE + POSE_START] = total;
    if (firstActive < 0 && pose.hitBoxes.length) {
      firstActive = i;
      startup = total;
    }
    total += pose.duration;
  }
  if (total <= 0) return;

  let nextActive = sequence.isLoop ? firstActive : -1;
  let nextHit = nextActive >= 0 ? total + startup : -1;
  let activeRemaining = 0;
  let recovery = 0;
  let laterHit = false;
  for (let i = poses.length - 1; i >= 0; i--) {
    const pose = poses[i];
    const offset = i * POSE_STRIDE;
    const start = timing[offset + POSE_START];
    if (pose.hitBoxes.length) {
      laterHit = true;
      nextActive = i;
      nextHit = start;
      activeRemaining += pose.duration;
      for (const box of pose.hitBoxes) {
        maxima[FORWARD] = Math.max(maxima[FORWARD], box.left, box.right);
        maxima[BACK] = Math.max(maxima[BACK], -box.left, -box.right);
        maxima[UP] = Math.max(maxima[UP], -box.top, -box.bottom);
        maxima[DOWN] = Math.max(maxima[DOWN], box.top, box.bottom);
      }
    }
    // A gap between active poses still belongs to the attack, like recoveryLeft.
    recovery =
      laterHit || pose.cancellable || pose.highJumpCancellable || pose.flags.guardAvailable
        ? 0
        : pose.duration + recovery;
    timing[offset + POSE_NEXT_HIT] = nextHit < 0 ? -1 : nextHit - start;
    timing[offset + POSE_NEXT_ACTIVE] = nextActive;
    timing[offset + POSE_ACTIVE_REMAINING] = activeRemaining;
    timing[offset + POSE_SEQUENCE_REMAINING] = total - start;
    timing[offset + POSE_RECOVERY_REMAINING] = recovery;
    maxima[DAMAGE] = Math.max(maxima[DAMAGE], pose.damage);
    maxima[HITSTOP_ATTACKER] = Math.max(maxima[HITSTOP_ATTACKER], pose.onHitPlayerStun);
    maxima[HITSTOP_DEFENDER] = Math.max(maxima[HITSTOP_DEFENDER], pose.onHitEnemyStun);
    maxima[BLOCKSTOP_ATTACKER] = Math.max(maxima[BLOCKSTOP_ATTACKER], pose.onBlockPlayerStun);
    maxima[BLOCKSTOP_DEFENDER] = Math.max(maxima[BLOCKSTOP_DEFENDER], pose.onBlockEnemyStun);
    if (pose.cancellable) maxima[ANY_CANCELLABLE] = 1;
    if (pose.highJumpCancellable) maxima[ANY_HIGH_JUMP_CANCELLABLE] = 1;
  }
  return { frames, timing, startup, loops: sequence.isLoop };
}

function indexMove(
  index: MoveTimingIndex,
  data: BattleData,
  characterId: number,
  actionId: number,
): IndexedMove | undefined {
  let character = index.moves.get(characterId);
  if (!character) {
    character = new Map();
    index.moves.set(characterId, character);
  } else if (character.has(actionId)) {
    return character.get(actionId);
  }
  const group = data.actionSequences(characterId, actionId);
  let move: IndexedMove | undefined;
  if (group.kind === 'ok' && group.origin === 'sourced') {
    const maxima = new Float32Array(11);
    const sequences = group.sequences.map((sequence) => compileSequence(sequence, maxima));
    if (sequences.some((sequence) => sequence !== undefined)) move = { sequences, maxima };
  }
  character.set(actionId, move);
  return move;
}

function indexedMove(
  index: MoveTimingIndex,
  data: BattleData,
  player: PlayerState,
): IndexedMove | undefined {
  return indexMove(index, data, player.characterId, (player.actionId << 16) >> 16);
}

function indexedSequence(
  move: IndexedMove | undefined,
  player: PlayerState,
): IndexedSequence | undefined {
  return move?.sequences[player.sequenceId % move.sequences.length];
}

function poseOffset(sequence: IndexedSequence, player: PlayerState): number {
  return Number.isInteger(player.poseId) &&
    player.poseId >= 0 &&
    player.poseId < sequence.frames.length
    ? player.poseId * POSE_STRIDE
    : -1;
}

/** Read the remaining animation in O(1). A caller may fall back if the pose is unavailable. */
export function getIndexedSequenceRemaining(data: BattleData, player: PlayerState): number {
  const sequence = indexedSequence(indexedMove(prepareMoveTiming(data), data, player), player);
  if (!sequence) return -1;
  const offset = poseOffset(sequence, player);
  return offset < 0
    ? -1
    : Math.max(
        0,
        sequence.timing[offset + POSE_SEQUENCE_REMAINING] - Math.max(0, player.poseFrame),
      );
}

function scale(value: number, divisor: number, min: number): number {
  return Number.isFinite(value) ? Math.max(min, Math.min(1, value / divisor)) : value;
}

/** Write the directional view of one move into caller-owned buffers. */
export function writeMoveTimingScalars(
  data: BattleData,
  attacker: PlayerState,
  defender: PlayerState,
  out: Float32Array,
  offset: number,
  scratch: MoveGeometryScratch,
): void {
  const index = prepareMoveTiming(data);
  const move = indexedMove(index, data, attacker);
  const sequence = indexedSequence(move, attacker);
  const target = indexedSequence(indexedMove(index, data, defender), defender);
  const current = sequence?.frames[attacker.framePoseId ?? attacker.poseId];
  const poseFlags = current?.frameFlags;
  const attackFlags = current?.attackFlags;
  const maxima = move?.maxima;
  let nextFrame: MoveFrame | undefined;
  let nextHit = -1;
  let active = -1;
  let remaining = -1;
  let recovery = -1;
  if (sequence) {
    const pose = poseOffset(sequence, attacker);
    if (pose >= 0) {
      const t = sequence.timing;
      const elapsed = Math.max(0, attacker.poseFrame);
      const elapsedActive = sequence.frames[attacker.poseId].attackBoxes.length ? elapsed : 0;
      nextFrame = sequence.frames[t[pose + POSE_NEXT_ACTIVE]];
      if (t[pose + POSE_NEXT_HIT] >= 0) nextHit = Math.max(0, t[pose + POSE_NEXT_HIT] - elapsed);
      active = Math.max(0, t[pose + POSE_ACTIVE_REMAINING] - elapsedActive);
      remaining = Math.max(0, t[pose + POSE_SEQUENCE_REMAINING] - elapsed);
      recovery = Math.max(0, t[pose + POSE_RECOVERY_REMAINING] - elapsed);
    }
  }
  writeMoveEdgeGap(
    attacker,
    defender,
    current,
    nextFrame,
    target?.frames[defender.framePoseId ?? defender.poseId],
    scratch,
  );

  out[offset] = logMoveTime(sequence?.startup ?? -1);
  out[offset + 1] = logMoveTime(nextHit);
  out[offset + 2] = logMoveTime(active);
  out[offset + 3] = logMoveTime(remaining);
  out[offset + 4] = logMoveTime(recovery);
  out[offset + 5] = +Boolean(sequence?.loops);
  out[offset + 6] = +Boolean(poseFlags?.guardAvailable);
  out[offset + 7] = +Boolean(poseFlags?.graze);
  out[offset + 8] = +Boolean(poseFlags?.meleeInvincible);
  out[offset + 9] = +Boolean(poseFlags?.projectileInvincible);
  out[offset + 10] = +Boolean(poseFlags?.grabInvincible);
  out[offset + 11] = +Boolean(poseFlags?.superArmor || poseFlags?.extendedArmor);
  out[offset + 12] = +Boolean(poseFlags?.guardPoint);
  out[offset + 13] = scale(maxima?.[FORWARD] ?? 0, 1280, 0);
  out[offset + 14] = scale(maxima?.[BACK] ?? 0, 1280, 0);
  out[offset + 15] = scale(maxima?.[UP] ?? 0, 600, 0);
  out[offset + 16] = scale(maxima?.[DOWN] ?? 0, 600, 0);
  out[offset + 17] = scale(maxima?.[DAMAGE] ?? 0, 10000, 0);
  out[offset + 18] = logMoveTime(maxima?.[HITSTOP_ATTACKER] ?? -1);
  out[offset + 19] = logMoveTime(maxima?.[HITSTOP_DEFENDER] ?? -1);
  out[offset + 20] = logMoveTime(maxima?.[BLOCKSTOP_ATTACKER] ?? -1);
  out[offset + 21] = logMoveTime(maxima?.[BLOCKSTOP_DEFENDER] ?? -1);
  out[offset + 22] = +Boolean(attackFlags?.midHit);
  out[offset + 23] = +Boolean(attackFlags?.lowHit);
  out[offset + 24] = +Boolean(attackFlags?.airBlockable);
  out[offset + 25] = +Boolean(attackFlags?.unblockable);
  out[offset + 26] = +Boolean(attackFlags?.grazable && !(attackFlags.value & GRAZE_DISABLED));
  out[offset + 27] = +Boolean(attackFlags?.grab);
  out[offset + 28] = scale(scratch.gapX, 1280, -1);
  out[offset + 29] = scale(scratch.gapY, 600, -1);
  out[offset + 30] = scratch.source;
  out[offset + 31] = scale(getRemainingCollisions(attacker), 20, 0);
  out[offset + 32] = +Boolean(maxima?.[ANY_CANCELLABLE] || maxima?.[ANY_HIGH_JUMP_CANCELLABLE]);
}
