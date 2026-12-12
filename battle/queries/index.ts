import type {
  ActionSequence,
  BattleData,
  BattleObject,
  BattleState,
  Box,
  CharacterId,
  MoveFrame,
  ObjectManager,
  PlayerState,
} from '../../types/soku.d.ts';
import {
  $ as grazeOffset,
  $Z as collisionHurtBoxes,
  Ca as onGround,
  Ha as fightingPhase,
  Ip as objectAnimation,
  W as timeStopOffset,
  Z as meleeInvulnerabilityOffset,
  _ as projectileInvulnerabilityOffset,
  _K as managedObjects,
  ba as playerWeatherOffset,
  eB as remainingCollisions,
  rK as nextMatchPhase,
  y as readI16,
  z as readI32,
} from '../core/game-rules.mjs';
import { ACTION_ID, ACTION_RANGE } from '../constants/common.ts';
import { recoveryLeft } from './recovery.ts';

export { fromEgoWord, toEgoWord } from './input.ts';
export { recoveryLeft } from './recovery.ts';

type Actor = PlayerState | BattleObject;
type MemoryOwner = { readonly mem?: Uint8Array };
type QueryContext = { state: BattleState; data: BattleData };

export function isOnGround(context: QueryContext, player: PlayerState): boolean {
  return onGround(context, player) !== 0;
}

/** Objects are listed in engine update order. Treat returned objects as read-only. */
export function listActiveObjects(manager: ObjectManager): readonly Readonly<BattleObject>[] {
  return managedObjects(manager);
}

export function getNextMatchPhase(state: BattleState): Readonly<ReturnType<typeof nextMatchPhase>> {
  return nextMatchPhase(state);
}

export function isFighting(state: Pick<BattleState, 'matchState'>): boolean {
  return state.matchState === fightingPhase;
}

export function readActorInt16(actor: MemoryOwner, offset: number): number {
  return actor.mem ? readI16(actor as Pick<Actor, 'mem'>, offset) : 0;
}

export function readActorInt32(actor: MemoryOwner, offset: number): number {
  return actor.mem ? readI32(actor as Pick<Actor, 'mem'>, offset) : 0;
}

export function getTimeStopFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, timeStopOffset);
}

export function getMeleeInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, meleeInvulnerabilityOffset);
}

export function getGrabInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, 1310);
}

export function getProjectileInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, projectileInvulnerabilityOffset);
}

export function getGrazeFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, grazeOffset);
}

export function getPlayerWeather(actor: MemoryOwner): number | undefined {
  return actor.mem ? readActorInt32(actor, playerWeatherOffset) : undefined;
}

export function getCollisionAnimation(
  context: QueryContext,
  actor: Actor,
): Readonly<NonNullable<ReturnType<typeof objectAnimation>>> | null {
  return objectAnimation(context, actor);
}

export function getRemainingCollisions(actor: Actor): number {
  return remainingCollisions(actor);
}

/** Some frames reuse their hitboxes as hurtboxes during collision. */
export function getCollisionHurtBoxes(frame: MoveFrame): readonly Readonly<Box>[] {
  return collisionHurtBoxes(frame);
}

function inRange(value: number, [first, last]: readonly [number, number]): boolean {
  return value >= first && value <= last;
}

export function isGuardAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.GUARD);
}

export function isWrongGuardAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.WRONG_GUARD);
}

export function isGuardCrushAction(actionId: number): boolean {
  return actionId === ACTION_ID.GUARD_CRUSH_GROUND || actionId === ACTION_ID.GUARD_CRUSH_AIR;
}

export function isHitstunAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.HITSTUN);
}

export function isHitOrKnockdownAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.HIT_REACTION);
}

export function isKnockdownAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.KNOCKDOWN);
}

export function isWakeupAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.WAKEUP);
}

export function isAirTechAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.AIR_TECH);
}

export function isTechAction(actionId: number): boolean {
  return isAirTechAction(actionId) || isWakeupAction(actionId);
}

export type TechDirection = 'forward' | 'back' | 'neutral';

export function getTechDirection(actionId: number): TechDirection | null {
  switch (actionId) {
    case ACTION_ID.AIR_TECH_FORWARD:
    case ACTION_ID.WAKEUP_FORWARD:
      return 'forward';
    case ACTION_ID.AIR_TECH_BACKWARD:
    case ACTION_ID.WAKEUP_BACKWARD:
      return 'back';
    case ACTION_ID.WAKEUP_NEUTRAL:
      return 'neutral';
    default:
      return null;
  }
}

export function isBorderEscapeAction(actionId: number): boolean {
  return (
    actionId === ACTION_ID.BORDER_ESCAPE_DOWN ||
    (actionId >= ACTION_ID.BORDER_ESCAPE_DOWN_BACK && actionId <= ACTION_ID.AIR_BORDER_ESCAPE_FORWARD)
  );
}

type MoveData = Pick<BattleData, 'actionSequences'>;
type PosePosition = Pick<PlayerState, 'characterId' | 'actionId' | 'sequenceId' | 'poseId' | 'poseFrame'>;

function moveSequence(
  data: MoveData,
  characterId: CharacterId,
  actionId: number,
  sequenceId: number,
): ActionSequence | undefined {
  const group = data.actionSequences(characterId, actionId);
  if (group.kind !== 'ok' || !group.sequences.length || !Number.isInteger(sequenceId) || sequenceId < 0) {
    return undefined;
  }
  return group.sequences[sequenceId % group.sequences.length];
}

export interface MoveFrameTiming {
  /** Frames before the first hitbox, or null for a sequence without hitboxes. */
  readonly startup: number | null;
  /** Sum across all active poses, with gaps excluded. */
  readonly active: number;
  /** Frames after the last hitbox, or null for a sequence without hitboxes. */
  readonly recovery: number | null;
  readonly total: number;
}

/** Static timing for one sequence. Projectile lifetime and hitstop are independent. */
export function getMoveFrameTiming(
  data: MoveData,
  characterId: CharacterId,
  actionId: number,
  sequenceId = 0,
): MoveFrameTiming | null {
  const sequence = moveSequence(data, characterId, actionId, sequenceId);
  if (!sequence) return null;
  let total = 0;
  let active = 0;
  let startup: number | null = null;
  let lastActiveEnd: number | null = null;
  for (const pose of sequence.poses) {
    if (pose.hitBoxes.length) {
      startup ??= total;
      active += pose.duration;
      lastActiveEnd = total + pose.duration;
    }
    total += pose.duration;
  }
  return { startup, active, recovery: lastActiveEnd === null ? null : total - lastActiveEnd, total };
}

export interface MoveBoxes {
  readonly hitBoxes: readonly Readonly<Box>[];
  readonly hurtBoxes: readonly Readonly<Box>[];
  readonly collisionBox: Readonly<Box> | null;
}

/** Boxes are in the move asset's local coordinates. */
export function getMoveHitboxes(
  data: MoveData,
  characterId: CharacterId,
  actionId: number,
  sequenceId = 0,
  poseId = 0,
): MoveBoxes | null {
  const pose = moveSequence(data, characterId, actionId, sequenceId)?.poses[poseId];
  if (!pose) return null;
  return { hitBoxes: pose.hitBoxes, hurtBoxes: pose.hurtBoxes, collisionBox: pose.collisionBox };
}

/** Frames remaining in this sequence, including any active poses. */
export function getRemainingPoseFrames(data: MoveData, player: PosePosition): number {
  const poses = moveSequence(data, player.characterId, player.actionId, player.sequenceId)?.poses;
  if (!poses?.[player.poseId]) return 0;
  let frames = -player.poseFrame;
  for (let i = player.poseId; i < poses.length; i++) frames += poses[i].duration;
  return Math.max(0, frames);
}

/** Frames remaining in the post-active tail of the current sequence. */
export function getMoveRecoveryFrames(data: MoveData, player: PosePosition, released: boolean): number {
  const poses = moveSequence(data, player.characterId, player.actionId, player.sequenceId)?.poses;
  return recoveryLeft(poses, player.poseId, player.poseFrame, released);
}

export { kb as skillSlots } from '../core/game-rules.mjs';
export function moveSequences(data: MoveData, character: CharacterId, action: number) {
  const group = data.actionSequences(character, action);
  return group.kind === 'ok' ? group.sequences : undefined;
}

export {inAirTech,techCandidate} from './tech.ts';
