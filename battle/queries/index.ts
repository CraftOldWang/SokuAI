/**
 * 【battle/ 仿真防腐层】把引擎字段和动作资源转成可直接使用的战斗判断。
 * 特征、宏规划和分析器通过这里查询状态、判定框与招式时长。
 */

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
  Side,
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
import { hasMemImage } from './combat-fields.ts';

export { fromEgoWord, toEgoWord } from './input.ts';
export { recoveryLeft } from './recovery.ts';
export * from './action-category.ts';
export * from './combat-state.ts';
export * from './hit-history.ts';
export * from './hit-and-facing.ts';
export * from './move-timing.ts';
export * from './move-geometry.ts';

type Actor = PlayerState | BattleObject;
type MemoryOwner = { readonly mem?: Uint8Array };
type QueryContext = { state: BattleState; data: BattleData };

/** 结合场地和角色状态判断着地，适用于地面高度会变化的场景。 */
export function isOnGround(context: QueryContext, player: PlayerState): boolean {
  return onGround(context, player) !== 0;
}

/** Objects are listed in engine update order. Treat returned objects as read-only. */
/** 按引擎更新顺序列出活跃物件，返回的物件须只读使用。 */
export function listActiveObjects(manager: ObjectManager): readonly Readonly<BattleObject>[] {
  return managedObjects(manager);
}

/** 旧整帧模型观察距离最近的四个物件，包含无攻击判定的特效。 */
export function getLegacyNearestObjects(state: BattleState, side: Side) {
  const manager = state.objectManagers?.[1 - side];
  const nearest: Readonly<BattleObject>[] = [];
  if (!manager) return nearest;
  const distances: number[] = [];
  const self = state.players[side];
  for (const obj of listActiveObjects(manager)) {
    const dx = obj.positionX - self.positionX;
    const dy = obj.positionY - self.positionY;
    const distance = dx * dx + dy * dy;
    let i = Math.min(nearest.length, 4);
    while (i > 0 && distance < distances[i - 1]) {
      if (i < 4) {
        distances[i] = distances[i - 1];
        nearest[i] = nearest[i - 1];
      }
      i--;
    }
    if (i < 4) {
      distances[i] = distance;
      nearest[i] = obj;
    }
  }
  return nearest;
}

/** 原七块布局按引擎顺序取仍有碰撞次数的物件，排除半灵。 */
export function collectLegacyProjectileSlots(
  manager: ObjectManager,
  capacity: number,
  out: Readonly<BattleObject>[],
) {
  out.length = 0;
  for (const obj of listActiveObjects(manager)) {
    if (out.length === capacity) break;
    if (obj.actionId === 899 || obj.collisionLimit <= 0) continue;
    out.push(obj);
  }
  return out;
}

/** 按阶段规则预览下一阶段及其计时，供调用方判断转场。 */
export function getNextMatchPhase(state: BattleState): Readonly<ReturnType<typeof nextMatchPhase>> {
  return nextMatchPhase(state);
}

/** 仅在双方实际交战阶段允许战斗策略接管。 */
export function isFighting(state: Pick<BattleState, 'matchState'>): boolean {
  return state.matchState === fightingPhase;
}

/** 按偏移读取有符号 16 位字段，缺少内存时按零处理。 */
export function readActorInt16(actor: MemoryOwner, offset: number): number {
  return hasMemImage(actor.mem) ? readI16(actor as Pick<Actor, 'mem'>, offset) : 0;
}

/** 按偏移读取有符号 32 位字段，缺少内存时按零处理。 */
export function readActorInt32(actor: MemoryOwner, offset: number): number {
  return hasMemImage(actor.mem) ? readI32(actor as Pick<Actor, 'mem'>, offset) : 0;
}

/** 读取角色或物件的时停计时，供判断动作能否继续推进。 */
export function getTimeStopFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, timeStopOffset);
}

/** 近战攻击无效的剩余帧数。 */
export function getMeleeInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, meleeInvulnerabilityOffset);
}

/** 投技无效的剩余帧数。 */
export function getGrabInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, 1310);
}

/** 射击无效的剩余帧数。 */
export function getProjectileInvulnerabilityFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, projectileInvulnerabilityOffset);
}

/** 读取擦弹有效期，供判断能否穿过射击。 */
export function getGrazeFrames(actor: MemoryOwner): number {
  return readActorInt16(actor, grazeOffset);
}

/** 读取角色实际适用的天气，缺少内存时返回 undefined。 */
export function getPlayerWeather(actor: MemoryOwner): number | undefined {
  return hasMemImage(actor.mem) ? readActorInt32(actor, playerWeatherOffset) : undefined;
}

/** 冻结策略的结界判断在训练时只读了天气低 16 位。 */
export function getLegacyWeatherWord(actor: MemoryOwner) {
  return readActorInt16(actor, playerWeatherOffset);
}

export const getSkillLevel = (player: PlayerState, index: number) =>
  player.mem?.[1700 + index] ?? 0;
export const getWakeupChoice = (player: PlayerState) => readActorInt16(player, 2000);
export const isPennyActive = (player: PlayerState) => Boolean(player.mem?.[2108]);
export const hasMyonFlag = (player: PlayerState) => Boolean(player.mem?.[2257]);
export const hasMyonTimer = (player: PlayerState) => Boolean(readActorInt16(player, 2258));
export const hasCloneFlag = (player: PlayerState) => Boolean(player.mem?.[2264]);

/** 按碰撞流程选择当前角色或物件参与判定的动画帧。 */
export function getCollisionAnimation(
  context: QueryContext,
  actor: Actor,
): Readonly<NonNullable<ReturnType<typeof objectAnimation>>> | null {
  return objectAnimation(context, actor);
}

/** 查询攻击仍可触发的碰撞次数，供筛掉已耗尽的攻击。 */
export function getRemainingCollisions(actor: Actor): number {
  return remainingCollisions(actor);
}

/** Some frames reuse their hitboxes as hurtboxes during collision. */
/** 按碰撞规则选受击框，部分帧会复用攻击框。 */
export function getCollisionHurtBoxes(frame: MoveFrame): readonly Readonly<Box>[] {
  return collisionHurtBoxes(frame);
}

function inRange(value: number, [first, last]: readonly [number, number]): boolean {
  return value >= first && value <= last;
}

/** 用 actionId 识别防御动作区间。 */
export function isGuardAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.GUARD);
}

/** 识别防御方向错误时进入的动作。 */
export function isWrongGuardAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.WRONG_GUARD);
}

/** 识别地面和空中的破防动作。 */
export function isGuardCrushAction(actionId: number): boolean {
  return actionId === ACTION_ID.GUARD_CRUSH_GROUND || actionId === ACTION_ID.GUARD_CRUSH_AIR;
}

/** 用动作编号识别受击硬直区间。 */
export function isHitstunAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.HITSTUN);
}

/** 合并判断受击和倒地阶段，供跟踪整段受击反应。 */
export function isHitOrKnockdownAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.HIT_REACTION);
}

/** 识别倒地阶段，供区分起身前后的操作窗口。 */
export function isKnockdownAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.KNOCKDOWN);
}

/** 识别起身动作，供跟踪地面恢复时机。 */
export function isWakeupAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.WAKEUP);
}

/** 识别空中受身动作，供判断追击窗口。 */
export function isAirTechAction(actionId: number): boolean {
  return inRange(actionId, ACTION_RANGE.AIR_TECH);
}

/** 将空中受身和地面起身统一视为恢复动作。 */
export function isTechAction(actionId: number): boolean {
  return isAirTechAction(actionId) || isWakeupAction(actionId);
}

/** 以角色朝向描述受身方向，原地恢复记为 neutral。 */
export type TechDirection = 'forward' | 'back' | 'neutral';

/** 把恢复动作映射到相对方向，非对应动作返回 null。 */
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

/** 识别防御中发动的结界脱离动作。 */
export function isBorderEscapeAction(actionId: number): boolean {
  return (
    actionId === ACTION_ID.BORDER_ESCAPE_DOWN ||
    (actionId >= ACTION_ID.BORDER_ESCAPE_DOWN_BACK &&
      actionId <= ACTION_ID.AIR_BORDER_ESCAPE_FORWARD)
  );
}

type MoveData = Pick<BattleData, 'actionSequences'>;
type PosePosition = Pick<
  PlayerState,
  'characterId' | 'actionId' | 'sequenceId' | 'poseId' | 'poseFrame'
>;

function moveSequence(
  data: MoveData,
  characterId: CharacterId,
  actionId: number,
  sequenceId: number,
): ActionSequence | undefined {
  const group = data.actionSequences(characterId, actionId);
  if (
    group.kind !== 'ok' ||
    group.origin !== 'sourced' ||
    !group.sequences.length ||
    !Number.isInteger(sequenceId) ||
    sequenceId < 0
  ) {
    return undefined;
  }
  const sequence = group.sequences[sequenceId % group.sequences.length];
  // 资源末尾可能补入全零的循环序列，不能把它当成真实招式。
  return sequence.frames?.length && sequence.poses.some((pose) => pose.duration > 0)
    ? sequence
    : undefined;
}

/** 单条动画序列的起手、有效、收招和总帧数，可空值表示缺少有效段。 */
export interface MoveFrameTiming {
  /** Frames before the first hitbox, or null for a sequence without hitboxes. */
  /** 首个攻击框出现前的帧数，整段无攻击框时为 null。 */
  readonly startup: number | null;
  /** Sum across all active poses, with gaps excluded. */
  /** 累加所有存在攻击框的姿势时长，跳过中间空档。 */
  readonly active: number;
  /** Frames after the last hitbox, or null for a sequence without hitboxes. */
  /** 最后一个攻击框结束后的帧数，整段无攻击框时为 null。 */
  readonly recovery: number | null;
  readonly total: number;
}

/** Static timing for one sequence. Projectile lifetime and hitstop are independent. */
/** actionId 选招式，sequenceId 选招内序列，静态帧数另计弹体寿命和命中停顿。 */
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
  return {
    startup,
    active,
    recovery: lastActiveEnd === null ? null : total - lastActiveEnd,
    total,
  };
}

/** 同一姿势的攻击框、受击框和可选身体碰撞框。 */
export interface MoveBoxes {
  readonly hitBoxes: readonly Readonly<Box>[];
  readonly hurtBoxes: readonly Readonly<Box>[];
  readonly collisionBox: Readonly<Box> | null;
}

/** Boxes are in the move asset's local coordinates. */
/** 按招式、序列和姿势定位局部坐标判定框，找不到姿势时返回 null。 */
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
/** 从当前姿势算到序列结束，包含尚未结束的攻击有效帧。 */
export function getRemainingPoseFrames(data: MoveData, player: PosePosition): number {
  const poses = moveSequence(data, player.characterId, player.actionId, player.sequenceId)?.poses;
  if (!poses?.[player.poseId]) return 0;
  let frames = -player.poseFrame;
  for (let i = player.poseId; i < poses.length; i++) frames += poses[i].duration;
  return Math.max(0, frames);
}

/** Frames remaining in the post-active tail of the current sequence. */
/** 只算攻击结束后的收招时间，released 为假时返回零。 */
export function getMoveRecoveryFrames(
  data: MoveData,
  player: PosePosition,
  released: boolean,
): number {
  const poses = moveSequence(data, player.characterId, player.actionId, player.sequenceId)?.poses;
  return recoveryLeft(poses, player.poseId, player.poseFrame, released);
}

export { kb as skillSlots } from '../core/game-rules.mjs';
/** 查出一个动作可用的全部动画序列，资源缺失时返回 undefined。 */
export function moveSequences(data: MoveData, character: CharacterId, action: number) {
  const group = data.actionSequences(character, action);
  return group.kind === 'ok' ? group.sequences : undefined;
}

export { inAirTech, isAirTechAvailable, techCandidate } from './tech.ts';
