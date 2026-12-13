import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
import {
  getCollisionAnimation,
  getRemainingCollisions,
  getLegacyWeatherWord,
  getTimeStopFrames,
  getWakeupChoice,
  isBorderEscapeLocked,
  isFighting,
  isOnGround,
  isPennyActive,
  moveSequences,
  readActorInt16,
} from '../../../battle/queries/index.ts';
import { charge } from '../../mechanics/generic.ts';

interface Rect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}
interface Projectile {
  x: number;
  y: number;
  vx: number;
  vy: number;
  face: number;
  boxes: readonly Rect[];
}
function bounds(boxes: readonly Rect[]) {
  return boxes.slice(0, 5).map(({ left, right, top, bottom }) => ({ left, right, top, bottom }));
}
/** Snapshot threatening objects once per frame, independently of macro count. */
function projectiles(state: BattleState, data: BattleData, side: Side) {
  const manager = state.objectManagers[1 - side];
  const out: Projectile[] = [];
  for (let i = 0; i < Math.min(manager.order.length, 64) && out.length < 8; i++) {
    const obj = manager.slots[manager.order[i] & 65535];
    if (!obj || obj.ally === side || obj.collisionType || getRemainingCollisions(obj) <= 0)
      continue;
    const frame = getCollisionAnimation({ state, data }, obj)?.frame;
    if (!frame?.attackBoxes.length) continue;
    out.push({
      x: obj.positionX,
      y: obj.positionY,
      vx: obj.speedX * obj.direction,
      vy: obj.speedY,
      face: obj.direction,
      boxes: bounds(frame.attackBoxes),
    });
  }
  return out;
}

/** Value snapshot. A live adapter needs neither a simulator nor references to player memory. */
export interface PlannerFacts {
  characterId: number;
  fighting: boolean;
  actionId: number;
  sequenceId: number;
  poseId: number;
  framePoseId: number | null;
  poseFrame: number;
  poseDuration: number;
  currentFrame: number;
  poseCancellable: boolean;
  highJumpCancellable: boolean;
  moveLock: number;
  grounded: boolean;
  facing: 1 | -1;
  positionX: number;
  speedX: number;
  opponentY: number;
  opponentSpeedY: number;
  opponentGravity: number;
  opponentFacing: number;
  hurt: readonly Rect[];
  projectiles: readonly Projectile[];
  opponentCharacter: number;
  opponentSequence: number;
  opponentPose: number;
  opponentFrame: number;
  opponentCollision: number;
  regenDelay: number;
  relativeX: number;
  relativeSpeedX: number;
  positionY: number;
  speedY: number;
  gravityY: number;
  spirit: number;
  maxSpirit: number;
  airDashCount: number;
  collisionType: number;
  hitstop: number;
  timeStop: number;
  opponentAction: number;
  untech: number;
  realLimit: number;
  techChoice: number;
  bounceVelocity: number;
  weather: number;
  borderLocked: boolean;
  cardLocked: boolean;
  pennyActive: boolean;
  handSize: number;
  card: number;
  cost: number;
  attackLock: number;
  skillLock: number;
  skills: readonly number[];
  usedSkills: readonly number[];
  flightTimer: number;
  charge: number;
  prevWord: number;
  history: readonly number[];
  movement: number;
  command: number;
  bufferTimer: number;
  buffered: number;
  changeCard: number;
}

export function extractBattleFacts(state: BattleState, side: Side, data: BattleData): PlannerFacts {
  const p = state.players[side],
    q = state.players[1 - side];
  const top = p.hand.cards[0],
    input = p.inputData,
    keys = input.bufferedKeyInput;
  const opponent = moveSequences(data, q.characterId, q.actionId);
  const hurt =
    opponent?.[q.sequenceId % opponent.length]?.poses[q.framePoseId ?? q.poseId]?.hurtBoxes ?? [];
  const seq = moveSequences(data, p.characterId, p.actionId);
  return {
    characterId: p.characterId,
    fighting: isFighting(state) && p.hp > 0,
    actionId: p.actionId,
    sequenceId: p.sequenceId,
    poseId: p.poseId,
    framePoseId: p.framePoseId,
    poseFrame: p.poseFrame,
    poseDuration: p.poseDuration,
    currentFrame: p.currentFrame,
    poseCancellable: p.poseCancellable,
    highJumpCancellable: p.poseHighJumpCancellable,
    moveLock: seq?.[p.sequenceId % seq.length]?.actionLock ?? 0,
    grounded: isOnGround({ state, data }, p),
    facing: p.direction,
    positionX: p.positionX,
    speedX: p.speedX * p.direction,
    opponentY: q.positionY,
    opponentSpeedY: q.speedY,
    opponentGravity: q.gravityY,
    opponentFacing: q.direction,
    hurt: bounds(hurt),
    projectiles: projectiles(state, data, side),
    opponentCharacter: q.characterId,
    opponentSequence: q.sequenceId,
    opponentPose: q.poseId,
    opponentFrame: q.poseFrame,
    opponentCollision: q.collisionType,
    regenDelay: readActorInt16(p, 1186),
    relativeX: q.positionX - p.positionX,
    relativeSpeedX: q.speedX * q.direction - p.speedX * p.direction,
    positionY: p.positionY,
    speedY: p.speedY,
    gravityY: p.gravityY,
    spirit: p.spirit,
    maxSpirit: p.maxSpirit,
    airDashCount: p.airDashCount,
    collisionType: p.collisionType,
    hitstop: p.hitstop,
    timeStop: getTimeStopFrames(q),
    opponentAction: q.actionId,
    untech: p.untech,
    realLimit: p.realLimit,
    techChoice: getWakeupChoice(p),
    bounceVelocity: -readActorInt16(p, 2002) / 200,
    weather: getLegacyWeatherWord(p),
    borderLocked: isBorderEscapeLocked(p),
    cardLocked: !!p.mem[2102],
    pennyActive: isPennyActive(p),
    handSize: p.hand.cards.length,
    card: top?.id ?? -1,
    cost: top?.cost ?? 0,
    attackLock: readActorInt16(p, 2124),
    skillLock: readActorInt16(p, 1316),
    skills: Array.from(p.mem.subarray(1700, 1716)),
    usedSkills: Array.from(p.mem.subarray(2048, 2053)),
    flightTimer: readActorInt16(p, 2006),
    charge: charge(p),
    prevWord: p.prevWord,
    history: input.commandInputBuffer.slice(-20),
    movement: input.movementCombination,
    command: input.commandCombination,
    bufferTimer: input.bufferTimer,
    buffered:
      (keys.a ? 16 : 0) |
      (keys.b ? 32 : 0) |
      (keys.c ? 64 : 0) |
      (keys.d ? 128 : 0) |
      (keys.spellcard ? 512 : 0),
    changeCard: input.keyInput.changeCard,
  };
}
