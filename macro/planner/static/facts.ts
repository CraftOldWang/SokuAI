import type { BattleData, BattleState, Side, PlayerState } from '../../../battle/types.ts';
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
import { myonFacts, persistentMyon, type MyonFacts } from '../../mechanics/myon.ts';
import { chargeButton, meaningfulCharge } from '../../mechanics/youmu.ts';
import { charge } from '../../mechanics/generic.ts';

interface Rect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}
interface Projectile {
  attackFlags: number;
  attackLevel: number;
  onBlockEnemyStun: number;
  spiritDamage: number;
  hitstop: number;
  cadence?: number;
  rearm?: number;
  remaining?: number;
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
  const actor = state.players[side];
  const guarding = actor.characterId === 5 && actor.actionId >= 150 && actor.actionId <= 166;
  const owner = state.players[1 - side].characterId;
  for (let i = 0; i < Math.min(manager.order.length, 64) && out.length < 8; i++) {
    const obj = manager.slots[manager.order[i] & 65535];
    if (!obj || obj.ally === side || getRemainingCollisions(obj) <= 0) continue;
    // qR0 and zYn can rearm an already blocked projectile. Only expose
    // these to the guard clock, never to ordinary incoming-contact checks.
    let cadence = 0;
    if (guarding) {
      if (owner === 0 && obj.actionId === 801 && obj.sequenceId === 1) cadence = 6;

      if (owner === 17 && obj.actionId === 806 && obj.sequenceId === 0) cadence = 4;
      if (owner === 14 && obj.actionId === 800 && obj.sequenceId === 5) cadence = 6;
      if (owner === 6 && obj.actionId === 854 && obj.sequenceId === 2) cadence = 1;
      if (owner === 14 && obj.actionId === 800 && obj.sequenceId === 4) cadence = 6;
      if (owner === 5 && obj.actionId === 820 && obj.sequenceId <= 1) cadence = 4;
      if (owner === 18 && obj.actionId === 861 && obj.sequenceId === 1) cadence = 10;
    }
    if (obj.collisionType && (!cadence || obj.collisionType !== 2)) continue;
    // AV0 relaunches the hanging knives toward the defender after
    // customData[3] ticks. The visible sequence has no active hitbox yet.
    if (guarding && owner === 2 && obj.actionId === 850 && obj.sequenceId === 1) {
      const ticks = Math.max(0, (obj.customData?.[3] ?? 0) - obj.currentFrame) + 1;
      const x = obj.positionX + ticks * obj.speedX * obj.direction;
      const y = obj.positionY + ticks * obj.speedY;
      const angle = Math.atan2(actor.positionY + 100 - y, actor.positionX - x);
      const hit = moveSequences(data, owner, 850)?.[2]?.poses[0];
      if (hit)
        out.push({
          x,
          y,
          vx: 35 * Math.cos(angle),
          vy: 35 * Math.sin(angle),
          face: obj.direction,
          boxes: bounds(hit.hitBoxes),
          attackFlags: hit.attackFlags.value,
          attackLevel: hit.attackLevel,
          spiritDamage: hit.spiritDamage,
          onBlockEnemyStun: hit.onBlockEnemyStun,
          hitstop: ticks,
        });
      continue;
    }
    const frame = getCollisionAnimation({ state, data }, obj)?.frame;
    if (!frame?.attackBoxes.length) continue;
    out.push({
      attackFlags: frame.attackFlags.value,
      attackLevel: frame.traits.attackLevel,
      onBlockEnemyStun: frame.traits.onBlockEnemyStun,
      spiritDamage: frame.traits.spiritDamage,
      hitstop: obj.hitstop,
      ...(cadence
        ? {
            cadence,
            remaining: getRemainingCollisions(obj),
            rearm: obj.collisionType
              ? Math.max(
                  0,
                  cadence -
                    1 -
                    actor.currentFrame -
                    Math.max(0, frame.traits.onBlockEnemyStun - 1 - actor.hitstop - obj.hitstop),
                )
              : 0,
          }
        : {}),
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
  youmu?: {
    myon: MyonFacts | null;
    held: number;
    fresh: number;
    spellcard: number;
    vaporShuffled: boolean;
    chordsDisabled: boolean;
    charge: number;
    meaningfulCharge: number;
    sequenceLength: number;
  };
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
  opponentCurrentFrame: number;
  opponentCollision: number;
  opponentHitstop: number;
  opponentBufferedDown: boolean;
  opponentBufferedA: boolean;
  opponentBufferTimer: number;
  opponentAttackLock: number;
  sakuyaSlow: number;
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
  ayaFollowupLevel: number;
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
    youmu:
      p.characterId === 5
        ? {
            myon: myonFacts(p, persistentMyon(state, side)),
            ...buttonFacts(p.inputManager),
            spellcard: input.keyInput.spellcard,
            vaporShuffled: !!p.mem[1228],
            chordsDisabled: !!p.simultaneousButtonsOff,
            charge: chargeButton(p),
            meaningfulCharge: meaningfulCharge(p),
            sequenceLength: p.sequenceLength,
          }
        : undefined,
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
    opponentCurrentFrame: q.currentFrame,
    opponentCollision: q.collisionType,
    opponentHitstop: q.hitstop,
    opponentBufferedDown: q.inputData.bufferedKeyInput.verticalAxis > 0,
    opponentBufferedA: !!q.inputData.bufferedKeyInput.a,
    opponentBufferTimer: q.inputData.bufferTimer,
    opponentAttackLock: readActorInt16(q, 2124),
    sakuyaSlow: q.characterId === 2 ? readActorInt16(q, 2194) : 0,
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
    // +0x7D2 is shared with flight. Only knockdown latches an impact velocity.
    bounceVelocity: p.actionId === 97 ? -readActorInt16(p, 2002) / 200 : 0,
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
    ayaFollowupLevel: p.mem[1742],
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

function buttonFacts(
  k: Pick<PlayerState['inputManager'], 'a' | 'b' | 'c' | 'd' | 'changeCard' | 'spellcard'>,
) {
  return {
    held:
      (k.a ? 16 : 0) |
      (k.b ? 32 : 0) |
      (k.c ? 64 : 0) |
      (k.d ? 128 : 0) |
      (k.changeCard ? 256 : 0) |
      (k.spellcard ? 512 : 0),
    fresh: (k.a === 1 ? 16 : 0) | (k.b === 1 ? 32 : 0) | (k.c === 1 ? 64 : 0),
  };
}
