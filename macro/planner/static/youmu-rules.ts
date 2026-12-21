/** Shared PAT and command matcher. All inputs are values or read-only PAT data. */
import type { BattleData } from '../../../battle/types.ts';
import { sequenceRing } from '../../mechanics/youmu.ts';
import { DELAY_BUCKETS, DELAY_COUNT } from '../../vocabulary.ts';
import type { PlannerFacts } from './facts.ts';
import { HORIZON as TIMELINE } from './timeline.ts';

type Pose = Pick<
  PlannerFacts,
  | 'actionId'
  | 'sequenceId'
  | 'poseId'
  | 'poseFrame'
  | 'poseDuration'
  | 'framePoseId'
  | 'currentFrame'
  | 'poseCancellable'
  | 'positionY'
  | 'speedY'
  | 'gravityY'
  | 'airDashCount'
  | 'spirit'
  | 'maxSpirit'
  | 'untech'
  | 'realLimit'
  | 'prevWord'
  | 'collisionType'
>;

export type Rules = ReturnType<typeof ruleScratch> & {
  p: Pose;
  data: BattleData;
  history: readonly number[];
  movement: number;
  command: number;
  bufferTimer: number;
  borderLocked: boolean;
  opponentAction: number;
  pennyActive: boolean;
  cardLocked: boolean;
  attackLock: number;
  skillLock: number;
  usedSkills: ArrayLike<number>;
  techChoice: number;
  checkRecovery: boolean;
  attackDispatch?: Rules;
  rekkaLevel: number;
  dashGuard: boolean;
  id: number;
  ground: boolean;
  contact: boolean;
  freeze: number;
  weather: number;
  facing: number;
  range: number;
  front: number;
  guard: boolean;
  free: boolean;
  cancel: boolean;
  fighting: boolean;
  charge: number;
  actionable: boolean;
  v4: boolean;
  defensePlanVersion: number;
  timeline: number;
  airMoves: boolean;
  handSize: number;
  card: number;
  affordable: boolean;
  handStable: boolean;
  skillCard: boolean;
  heldButtons: number;
  freshButtons: number;
  bufferedButtons: number;
};

const DOWN = 2,
  BACK = 4,
  FORWARD = 8,
  A = 16,
  B = 32,
  C = 64,
  D = 128,
  AB = 256,
  BC = 512;
const BASIC_HOLD = [0, FORWARD, BACK, DOWN, DOWN | BACK];
const PAD = [0, 6, 2, 10, 4, 0, 8, 5, 1, 9];
const FLY = [6, 2, 10, 4, 8, 5, 1, 9];
const JUMP = [1, 9, 5];
const BE_WORD = [DOWN, DOWN | BACK, FORWARD, BACK];
// 表项是引擎 actionId。例如宏 A（28）在地面对应 300、空中对应 306；A 连段还要查 CHAIN。
const BE_GROUND = [220, 222, 223, 224];
const GROUND_NORMAL = [300, 330, 303, 304, 302, 0, 400, 402, 401, 410, 412, 411];
const AIR_NORMAL = [306, 0, 308, 0, 307, 309, 404, 406, 0, 414, 416, 415];
const AIR_ATTACK_PROBES = [32, 28, 30, 33, 34, 35, 37, 38, 39];
const NORMAL_WORD = [
  A,
  BACK | A,
  DOWN | A,
  DOWN | FORWARD | A,
  FORWARD | A,
  1 | A,
  B,
  DOWN | B,
  FORWARD | B,
  C,
  DOWN | C,
  FORWARD | C,
];
const CHAIN: Record<number, number> = { 300: 320, 320: 321, 321: 322, 322: 323 };
const DASH_ATTACK = [305, 408, 418];
const SKILL_BASE = [500, 520, 540, 560];
const MOTION = [
  [2, 3, 6],
  [6, 2, 3],
  [2, 1, 4],
  [2, 5, 2],
];
const SPECIAL_PRIORITY = [1, 2, 0, 3];
const SPELL: Record<number, number> = {
  200: 600,
  201: 601,
  202: 602,
  203: 603,
  204: 604,
  205: 605,
  206: 606,
  207: 607,
  208: 608,
  212: 612,
};
const SYSTEM: Record<number, number> = {
  0: 695,
  1: 694,
  2: 691,
  3: 200,
  4: 691,
  5: 691,
  6: 691,
  7: 691,
  8: 697,
  9: 692,
  10: 691,
  11: 698,
  13: 696,
  14: 691,
  15: 693,
  16: 691,
  17: 691,
  18: 691,
  19: 691,
  20: 691,
};
const RELEASE_POSE: Record<number, number> = {
  400: 3,
  401: 4,
  402: 4,
  404: 4,
  406: 4,
  411: 5,
  412: 5,
  415: 4,
  500: 3,
  505: 6,
  506: 6,
  540: 4,
  541: 4,
  560: 5,
  561: 5,
};
const RELEASE_SEQUENCE = new Set([410, 414, 416, 565, 566, 570, 571, 572, 573]);
/** 按引擎动作编号识别防御姿势。 */
const GUARD = (id: number) => id >= 150 && id <= 166;
/** 按引擎动作编号识别受击和倒地反应。 */
const HIT = (id: number) => id >= 50 && id < 150;
/** 识别可提前写入地面受身方向的倒地动作。 */
const GROUND_TECH = (id: number) => id === 97 || id === 98;
const SKILL = (id: number) => id >= 500 && id < 600;
/** 用引擎动作编号识别跳跃、大跳等离地起手阶段。 */
const isJumpStartup = (id: number) =>
  (id >= 6 && id <= 8) || (id >= 208 && id <= 212) || id === 220 || id === 222;
/** 按宏编号识别等待、持续移动和维持蓄力。 */
const isHold = (id: number) => id <= 4 || id === 53;
/** 按宏编号识别八个方向的飞行选择。 */
const isFlight = (id: number) => id >= 13 && id <= 20;
const isSpecial = (id: number) => id >= 43 && id <= 50;
/** 按宏编号识别需要冲刺前缀的攻击。 */
const isDashAttack = (id: number) => id >= 40 && id <= 42;
/** 按当前朝向将相对前后转成屏幕左右，其他按键位保持原值。 */
export function world(word: number, facing: number) {
  return facing < 0 ? (word & ~12) | ((word & BACK) << 1) | ((word & FORWARD) >> 1) : word;
}

const moveLocks = new WeakMap<BattleData, Map<number, number>>();
function moveLock(data: BattleData, action: number) {
  let locks = moveLocks.get(data);
  if (!locks) moveLocks.set(data, (locks = new Map()));
  let lock = locks.get(action);
  if (lock === undefined) {
    lock = sequenceRing(data, action)?.[0]?.moveLock ?? -1;
    locks.set(action, lock);
  }
  return lock;
}

export function ruleScratch() {
  return {
    flags: new Uint8Array(TIMELINE),
    locks: new Int16Array(TIMELINE),
    poses: new Uint8Array(TIMELINE),
    sequences: new Uint16Array(TIMELINE),
    spirit: new Int16Array(TIMELINE),
    variants: new Uint8Array(4),
    // A guard-held forecast can wait 180 wall frames during spell stop.
    words: new Uint16Array(5),
    accepted: new Int16Array(DELAY_COUNT),
    planWords: new Uint16Array(DELAY_COUNT * 5),
    lengths: new Uint8Array(DELAY_COUNT),
    expected: new Int16Array(DELAY_COUNT),
  };
}

export function basicHoldWord(macro: number, front: number) {
  return world(BASIC_HOLD[macro], front);
}

function isRekka(id: number) {
  return id === 540 || id === 541;
}

export function rekkaInput(id: number, macro: number) {
  return isRekka(id) && (macro === 47 || macro === 48);
}

// Predict the poses seen by input dispatch, which runs after animation update.
// Stop at an action ring exit. Live execution revalidates branch/landing changes.
// 最多前瞻 24 个动画更新，按输入判定时能见到的姿势记录取消标志、动作锁与剩余灵力。
function fillTimeline(ctx: Rules) {
  const { p, data, flags, locks, poses, sequences, spirit } = ctx;
  const ring = sequenceRing(data, p.actionId);
  flags.fill(0);
  ctx.dashGuard = false;
  if (!ring?.length) return 0;
  let sequence = p.sequenceId % ring.length;
  let pose = p.poseId;
  let frame = p.poseFrame;
  let availableSpirit = p.spirit;
  const releasePose = RELEASE_POSE[p.actionId];
  const releaseSequence = RELEASE_SEQUENCE.has(p.actionId);
  // 非取消动作只查询前五帧，取消动作保留完整延迟窗口。
  const horizon = ctx.cancel ? TIMELINE : 5;
  for (let index = 0; index < horizon; index++) {
    const oldPose = ring[sequence].poses[pose];
    if (!oldPose) return index;
    // Phosphoric Slash charges at the start of the update, before X advances.
    if ((p.actionId === 510 || p.actionId === 511) && sequence === 0 && pose === 6 && frame === 0) {
      availableSpirit -= 200;
    }
    if (++frame >= oldPose.duration) {
      frame = 0;
      if (++pose === ring[sequence].poses.length) {
        pose = 0;
        if (!ring[sequence].isLoop && ++sequence === ring.length) return index;
        // Charged shots and several air normals change sequence on release or landing.
        // A delay offer never relies on a speculative later sequence for these moves.
        if (
          !ring[sequence].isLoop &&
          sequence !== p.sequenceId % ring.length &&
          (p.actionId === 302 ||
            p.actionId === 304 ||
            p.actionId === 305 ||
            p.actionId === 307 ||
            p.actionId === 308 ||
            p.actionId === 411 ||
            isRekka(p.actionId))
        )
          return index;
      }
      // Higher skill levels skip recovery poses before input dispatch.
      if (isRekka(p.actionId) && sequence < 2) {
        const skip = 9 - sequence;
        if (pose === skip - 1 && ctx.rekkaLevel >= 3) pose += 2;
        else if (pose === skip && ctx.rekkaLevel >= 1) pose++;
      }
      if (
        (sequence === 0 && pose === releasePose) ||
        (releaseSequence && sequence === 1 && pose === 0)
      ) {
        availableSpirit -= 200;
      }
    }
    const current = ring[sequence].poses[pose];
    const engineFlags =
      index === 0 && p.framePoseId != null && frame !== 0
        ? (ring[sequence].poses[p.framePoseId] ?? current)
        : current;
    if (index === 0 && (p.actionId === 202 || p.actionId === 203))
      ctx.dashGuard = (ctx.freeze ? oldPose : engineFlags).flags.guardAvailable;
    flags[index] =
      Number(engineFlags.cancellable) |
      (Number(engineFlags.highJumpCancellable) << 1) |
      (engineFlags.flags.flipVelocity ? 4 : 0);
    locks[index] = ring[sequence].actionLock;
    poses[index] = pose;
    sequences[index] = sequence;
    spirit[index] = Math.max(0, availableSpirit);
  }
  return horizon;
}

/** 识别动画结束、飞行释放或即将落地等边界，供即时输入判断使用。 */
export function atRecovery(p: Pose, ground: boolean, length: number, flightTimer: number) {
  const id = p.actionId;
  return (
    (p.poseId + 1 >= length && p.poseFrame + 1 >= p.poseDuration && id > 3) ||
    (id === 214 && p.sequenceId > 0 && p.sequenceId < 5 && flightTimer >= 10) ||
    (ground && id >= 300 && AIR_NORMAL.includes(id)) ||
    (!ground && canLandWithin(p, 1) && p.speedY < 0)
  );
}

// Attacks that return to idle/fall before this tick's input is polled.
function attackExit(ctx: Rules, length: number) {
  const { id, ground, p } = ctx;
  const seq = p.sequenceId;
  if (ground && p.speedY < 0) {
    if (id === 306 || id === 309 || (id === 308 && seq === 0)) return true;
    if ((id === 307 && seq === 0) || (id === 308 && seq === 1)) return false;
  }
  if (p.poseId + 1 < length || p.poseFrame + 1 < p.poseDuration) return false;
  if (id === 520) return seq === 3;
  if (isRekka(id)) return seq === 0 || seq === 1 || seq === 4 || seq >= 8;
  if ((id === 530 || id === 531) && !seq && p.collisionType === 3) return false;
  if (
    !ground &&
    (([404, 406, 507, 508].includes(id) && seq === 0) ||
      ([414, 416, 572, 573].includes(id) && seq === 3) ||
      (id === 415 && seq === 2))
  )
    return true;
  const ring = sequenceRing(ctx.data, id);
  return (
    !ring?.[seq]?.isLoop &&
    (seq + 1 === ring?.length ||
      (id === 603 && seq === 0) ||
      ((id === 550 || id === 551) && seq === 6) ||
      ((id === 552 || id === 553) && seq === 5) ||
      [302, 304, 305, 307, 525, 526, 530, 531, 545, 546].includes(id))
  );
}

export function freeDispatch(ctx: Rules, flight = false): Rules {
  const { p, ground } = ctx;
  const next = {
    ...ctx,
    ...ruleScratch(),
    variants: ctx.variants,
    id: ground ? 0 : 9,
    guard: false,
    free: true,
    contact: false,
    facing: ground || flight ? ctx.front : ctx.facing,
  };
  if (!ground && p.speedY < 0) next.p = { ...p, speedY: 0, gravityY: 0 };
  next.flags[0] = 1;
  next.spirit[0] = flight ? Math.max(0, p.spirit - (ctx.weather === 0 ? 6 : 12)) : p.spirit;
  return next;
}

export function prepareRules(
  ctx: Rules,
  relativeX: number,
  cost: number,
  sequenceLength: number,
  flightTimer: number,
) {
  const { p } = ctx;
  ctx.id = p.actionId;
  ctx.contact = p.collisionType !== 0 && p.collisionType !== 3;
  ctx.range = Math.abs(relativeX);
  ctx.front = Math.sign(relativeX) || ctx.facing;
  ctx.guard = GUARD(ctx.id);
  ctx.free = ctx.id <= 5 || (ctx.id === 9 && !ctx.ground);
  ctx.cancel = ctx.id >= 300 && ctx.id < 600;
  ctx.timeline = ctx.fighting ? fillTimeline(ctx) : 0;
  ctx.airMoves =
    p.airDashCount < (ctx.weather === 10 ? 3 : 2) && !(p.speedY > 0 && p.positionY <= 100);
  ctx.affordable =
    ctx.card >= 0 &&
    (ctx.weather === 11 || ctx.handSize >= Math.max(1, cost - (ctx.weather === 2 ? 1 : 0)));
  ctx.skillCard = ctx.card >= 100 && ctx.card <= 111;
  ctx.checkRecovery =
    ctx.actionable &&
    ctx.fighting &&
    !ctx.freeze &&
    atRecovery(p, ctx.ground, sequenceLength, flightTimer);
  ctx.attackDispatch = undefined;
  if (ctx.checkRecovery && ctx.id >= 300 && attackExit(ctx, sequenceLength))
    ctx.attackDispatch = freeDispatch(ctx);
}

function canLandWithin(p: Pose, ticks: number) {
  return (
    ticks > 0 &&
    p.speedY <= 0 &&
    p.positionY + p.speedY * ticks - (Math.max(0, p.gravityY) * ticks * (ticks + 1)) / 2 <= 0
  );
}

function normalTarget(ctx: Rules, macro: number, lock: number, tick: number) {
  const { id, ground, data, p } = ctx;
  const i = macro - 28;
  let target = (ground ? GROUND_NORMAL : AIR_NORMAL)[i];
  if (!target || (!ground && canLandWithin(p, tick + 1))) return 0;
  if (i >= 6 && ctx.spirit[tick] < 200) return 0;
  if (id >= 300 && !ctx.contact) return 0;
  if (ground && macro === 28 && CHAIN[id] && ctx.contact) return CHAIN[id];
  if (ground && (macro === 28 || macro === 30) && ctx.range > (macro === 28 ? 90 : 80)) {
    const far = macro === 28 ? 301 : 311;
    if (lock <= moveLock(data, far) && (id < 300 || ctx.contact)) target = far;
  }
  if ((target === 303 && id === 303) || (target === 330 && id === 330)) return target;
  return lock <= moveLock(data, target) ? target : 0;
}

function specialTarget(ctx: Rules, macro: number, tick: number) {
  const { id, ground, data } = ctx;
  const lock = ctx.locks[tick];
  const slot = (macro - 43) >> 1;
  const c = (macro - 43) & 1;
  const variant = ctx.variants[slot];
  // BZn consumes either 214 command before the normal skill checks.
  if (ground && variant === 0 && rekkaInput(id, macro)) {
    const seq = ctx.sequences[tick];
    // At level 2+ C branches to sequence 6, still under action 540.
    return seq < 2 && ctx.poses[tick] >= 7 - seq ? 540 : 0;
  }
  if (ctx.spirit[tick] < 200 || (id >= 300 && !ctx.contact)) return 0;
  if (!ground && (slot !== 3 || variant !== 2)) return 0;
  if (slot === 0 && c && variant === 0) return 0;
  const base = SKILL_BASE[slot] + 5 * variant + (!ground ? 2 : 0);
  const target = base + c;
  const limit = moveLock(data, target === 551 ? 550 : target);
  return lock <= limit || (SKILL(id) && ctx.usedSkills[slot] === 0) ? target : 0;
}

function cardTarget(ctx: Rules, macro: number, lock: number) {
  const { card, id, data, ground } = ctx;
  if (!ctx.handStable || !ctx.affordable || ctx.cardLocked || (id >= 300 && !ctx.contact)) return 0;
  if (macro === 54) return ground && ctx.skillCard && lock <= moveLock(data, 690) ? 690 : 0;
  if (card === 12) return id >= 150 && id <= 158 && !ctx.pennyActive && ground ? -12 : 0;
  if (ctx.skillCard && lock <= 50) {
    const slot = (card - 100) % 4;
    return ground ? SKILL_BASE[slot] + 5 * Math.floor((card - 100) / 4) : card === 111 ? 572 : 0;
  }
  if (!ground) return 0;
  if (SPELL[card]) return lock <= 100 ? SPELL[card] : 0;
  if (card === 13) return id >= 150 && id <= 157 && lock <= moveLock(data, 696) ? 696 : 0;
  if (card === 0) return lock <= moveLock(data, 695) ? 695 : 0;
  if ([2, 4, 5, 6, 10, 14, 18, 19].includes(card)) return lock <= 0 ? SYSTEM[card] : 0;
  return lock <= 50 ? (SYSTEM[card] ?? 0) : 0;
}

/** 在第 tick 个有效帧判断目标动作，零表示不可用，换牌用特殊值 -52。 */
export function targetAt(ctx: Rules, macro: number, tick: number) {
  const { id, ground, p, flags, locks, data } = ctx;
  const flag = flags[tick],
    lock = locks[tick];
  if (macro === 52) return ctx.handStable && id <= 599 && ctx.handSize > 1 ? -52 : 0;
  if (macro >= 21 && macro <= 24) {
    if (
      !(flag & 3) ||
      ctx.borderLocked ||
      (ctx.opponentAction >= 600 && ctx.opponentAction <= 689) ||
      (p.maxSpirit < 200 && ctx.weather !== 0)
    )
      return 0;
    if (!ground) return id === 158 && macro >= 23 ? (macro === 23 ? 226 : 225) : 0;
    return id >= 150 && id <= 157 ? BE_GROUND[macro - 21] : 0;
  }
  if (macro >= 25 && macro <= 27) {
    if (GROUND_TECH(id) && ground) {
      if (macro === 27 && ctx.techChoice) return 0;
      if (ctx.weather === 15 && macro !== 27) return 0;
      return 197 + macro - 25;
    }
    return macro < 27 &&
      HIT(id) &&
      !ground &&
      p.untech === 0 &&
      p.realLimit < 100 &&
      !(flag & 4) &&
      !canLandWithin(p, tick + 1)
      ? 180 + macro - 25
      : 0;
  }
  if (HIT(id) || (ctx.guard && macro !== 51)) return 0;
  if (macro >= 5 && macro <= 7) return ground && ctx.free ? macro + 1 : 0;
  if (macro >= 8 && macro <= 10) {
    if (!ground || !(flag & 3)) return 0;
    if (id === 200 && macro < 10 && ctx.sequences[tick] === 1) return 211 + macro - 8;
    if (flag & 2 && lock >= 10) return 208 + macro - 8;
    return (id < 300 || ctx.contact) && (lock <= moveLock(data, 208 + macro - 8) || flag & 2)
      ? 208 + macro - 8
      : 0;
  }
  if (macro === 11 || macro === 12 || isFlight(macro)) {
    if (!(flag & 3) || (id >= 300 && !ctx.contact)) return 0;
    const target = isFlight(macro) ? 214 : (ground ? 200 : 202) + macro - 11;
    if (ground) {
      if (target === 214 || (target === 200 && id === 204)) return 0;
    } else if (
      !ctx.airMoves ||
      (id === target && target !== 214 && ctx.sequences[tick] < 2) ||
      (target === 214 && p.spirit <= 0) ||
      canLandWithin(p, tick + 1)
    )
      return 0;
    return lock <= moveLock(data, target) || (target !== 200 && flag & 2) ? target : 0;
  }
  if (!(flag & 1) || ctx.attackLock) return 0;
  if (macro >= 28 && macro <= 39) return normalTarget(ctx, macro, lock, tick);
  if (isDashAttack(macro)) {
    if (!ground) return 0;
    const target = DASH_ATTACK[macro - 40];
    if (id === 200 && lock <= moveLock(data, target)) return target;
    return macro === 40 &&
      id === 305 &&
      ctx.contact &&
      ctx.sequences[tick] === 0 &&
      ctx.poses[tick] <= 5
      ? 305
      : 0;
  }
  if (ctx.skillLock) return 0;
  if (isSpecial(macro)) return specialTarget(ctx, macro, tick);
  return cardTarget(ctx, macro, lock);
}

// Internal motion history uses L/R/U/D = 1/2/4/8 and stores A-D press edges.
function historyDirection(word: number) {
  return ((word & 4) >> 2) | ((word & 8) >> 2) | ((word & 1) << 2) | ((word & 2) << 2);
}

const BE_PATTERN = [D, D];
const DASH_PATTERN = [
  [5, 6, 5, 6],
  [5, 4, 5, 4],
];
const HIGH_JUMP_PATTERN = [
  [5, 0, 8],
  [5, 0, 9],
  [5, 0, 7],
];

function historyWord(ctx: Rules, list: Uint16Array, padding: number, index: number) {
  const saved = ctx.history;
  const count = saved.length;
  if (index < count) return saved[index] ?? 0;
  const idx = index - count - padding;
  if (idx < 0) return 0;
  const word = list[idx] ?? 0;
  const previous = idx > 0 ? list[idx - 1] : padding ? 0 : ctx.p.prevWord;
  const facing = ctx.facing;
  return historyDirection(world(word, facing)) | (word & ~previous & 240);
}

// Mirrors the motion matcher for just the command families emitted here.
function matchMotion(
  ctx: Rules,
  list: Uint16Array,
  length: number,
  padding: number,
  pattern: number[],
  special = false,
  window = 15,
) {
  const end = ctx.history.length + padding + length;
  let step = 0;
  for (let i = end - window; i < end; i++) {
    const input = historyWord(ctx, list, padding, i);
    if (pattern === BE_PATTERN) {
      if ((input & 240) === D && ++step === 2) return 1;
      continue;
    }
    if (step === pattern.length) {
      const buttons = input & 240;
      if (buttons) return buttons & -buttons;
      continue;
    }
    if (pattern[step] === 0) {
      if (input & 8) step++;
      continue;
    }
    if ((input & 15) !== historyDirection(world(PAD[pattern[step]], ctx.facing))) {
      if (input & 240) step = 0;
      continue;
    }
    if (++step === pattern.length) {
      if (!special) return 1;
      const buttons = input & 240;
      if (buttons) return buttons & -buttons;
    }
  }
  return 0;
}

function specialCommand(ctx: Rules, length: number, padding: number, tick: number) {
  for (const slot of SPECIAL_PRIORITY) {
    const button = matchMotion(ctx, ctx.words, length, padding, MOTION[slot], true);
    if (button !== B && button !== C) continue;
    const alternate = slot !== 0 || ctx.variants[0] !== 0;
    const macro = 43 + slot * 2 + Number(button === C && alternate);
    if (specialTarget(ctx, macro, tick)) return macro;
  }
  return 0;
}

function movementCommand(ctx: Rules, length: number, padding: number, tick: number) {
  const { words, id, locks, flags, data, p } = ctx;
  const flag = flags[tick];
  if (!(flag & 3) || ctx.guard || HIT(id)) return 0;
  const lock = locks[tick];
  const word = words[length - 1];
  const horizontal = word & (FORWARD | BACK);
  const vertical = word & (1 | DOWN);
  const up = vertical === 1;
  const dashHeld = !!(word & D);
  const contact = id < 300 || ctx.contact;
  const history = ctx.movement;
  if (ctx.ground) {
    const dir = horizontal === FORWARD ? 1 : horizontal === BACK ? 2 : 0;
    if (id === 200 && ctx.sequences[tick] === 1 && up) return dir === 1 ? 212 : 211;
    if (up && flag & 2 && lock >= 10) return 208 + dir;
    if (!contact) return 0;
    if (up || history & 28) {
      for (let j = 0; j < 3; j++) {
        if (
          (lock <= moveLock(data, 208 + j) || flag & 2) &&
          ((up && dir === j && (dashHeld || lock >= 40)) ||
            matchMotion(ctx, words, length, padding, HIGH_JUMP_PATTERN[j], false, 20))
        )
          return 208 + j;
      }
    }
    if (
      id !== 204 &&
      lock <= moveLock(data, 200) &&
      ((dashHeld && !vertical && horizontal === FORWARD) ||
        ((horizontal === FORWARD || history & 3) &&
          matchMotion(ctx, words, length, padding, DASH_PATTERN[0])))
    )
      return 200;
    if (
      (lock <= moveLock(data, 201) || flag & 2) &&
      ((dashHeld && !vertical && horizontal === BACK) ||
        ((horizontal === BACK || history & 3) &&
          matchMotion(ctx, words, length, padding, DASH_PATTERN[1])))
    )
      return 201;
    return 0;
  }
  if (!contact || !ctx.airMoves || canLandWithin(p, tick + 1)) return 0;
  for (let j = 0; j < 2; j++) {
    const dash = 202 + j;
    if (
      (horizontal === (j ? BACK : FORWARD) || history & 3) &&
      (id !== dash || ctx.sequences[tick] >= 2) &&
      (lock <= moveLock(data, dash) || flag & 2) &&
      matchMotion(ctx, words, length, padding, DASH_PATTERN[j])
    )
      return dash;
  }
  return dashHeld && (horizontal || vertical) && (lock <= moveLock(data, 214) || flag & 2)
    ? 214
    : 0;
}

function movementMatches(
  ctx: Rules,
  macro: number,
  target: number,
  length: number,
  padding: number,
  tick: number,
) {
  if ((macro >= 21 && macro <= 27) || macro === 52) return true;
  const movement = movementCommand(ctx, length, padding, tick);
  return movement ? movement === target : macro < 8 || macro > 20;
}

function buttonFor(word: number) {
  return word & (A | B | C | D | AB | BC);
}

/** 结合已有指令历史写出按键序列，wall 计实际帧，tick 计有效帧。 */
export function makeRecipe(ctx: Rules, macro: number, target: number, wall: number, tick: number) {
  const { p, words, ground } = ctx;
  let pattern,
    button = 0,
    word;
  if (macro >= 5 && macro <= 10)
    word = JUMP[(macro - 5) % 3] | (macro >= 8 && target < 211 ? D : 0);
  else if (macro === 11 || macro === 12) {
    word = macro === 11 ? FORWARD : BACK;
    if (ground) word |= D;
    else pattern = DASH_PATTERN[macro - 11];
  } else if (isFlight(macro)) word = D | FLY[macro - 13];
  else if (macro >= 21 && macro <= 24) {
    word = D | BE_WORD[macro - 21];
    pattern = BE_PATTERN;
  } else if (!ground && (macro === 25 || macro === 26)) {
    // Air recovery reads the direction and any attack button directly.
    const button = !(p.prevWord & A) ? A : !(p.prevWord & B) ? B : D;
    words[0] = (macro === 25 ? FORWARD : BACK) | button;
    return 1;
  } else if (macro >= 25 && macro <= 27)
    word = macro === 27 ? 0 : (macro === 25 ? FORWARD : BACK) | A;
  else if (macro >= 28 && macro <= 39) word = NORMAL_WORD[macro - 28];
  else if (isDashAttack(macro)) word = FORWARD | (A << (macro - 40));
  else if (isSpecial(macro)) {
    pattern = MOTION[(macro - 43) >> 1];
    button = (macro - 43) & 1 ? C : B;
    word = PAD[pattern[2]] | button;
  } else if (macro === 52) word = AB;
  else if (macro === 54) word = DOWN | BC;
  else
    word =
      BC |
      (target === -12
        ? world(world(BACK, ctx.front) | (idLowGuard(ctx.id) ? DOWN : 0), ctx.facing)
        : 0);

  if (!pattern) {
    const key = buttonFor(word);
    const release = key !== D && ctx.heldButtons & key && wall === 0;
    if (release) return 0;
    words[0] = word;
    if (ground && (macro === 11 || macro === 12 || (macro >= 8 && macro <= 10))) {
      words[0] = word & ~D;
      if (movementCommand(ctx, 1, wall, tick) === target) return 1;
      words[0] = word;
    }
    // A directional normal can complete a motion left in the world-space deque.
    // Skills dispatch ahead of normals, including dash normals.
    if (
      (key === A || key === B || key === C) &&
      (key !== A || ctx.command) &&
      specialCommand(ctx, 1, wall, tick)
    )
      return 0;
    return movementMatches(ctx, macro, target, 1, wall, tick) ? 1 : 0;
  }
  const maximum = pattern === BE_PATTERN ? 3 : pattern.length;
  for (let length = 1; length <= maximum + 1 && length <= wall + 1; length++) {
    for (let j = 0; j < length - 1; j++) {
      const index = maximum - length + j;
      words[j] =
        index < 0 ? 0 : pattern === BE_PATTERN ? (index === 0 ? D : 0) : PAD[pattern[index]];
    }
    words[length - 1] = word;
    const padding = wall + 1 - length;
    if (
      button
        ? specialCommand(ctx, length, padding, tick) !== macro
        : !matchMotion(ctx, words, length, padding, pattern)
    )
      continue;
    if (movementMatches(ctx, macro, target, length, padding, tick)) return length;
  }
  return 0;
}

/** 顺序寻找首次接受帧，此后仅检查延迟表中的时点。 */
export function compileForecast(ctx: Rules, macro: number) {
  ctx.accepted.fill(-1);
  const { p, id, cancel, freeze: frozen } = ctx;
  // 生死流转斩可在打空后续段。其余攻击的收招边界由调用方检查。
  if (macro >= 28 && macro !== 52 && id >= 300 && !ctx.contact && !rekkaInput(id, macro))
    return false;
  if ((macro < 21 || macro > 27) && macro !== 52 && (HIT(id) || (ctx.guard && macro !== 51)))
    return false;
  if (isFlight(macro) && ctx.ground) return false;
  let earliest = -1;
  const nearGround = ctx.ground && ctx.free;
  if (
    macro !== 52 &&
    ctx.ground &&
    (isJumpStartup(id) || (id >= 197 && id <= 199) || (nearGround && ctx.front !== ctx.facing))
  )
    return false;
  if (isDashAttack(macro) && nearGround) {
    if (!(ctx.flags[0] & 1) || ctx.movement || ctx.bufferedButtons) return false;
    const hasButton = Boolean(ctx.heldButtons & (A << (macro - 40)));
    ctx.accepted[0] = hasButton && !frozen ? 2 : 1;
    ctx.expected[0] = DASH_ATTACK[macro - 40];
    ctx.lengths[0] = 2;
    ctx.planWords[0] = D | FORWARD;
    ctx.planWords[1] = FORWARD | (A << (macro - 40));
    return true;
  }
  if (macro >= 5 && macro <= 7 && !nearGround) return false;
  // The wake-up latch is read before the final downed pose advances.
  const timeline =
    macro >= 25 && macro <= 27 && GROUND_TECH(id) ? Math.max(1, ctx.timeline) : ctx.timeline;
  const last = Math.min(timeline, cancel ? TIMELINE : 5);
  let bucket = 0;
  for (let tick = 0; tick < last; tick++) {
    if (earliest >= 0) {
      if (++bucket >= DELAY_COUNT) break;
      tick = earliest + DELAY_BUCKETS[bucket];
      if (tick >= last) break;
    }
    const target = targetAt(ctx, macro, tick);
    if (!target) continue;
    const wall = tick + frozen;
    const length = makeRecipe(ctx, macro, target, wall, tick);
    if (!length) continue;
    // A stale attack buffer can fire before a new pulse; an immediate fresh
    // trigger replaces it. Mask plans that would have to cross that race.
    if (
      tick > 0 &&
      ctx.bufferTimer > frozen &&
      ctx.bufferedButtons &&
      ctx.flags[0] & 1 &&
      macro !== 52 &&
      !(macro >= 21 && macro <= 27)
    )
      continue;
    if (earliest === -1) earliest = tick;
    ctx.accepted[bucket] = tick;
    ctx.expected[bucket] = target;
    ctx.lengths[bucket] = length;
    for (let i = 0; i < length; i++) ctx.planWords[bucket * 5 + i] = ctx.words[i];
    if (!cancel || macro === 52) break;
  }
  return earliest >= 0;
}

/** 根据移动、飞行和蓄力状态判断是否允许继续按住指定宏。 */
export function holdAllowed(ctx: Rules, macro: number) {
  if (macro === 0) return true;
  if (!ctx.fighting) return false;
  const { id, ground, free, p } = ctx;
  const guard = macro === 2 || macro === 4;
  const airDash = id === 202 || id === 203;
  // Typhoon disables blocking even on poses with guardAvailable.
  if (guard && (airDash || ctx.attackDispatch) && ctx.weather === 13) return false;
  if (guard && airDash) return (ground && p.speedY < 0) || ctx.dashGuard;
  if (ctx.attackDispatch && macro >= 1 && macro <= 4) {
    // A horizontal hold can complete a buffered dash on the release tick.
    if (!guard && !ground) return false;
    const dispatch = ctx.attackDispatch;
    dispatch.words[0] = basicHoldWord(macro, ctx.front * dispatch.facing);
    return !movementCommand(dispatch, 1, 0, 0);
  }
  if (macro === 1 || macro === 3) return free && ground;
  if (guard) return ctx.guard || free || (id >= 6 && id <= 9) || (id >= 180 && id < 300);
  if (macro === 11) return id === 200;
  if (macro === 53) return !!ctx.charge;
  return isFlight(macro) && id === 214 && !ground && p.sequenceId < 5 && p.spirit > 0;
}

function idLowGuard(id: number) {
  return (id >= 154 && id <= 157) || id >= 163;
}
export function instantCandidate(ctx: Rules, macro: number) {
  if (!ctx.actionable || !ctx.fighting || ctx.freeze || (macro >= 21 && macro <= 27)) return null;
  const { p, id } = ctx;
  // 没有恢复边界时，只有可取消姿势能复用缓冲输入。
  if (!ctx.checkRecovery && !(ctx.flags[0] & 1) && !p.poseCancellable) return null;
  let egoWord = 0;
  if (macro >= 28 && macro <= 39) egoWord = NORMAL_WORD[macro - 28];
  else if (isDashAttack(macro)) egoWord = FORWARD | (A << (macro - 40));
  else if (isSpecial(macro))
    egoWord = PAD[MOTION[(macro - 43) >> 1][2]] | ((macro - 43) & 1 ? C : B);
  else if (macro >= 5 && macro <= 10) egoWord = JUMP[(macro - 5) % 3] | (macro >= 8 ? D : 0);
  else if (macro === 11 || macro === 12) egoWord = D | (macro === 11 ? FORWARD : BACK);
  else if (isFlight(macro)) egoWord = D | FLY[macro - 13];
  else if (macro === 51 || macro === 54) egoWord = BC | (macro === 54 ? DOWN : 0);
  else if (macro === 52) egoWord = AB;
  if (!egoWord) return null;
  const button = buttonFor(egoWord);
  const livePose = ctx.flags[0] & 1 || p.poseCancellable;
  const reuse =
    livePose &&
    ((button & (A | B | C) &&
      ctx.heldButtons & button &&
      (ctx.freshButtons | ctx.bufferedButtons) & button) ||
      (isSpecial(macro) && ctx.command));
  if (!ctx.checkRecovery && !reuse) return null;
  if (((macro === 51 || macro === 54) && !ctx.affordable) || (macro === 52 && ctx.handSize <= 1))
    return null;
  if (isSpecial(macro) && !ctx.command && !reuse) return null;
  if (
    (ctx.ground && isFlight(macro)) ||
    (!ctx.ground && macro >= 5 && macro <= 10 && !ctx.checkRecovery)
  )
    return null;
  if (id === 214 && macro > 20 && macro < 28) return null;
  return { egoWord, reuse };
}
export {
  DOWN,
  BACK,
  FORWARD,
  D,
  FLY,
  AB,
  GUARD,
  HIT,
  GROUND_TECH,
  isHold,
  isDashAttack,
  isFlight,
  isJumpStartup,
  A,
  B,
  C,
  BC,
  CHAIN,
  GROUND_NORMAL,
  AIR_NORMAL,
  DASH_ATTACK,
  SKILL_BASE,
  SPELL,
  SYSTEM,
  AIR_ATTACK_PROBES,
  isSpecial,
  BE_WORD,
  BE_GROUND,
  JUMP,
  specialCommand,
  movementMatches,
};
