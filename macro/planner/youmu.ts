/**
 * 【macro/ 宏动作层】根据妖梦姿势、取消窗口和输入历史推算可用宏。
 * 供控制器生成合法掩码，执行器再按实际帧核对指令和半灵时机。
 */

import type { BattleState, BattleData, PlayerState, Side } from '../../battle/types.ts';
import type { MacroMasks } from '../../contracts/index.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import {
  advance,
  cloneYoumuTrainingFrame,
  type AdvanceOptions,
} from '../../battle/forecast/index.ts';
import { isBorderEscapeLocked, isOnGround as onGround } from '../../battle/queries/index.ts';
import { closeYoumuReplayPlans, youmuReplayPlan } from '../timeline/youmu.ts';
import { deliveryAllowed, myonDelivery, type MyonDelivery } from '../mechanics/myon.ts';
import { canScheduleCardCycle } from '../mechanics/cards.ts';
import { loadDefaultMacroMatchData } from '../match-data.ts';
import { cloneForecastFrame, forecastTimeline, type Timeline } from '../timeline/generic.ts';
import {
  MACRO_NAMES,
  MACRO_COUNT,
  DELAY_BUCKETS,
  DELAY_COUNT,
  CARD_ONLY_CADENCE,
} from '../vocabulary.ts';
import {
  byte,
  short,
  moveWeather,
  freeze,
  skillVariant,
  chargeButton,
  meaningfulCharge,
  sequenceRing,
} from '../mechanics/youmu.ts';

const fighting = MATCH_PHASE.FIGHTING;
/** 选择防守规则、半灵送达检查和预测参数，可传入预分配的掩码数组。 */
export interface YoumuOptions {
  data?: BattleData;
  v3?: boolean;
  v4?: boolean;
  v5?: boolean;
  actionable?: boolean;
  myonDeliveryGate?: boolean;
  advanceOptions?: AdvanceOptions;
  defensePlanVersion?: number;
  /** 同一控制器在生成掩码与启动宏时共享，下一次检查会覆盖。 */
  decisionPlans?: ReturnType<typeof createYoumuDecisionPlans>;
  macroMask?: Uint8Array;
  delayMask?: Uint8Array;
}
type OneTick = {
  id: number;
  sequence: number;
  frame: number;
  pose: number;
  poseFrame: number;
  airDashCount: number;
  cycle: number;
  penny: number;
};
type Context = ReturnType<typeof createScratch> & {
  state: BattleState;
  p: PlayerState;
  opp: PlayerState;
  side: Side;
  data: BattleData;
  advanceOptions?: AdvanceOptions;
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
  hand: PlayerState['hand']['cards'];
  card: number;
  affordable: boolean;
  handStable: boolean;
  skillCard: boolean;
  heldButtons: number;
  freshButtons: number;
  bufferedButtons: number;
  delivery?: MyonDelivery;
  oneTick?: ReturnType<typeof resolveOneTick>;
  checkRecovery: boolean;
  instant: boolean;
  replayPlan?: ReturnType<typeof youmuReplayPlan>;
};
export const defaultData = await loadDefaultMacroMatchData();
const DOWN = 2,
  BACK = 4,
  FORWARD = 8,
  A = 16,
  B = 32,
  C = 64,
  D = 128,
  AB = 256,
  BC = 512;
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
const TIMELINE = 24;
// Named offsets from the ported Youmu and common player programs.
// 以下为角色 mem 的字节偏移。2000 记录受身选择，2036 是蓄力标志；short 按小端读取有符号 16 位值。
const TECH_CHOICE = 2000,
  USED_SKILL = 2048;
const CARD_LOCK = 2102,
  PENNY_LATCH = 2108,
  ATTACK_LOCK = 2124,
  SKILL_LOCK = 1316;
const VAPOR_SHUFFLED = 1228;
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

/** 根据双方横坐标选择远离对手的方向，重叠时参考朝向。 */
export function away(p: PlayerState, opp: PlayerState) {
  return opp.positionX < p.positionX
    ? FORWARD
    : opp.positionX > p.positionX
      ? BACK
      : world(BACK, p.direction);
}

/** 防御中续按后或下后，其他状态返回空输入。 */
export function fallback(p: PlayerState, opp: PlayerState) {
  return GUARD(p.actionId)
    ? away(p, opp) | ((p.actionId >= 154 && p.actionId <= 157) || p.actionId >= 163 ? DOWN : 0)
    : 0;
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

// Per-perspective clock. Observe every engine frame, including forced spans and holds.
/** 每个观察视角独立计时，强制帧和持续按键帧也要调用以跟踪接触间隔。 */
export function createCancelClock() {
  let frame = -1,
    round = -1,
    action = -1,
    sequence = -1,
    animation = -1,
    age: number | null = null,
    frozen = false;
  return (state: BattleState, side: Side) => {
    const p = state.players[side];
    if (frame === state.frame && round === state.currentRound) return age ?? 0;
    if (
      round !== state.currentRound ||
      frame + 1 !== state.frame ||
      action !== p.actionId ||
      (sequence === p.sequenceId && animation > p.currentFrame)
    )
      age = null;
    if (p.actionId < 300 || p.actionId >= 700) age = null;
    else if (age !== null) age += Number(!frozen);
    else if (
      p.poseCancellable &&
      p.collisionType !== 0 &&
      p.collisionType !== 3 &&
      !short(p, ATTACK_LOCK) &&
      !freeze(p, state.players[1 - side])
    )
      age = 0;
    frame = state.frame;
    round = state.currentRound;
    action = p.actionId;
    sequence = p.sequenceId;
    animation = p.currentFrame;
    frozen = freeze(p, state.players[1 - side]) > 0;
    return age ?? 0;
  };
}

// The dispatcher changes a fresh dedicated AB press or physical A+B chord
// from 1 to 4 on receipt. An uneven A/B hold can carry a stale 4 forward.
/** 用前后输入变化识别一次新换牌，避免把持续按住的组合键重复计数。 */
export function didCycleHand(
  old: {
    hand: { cards: { length: number } };
    inputData: { keyInput: { changeCard: number } };
  },
  p: PlayerState,
) {
  if (old.hand.cards.length < 2 || p.inputData.keyInput.changeCard !== 4) return false;
  const { a, b, changeCard } = p.inputManager;
  const chord =
    p.simultaneousButtonsOff === 0
      ? Math.abs(a - b) < 2
        ? Math.min(a, b)
        : old.inputData.keyInput.changeCard
      : 0;
  return Math.max(changeCard, chord) === 1;
}

/** 检查能否产生新的换牌按下沿，同时保留正在进行的蓄力。 */
export function canPlanCardCycle(state: BattleState, side: Side) {
  if (!canScheduleCardCycle(state, side)) return false;
  const p = state.players[side];
  // Keeping a charged A or B held can preserve the consumed chord's value.
  // Releasing the charge for a fresh edge would alter the move.
  return (
    p.simultaneousButtonsOff !== 0 ||
    p.inputData.keyInput.changeCard < 2 ||
    !(meaningfulCharge(p) & (A | B))
  );
}

/** 预分配预测时间轴和指令数组，供同一规划流程反复覆盖使用。 */
export function createScratch() {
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
    [Symbol.dispose]() {
      const ctx = this as Context;
      ctx.oneTick?.timeline?.close();
      ctx.oneTick = undefined;
      if (ctx.state) closeYoumuReplayPlans(ctx.state, ctx.side, ctx.data);
    },
  };
}

const shared = createScratch();

/** 每个控制器持有一份时间轴和按宏分开的输出槽，避免在选中后再次预测。 */
export function createYoumuDecisionPlans() {
  return {
    scratch: createScratch(),
    context: undefined as Context | undefined,
    frame: -1,
    round: -1,
    gate: false,
    rows: Array.from({ length: MACRO_COUNT }, () => ({
      accepted: new Int16Array(DELAY_COUNT),
      expected: new Int16Array(DELAY_COUNT),
      lengths: new Uint8Array(DELAY_COUNT),
      planWords: new Uint16Array(DELAY_COUNT * 5),
      instant: false,
      replayPlan: null as Context['replayPlan'],
      legal: false,
    })),
  };
}

// Predict the poses seen by input dispatch, which runs after animation update.
// Stop at an action ring exit. Live execution revalidates branch/landing changes.
// 最多前瞻 24 个动画更新，按输入判定时能见到的姿势记录取消标志、动作锁与剩余灵力。
function fillTimeline(ctx: Context) {
  const { p, data, flags, locks, poses, sequences, spirit } = ctx;
  const ring = sequenceRing(data, p.actionId);
  flags.fill(0);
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
            p.actionId === 540 ||
            p.actionId === 541)
        )
          return index;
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

/** 识别动画结束、飞行释放或即将落地等边界，提示需要实际试走。 */
export function recoveryBoundary(p: PlayerState, ground: boolean) {
  const id = p.actionId;
  return (
    (p.poseId + 1 >= p.sequenceLength && p.poseFrame + 1 >= p.poseDuration && id > 3) ||
    (id === 214 && p.sequenceId > 0 && p.sequenceId < 5 && short(p, 2006) >= 10) ||
    (ground && id >= 300 && AIR_NORMAL.includes(id)) ||
    (!ground && canLandWithin(p, 1) && p.speedY < 0)
  );
}

/** 把当前双方状态和预测时序填入 scratch，下一次准备会复用其中数组。 */
export function prepare(
  state: BattleState,
  side: Side,
  data: BattleData,
  scratch: ReturnType<typeof createScratch>,
  actionable = false,
  advanceOptions: AdvanceOptions | undefined,
  v4 = false,
  defensePlanVersion = 2,
) {
  const p = state.players[side],
    opp = state.players[1 - side];
  // Reuse the allocated arrays. Initialize all scalar fields for this frame.
  const ctx = scratch as Context;
  ctx[Symbol.dispose]();
  ctx.instant = false;
  ctx.replayPlan = null;
  ctx.oneTick = undefined;
  ctx.delivery = undefined;
  ctx.p = p;
  ctx.side = side;
  ctx.opp = opp;
  ctx.state = state;
  ctx.data = data;
  ctx.advanceOptions = advanceOptions;
  ctx.id = p.actionId;
  ctx.ground = !!onGround(ctx, p);
  ctx.contact = p.collisionType !== 0 && p.collisionType !== 3;
  ctx.freeze = freeze(p, opp);
  ctx.weather = moveWeather(p);
  ctx.facing = p.direction;
  ctx.range = Math.abs(opp.positionX - p.positionX);
  ctx.front = opp.positionX === p.positionX ? p.direction : Math.sign(opp.positionX - p.positionX);
  ctx.guard = GUARD(ctx.id);
  ctx.free = ctx.id <= 5 || (ctx.id === 9 && !ctx.ground);
  ctx.cancel = ctx.id >= 300 && ctx.id < 600;
  ctx.fighting = state.matchState === fighting && p.hp > 0;
  ctx.charge = actionable ? meaningfulCharge(p) : chargeButton(p);
  ctx.actionable = actionable;
  ctx.v4 = v4;
  ctx.defensePlanVersion = defensePlanVersion;
  ctx.timeline = ctx.fighting ? fillTimeline(ctx) : 0;
  ctx.airMoves =
    p.airDashCount < (ctx.weather === 10 ? 3 : 2) && !(p.speedY > 0 && p.positionY <= 100);
  ctx.hand = p.hand.cards;
  ctx.card = ctx.hand[0]?.id ?? -1;
  ctx.affordable =
    ctx.card >= 0 &&
    (ctx.weather === 11 ||
      ctx.hand.length >= Math.max(1, ctx.hand[0].cost - (ctx.weather === 2 ? 1 : 0)));
  // Mountain Vapor replaces the hand before inputs on its opening tick.
  ctx.handStable = ctx.weather !== 11 || byte(p, VAPOR_SHUFFLED) !== 0;
  ctx.skillCard = ctx.card >= 100 && ctx.card <= 111;
  for (let slot = 0; slot < 4; slot++) ctx.variants[slot] = skillVariant(p, slot);
  const keys = p.inputManager;
  ctx.heldButtons =
    (keys.a ? A : 0) |
    (keys.b ? B : 0) |
    (keys.c ? C : 0) |
    (keys.d ? D : 0) |
    (keys.changeCard ? AB : 0) |
    (keys.spellcard ? BC : 0);
  ctx.freshButtons = (keys.a === 1 ? A : 0) | (keys.b === 1 ? B : 0) | (keys.c === 1 ? C : 0);
  const buffered = p.inputData.bufferedKeyInput;
  ctx.bufferedButtons =
    (buffered.a ? A : 0) |
    (buffered.b ? B : 0) |
    (buffered.c ? C : 0) |
    (buffered.spellcard ? BC : 0);
  ctx.checkRecovery = actionable && ctx.fighting && !ctx.freeze && recoveryBoundary(p, ctx.ground);
  return ctx;
}

function canLandWithin(p: PlayerState, ticks: number) {
  return (
    ticks > 0 &&
    p.speedY <= 0 &&
    p.positionY + p.speedY * ticks - (Math.max(0, p.gravityY) * ticks * (ticks + 1)) / 2 <= 0
  );
}

function normalTarget(ctx: Context, macro: number, lock: number, tick: number) {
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

function specialTarget(ctx: Context, macro: number, tick: number) {
  const { id, p, ground, data } = ctx;
  const lock = ctx.locks[tick];
  const slot = (macro - 43) >> 1;
  const c = (macro - 43) & 1;
  const variant = ctx.variants[slot];
  if (ctx.spirit[tick] < 200 || (id >= 300 && !ctx.contact)) return 0;
  if (!ground && (slot !== 3 || variant !== 2)) return 0;
  if (slot === 0 && c && variant === 0) return 0;
  const base = SKILL_BASE[slot] + 5 * variant + (!ground ? 2 : 0);
  const target = base + c;
  const limit = moveLock(data, target === 551 ? 550 : target);
  return lock <= limit || (SKILL(id) && byte(p, USED_SKILL + slot) === 0) ? target : 0;
}

function cardTarget(ctx: Context, macro: number, lock: number) {
  const { card, id, data, p, ground } = ctx;
  if (!ctx.handStable || !ctx.affordable || byte(p, CARD_LOCK) || (id >= 300 && !ctx.contact))
    return 0;
  if (macro === 54) return ground && ctx.skillCard && lock <= moveLock(data, 690) ? 690 : 0;
  if (card === 12) return id >= 150 && id <= 158 && !byte(p, PENNY_LATCH) && ground ? -12 : 0;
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
export function targetAt(ctx: Context, macro: number, tick: number) {
  const { id, ground, p, flags, locks, data } = ctx;
  const flag = flags[tick],
    lock = locks[tick];
  if (macro === 52) return ctx.handStable && id <= 599 && ctx.hand.length > 1 ? -52 : 0;
  if (macro >= 21 && macro <= 24) {
    if (
      !(flag & 3) ||
      isBorderEscapeLocked(p) ||
      (ctx.opp.actionId >= 600 && ctx.opp.actionId <= 689) ||
      (p.maxSpirit < 200 && ctx.weather !== 0)
    )
      return 0;
    if (!ground) return id === 158 && macro >= 23 ? (macro === 23 ? 226 : 225) : 0;
    return id >= 150 && id <= 157 ? BE_GROUND[macro - 21] : 0;
  }
  if (macro >= 25 && macro <= 27) {
    if (GROUND_TECH(id) && ground) {
      if (macro === 27 && short(p, TECH_CHOICE)) return 0;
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
  if (!(flag & 1) || short(p, ATTACK_LOCK)) return 0;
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
  if (short(p, SKILL_LOCK)) return 0;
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

function historyWord(ctx: Context, list: Uint16Array, padding: number, index: number) {
  const saved = ctx.p.inputData.commandInputBuffer;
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
  ctx: Context,
  list: Uint16Array,
  length: number,
  padding: number,
  pattern: number[],
  special = false,
  window = 15,
) {
  const end = ctx.p.inputData.commandInputBuffer.length + padding + length;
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

function specialCommand(ctx: Context, length: number, padding: number, tick: number) {
  for (const slot of SPECIAL_PRIORITY) {
    const button = matchMotion(ctx, ctx.words, length, padding, MOTION[slot], true);
    if (button !== B && button !== C) continue;
    const alternate = slot !== 0 || ctx.variants[0] !== 0;
    const macro = 43 + slot * 2 + Number(button === C && alternate);
    if (specialTarget(ctx, macro, tick)) return macro;
  }
  return 0;
}

function movementCommand(ctx: Context, length: number, padding: number, tick: number) {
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
  const history = p.inputData.movementCombination;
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
  ctx: Context,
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
export function makeRecipe(
  ctx: Context,
  macro: number,
  target: number,
  wall: number,
  tick: number,
) {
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
  else word = BC | (target === -12 ? world(fallback(p, ctx.opp), p.direction) : 0);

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
      (key !== A || p.inputData.commandCombination) &&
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
function compileForecast(ctx: Context, macro: number) {
  ctx.accepted.fill(-1);
  const { p, id, cancel, freeze: frozen } = ctx;
  // 未接触的攻击无法转入普通技、必杀或用卡。边界帧仍由 compileInstant 试走。
  if (macro >= 28 && macro !== 52 && id >= 300 && !ctx.contact) return false;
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
    if (!(ctx.flags[0] & 1) || p.inputData.movementCombination || ctx.bufferedButtons) return false;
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
      p.inputData.bufferTimer > frozen &&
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

const oneTickCache = new WeakMap<
  BattleState,
  {
    data: BattleData;
    frame: number;
    sides: Map<AdvanceOptions, Map<number, OneTick>>[];
  }
>();
const probeOptions = { cloneFrame: cloneForecastFrame };

function resolveOneTick(ctx: Context) {
  let cached = oneTickCache.get(ctx.state);
  if (!cached || cached.data !== ctx.data || cached.frame !== ctx.state.frame) {
    cached = {
      data: ctx.data,
      frame: ctx.state.frame,
      sides: [new Map(), new Map()],
    };
    oneTickCache.set(ctx.state, cached);
  }
  const cache = cached.sides[ctx.side];
  const options = ctx.advanceOptions;
  const key =
    options &&
    Object.keys(options).some(
      (name) =>
        name !== 'cloneFrame' ||
        (options.cloneFrame !== cloneYoumuTrainingFrame &&
          options.cloneFrame !== cloneForecastFrame),
    )
      ? options
      : probeOptions;
  let words = cache.get(key);
  if (!words) cache.set(key, (words = new Map()));
  return { key, words, timeline: undefined as Timeline | undefined };
}

function nextPlayer(ctx: Context, word: number) {
  const resolved = (ctx.oneTick ??= resolveOneTick(ctx));
  const { key, words } = resolved;
  let receipt = words.get(word);
  if (receipt === undefined) {
    let next;
    if (key === probeOptions) {
      const timeline = (resolved.timeline ??= forecastTimeline(ctx.state, ctx.side, ctx.data));
      // Card cycling reads the resulting key state as well as the action.
      next =
        word & AB
          ? timeline.child(timeline.root, word).state
          : timeline.receipt(timeline.root, word);
    } else
      next =
        ctx.side === 0
          ? advance(ctx.state, word, 0, ctx.data, key)
          : advance(ctx.state, 0, word, ctx.data, key);
    // Keep a compact receipt for subsequent lookups.
    const p = next.players[ctx.side];
    if (!('inputData' in p)) throw Error('Full forecast receipt required');
    receipt = {
      id: p.actionId,
      sequence: p.sequenceId,
      frame: p.currentFrame,
      pose: p.poseId,
      poseFrame: p.poseFrame,
      airDashCount: p.airDashCount,
      cycle: p.inputData.keyInput.changeCard,
      penny: byte(p, PENNY_LATCH),
    };
    words.set(word, receipt);
  }
  return receipt;
}

function receiptMatches(ctx: Context, macro: number, next: OneTick) {
  const { id, p } = ctx;
  if (macro === 52)
    return next.cycle === 4 && ctx.hand.length > 1 && p.inputManager.changeCard === 0 ? -52 : 0;
  if (macro === 51 && ctx.card === 12) return next.penny && !byte(p, PENNY_LATCH) ? -12 : 0;
  if (
    next.id === id &&
    !(
      next.frame === 0 &&
      next.pose === 0 &&
      next.poseFrame === 0 &&
      (p.currentFrame > 0 || next.sequence !== p.sequenceId)
    ) &&
    !(next.id === 214 && next.airDashCount > p.airDashCount)
  )
    return 0;
  const target = next.id;
  let matches = false;
  if (macro >= 28 && macro <= 39) {
    matches =
      target === GROUND_NORMAL[macro - 28] ||
      target === AIR_NORMAL[macro - 28] ||
      (macro === 28 && (target === 301 || target === CHAIN[id])) ||
      (macro === 30 && target === 311);
  } else if (isDashAttack(macro)) matches = target === DASH_ATTACK[macro - 40];
  else if (isSpecial(macro)) {
    const slot = (macro - 43) >> 1,
      variant = ctx.variants[slot],
      c = (macro - 43) & 1;
    const ground = SKILL_BASE[slot] + variant * 5 + c;
    matches =
      (target === ground && !(ground === 501)) ||
      (slot === 3 && variant === 2 && target === ground + 2) ||
      (slot === 2 &&
        variant === 0 &&
        id >= 540 &&
        id <= 541 &&
        target === 540 &&
        next.sequence !== p.sequenceId);
  } else if (macro >= 5 && macro <= 7) matches = target === macro + 1;
  else if (macro >= 8 && macro <= 10)
    matches = target === macro + 200 || (macro < 10 && target === macro + 203);
  else if (macro === 11) matches = target === 200 || target === 202;
  else if (macro === 12) matches = target === 201 || target === 203;
  else if (isFlight(macro)) matches = target === 214;
  else if (macro === 54) matches = target === 690 && ctx.skillCard;
  else if (macro === 51) {
    const skill = ctx.skillCard
      ? SKILL_BASE[(ctx.card - 100) % 4] + 5 * Math.floor((ctx.card - 100) / 4)
      : -1;
    matches =
      target === SPELL[ctx.card] ||
      target === SYSTEM[ctx.card] ||
      target === skill ||
      (ctx.card === 111 && target === 572);
  }
  return matches && target ? target : 0;
}

// Youmu updates before polling input. Recovery, landing, flight release, and
// held presses already in the engine buffer can accept a command on that tick.
// Probe only those boundary cases and share each input trial across the mask.
function compileInstant(ctx: Context, macro: number) {
  if (!ctx.actionable || !ctx.fighting || ctx.freeze || (macro >= 21 && macro <= 27)) return false;
  const { p, id } = ctx;
  // 没有恢复边界时，只有可取消姿势能复用缓冲输入。
  if (!ctx.checkRecovery && !(ctx.flags[0] & 1) && !p.poseCancellable) return false;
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
  if (!egoWord) return false;
  const button = buttonFor(egoWord);
  const livePose = ctx.flags[0] & 1 || p.poseCancellable;
  const reuse =
    livePose &&
    ((button & (A | B | C) &&
      ctx.heldButtons & button &&
      (ctx.freshButtons | ctx.bufferedButtons) & button) ||
      (isSpecial(macro) && p.inputData.commandCombination));
  if (!ctx.checkRecovery && !reuse) return false;
  if (((macro === 51 || macro === 54) && !ctx.affordable) || (macro === 52 && ctx.hand.length <= 1))
    return false;
  if (isSpecial(macro) && !p.inputData.commandCombination && !reuse) return false;
  if (
    (ctx.ground && isFlight(macro)) ||
    (!ctx.ground && macro >= 5 && macro <= 10 && !ctx.checkRecovery)
  )
    return false;
  if (id === 214 && macro > 20 && macro < 28) return false;
  const primary = world(egoWord, p.direction);
  const alternative = world(egoWord, ctx.front);
  let target = receiptMatches(ctx, macro, nextPlayer(ctx, primary));
  let selected = primary;
  if (!target && alternative !== primary) {
    target = receiptMatches(ctx, macro, nextPlayer(ctx, alternative));
    selected = alternative;
  }
  if (!target && (reuse || (isSpecial(macro) && p.inputData.commandCombination))) {
    target = receiptMatches(ctx, macro, nextPlayer(ctx, 0));
    selected = 0;
  }
  if (!target) return false;
  ctx.accepted.fill(-1);
  ctx.accepted[0] = 0;
  ctx.expected[0] = target;
  ctx.lengths[0] = 1;
  ctx.planWords[0] = selected;
  ctx.instant = true;
  return true;
}

/** 逐桶验证候选宏并记录可接受时机，至少一个桶可用才返回真。 */
export function compile(ctx: Context, macro: number, myonDeliveryGate: boolean = false) {
  ctx.instant = false;
  ctx.replayPlan = null;
  // 结界和受身只在防御或受击动作上有目标，也不参与即时试走。
  if (macro >= 21 && macro <= 27 && !(macro <= 24 ? ctx.guard : HIT(ctx.id))) return false;
  const cardHeld = ctx.p.inputData.keyInput.spellcard || ctx.p.inputData.bufferedKeyInput.spellcard;
  if (
    ctx.v4 &&
    ctx.defensePlanVersion >= 2 &&
    ((ctx.guard && ((macro >= 8 && macro <= 10) || (macro >= 21 && macro <= 24))) ||
      (ctx.skillCard && macro === 54) ||
      (ctx.card >= 0 && cardHeld && macro === 51))
  ) {
    const plan = youmuReplayPlan(ctx.state, ctx.side, ctx.data, macro);
    if (!plan) return false;
    ctx.replayPlan = plan;
    ctx.accepted.fill(-1);
    for (const [bucket, command] of plan.row.entries()) {
      if (!command || command.hold) continue;
      ctx.accepted[bucket] = command.wait;
      ctx.expected[bucket] = command.expected;
      ctx.lengths[bucket] = 0;
    }
    return true;
  }
  if (
    (macro === 54 && !ctx.skillCard) ||
    (macro === 51 && !ctx.affordable) ||
    (macro === 44 && ctx.variants[0] === 0)
  )
    return false;
  if (macro === 52 && ctx.v4) {
    if (!canPlanCardCycle(ctx.state, ctx.side)) return false;
    ctx.accepted.fill(-1);
    ctx.accepted[0] = 0;
    ctx.expected[0] = -52;
    ctx.lengths[0] = 1;
    ctx.planWords[0] = AB;
    return true;
  }
  const scheduled = compileForecast(ctx, macro);
  const legal = ((!scheduled || ctx.accepted[0] > 0) && compileInstant(ctx, macro)) || scheduled;
  if (
    !legal ||
    !myonDeliveryGate ||
    !((macro >= 37 && macro <= 39) || macro === 49 || macro === 50)
  )
    return legal;
  // 启用半灵送达检查时，C 系射击和 22B/C 逐桶验证；某一延迟被剔除后，其他延迟仍可保留。
  for (let b = 0; b < DELAY_COUNT; b++) {
    if (
      ctx.accepted[b] >= 0 &&
      !deliveryAllowed(ctx, ctx.expected[b], ctx.accepted[b], (ctx.delivery ??= myonDelivery(ctx)))
    )
      ctx.accepted[b] = -1;
  }
  return ctx.accepted.some((tick) => tick >= 0);
}

/** 检查当前空中姿势能否接入任一候选攻击。 */
export function airAttackOpen(ctx: Context) {
  if (ctx.ground || ctx.freeze) return false;
  for (const macro of AIR_ATTACK_PROBES)
    if (compile(ctx, macro) && ctx.accepted[0] === 0) return true;
  return false;
}

/** 根据移动、飞行和蓄力状态判断是否允许继续按住指定宏。 */
export function holdAllowed(ctx: Context, macro: number) {
  if (macro === 0) return true;
  if (!ctx.fighting) return false;
  const { id, ground, free, p } = ctx;
  if (macro === 1 || macro === 3) return free && ground;
  if (macro === 2 || macro === 4)
    return ctx.guard || free || (id >= 6 && id <= 9) || (id >= 180 && id < 300);
  if (macro === 11) return id === 200;
  if (macro === 53) return !!ctx.charge;
  return isFlight(macro) && id === 214 && !ground && p.sequenceId < 5 && p.spirit > 0;
}

// delayMask is a byte per macro. Bit i refers to DELAY_BUCKETS[i].
// Pass caller-owned arrays in options to reuse them across frames.
// WAIT 始终开放。macroMask 每宏占一项，delayMask 同一项的第 b 位表示该宏可选第 b 个延迟桶。
/** WAIT 始终可用，delayMask 每宏占一字节，第 i 位对应 DELAY_BUCKETS[i] 帧。 */
export function extractMacroMasks(state: BattleState, side: Side, options: YoumuOptions = {}) {
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT);
  const delayMask = options.delayMask ?? new Uint8Array(MACRO_COUNT);
  macroMask.fill(0);
  delayMask.fill(0);
  macroMask[0] = delayMask[0] = 1;
  const v4 = options.v4 || options.v5;
  const gate = options.myonDeliveryGate ?? Boolean(options.v3 || v4);
  const plans = options.decisionPlans;
  using ctx = prepare(
    state,
    side,
    options.data ?? defaultData,
    plans?.scratch ?? shared,
    options.actionable ?? (options.v3 || v4),
    options.advanceOptions,
    v4,
    options.defensePlanVersion,
  );
  if (plans) {
    plans.context = ctx;
    plans.frame = state.frame;
    plans.round = state.currentRound;
    plans.gate = gate;
  }
  let isCancelContext = false;
  let legalMacroCount = 1;
  if (ctx.fighting) {
    for (let macro = 1; macro < MACRO_COUNT; macro++) {
      if (holdAllowed(ctx, macro)) {
        macroMask[macro] = delayMask[macro] = 1;
        legalMacroCount++;
        continue;
      }
      if (isHold(macro)) continue;
      // 直接写入该宏独占的延迟槽。后续宏只复用时间轴和临时输入。
      const row = plans?.rows[macro];
      if (row) {
        ctx.accepted = row.accepted;
        ctx.expected = row.expected;
        ctx.lengths = row.lengths;
        ctx.planWords = row.planWords;
        row.legal = false;
      }
      if (!compile(ctx, macro, gate)) continue;
      if (row) {
        row.legal = true;
        row.instant = ctx.instant;
        row.replayPlan = ctx.replayPlan;
      }
      macroMask[macro] = 1;
      legalMacroCount++;
      for (let bucket = 0; bucket < DELAY_COUNT; bucket++) {
        if (ctx.accepted[bucket] >= 0) delayMask[macro] |= 1 << bucket;
      }
      if ((ctx.cancel && macro !== 52) || ctx.replayPlan?.cancel) isCancelContext = true;
    }
  }
  const masks: MacroMasks = { macroMask, delayMask, isCancelContext, legalMacroCount };
  if (v4) masks.comboCardDecision = Boolean(macroMask[52] && ctx.cancel);
  return masks;
}

// Cycling is legal through many locked frames. Sample this isolated choice
// at action onset and periodically, without creating four-frame WAIT labels.
// 仅有 WAIT 时跳过采样；若唯一替代项是换牌，连段换牌可立即决策，其余只在未冻结的指定节拍开放。
/** 只有等待时跳过决策，仅多出换牌时按连段状态、冻结和指定节拍放行。 */
export function hasMacroDecision(state: BattleState, side: Side, masks: MacroMasks) {
  if (masks.legalMacroCount <= 1) return false;
  if (masks.legalMacroCount !== 2 || !masks.macroMask[52] || masks.comboCardDecision) return true;
  const p = state.players[side];
  return !freeze(p, state.players[1 - side]) && p.currentFrame % CARD_ONLY_CADENCE === 0;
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
  PENNY_LATCH,
  isHold,
  isDashAttack,
  isFlight,
  isJumpStartup,
};
