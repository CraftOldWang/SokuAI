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
import { MACRO_COUNT, DELAY_BUCKETS, DELAY_COUNT, CARD_ONLY_CADENCE } from '../vocabulary.ts';
import {
  byte,
  short,
  moveWeather,
  freeze,
  skillVariant,
  chargeButton,
  meaningfulCharge,
} from '../mechanics/youmu.ts';

import {
  type Rules,
  ruleScratch,
  prepareRules,
  atRecovery,
  instantCandidate,
  compileForecast,
  holdAllowed,
  targetAt,
  makeRecipe,
  world,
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
} from './static/youmu-rules.ts';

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
  delayMask?: Uint16Array;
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
type Context = ReturnType<typeof createScratch> &
  Rules & {
    state: BattleState;
    p: PlayerState;
    opp: PlayerState;
    side: Side;
    advanceOptions?: AdvanceOptions;
    delivery?: MyonDelivery;
    oneTick?: ReturnType<typeof resolveOneTick>;
    instant: boolean;
    replayPlan?: ReturnType<typeof youmuReplayPlan>;
  };
export const defaultData = await loadDefaultMacroMatchData();
const TECH_CHOICE = 2000,
  USED_SKILL = 2048,
  CARD_LOCK = 2102,
  PENNY_LATCH = 2108,
  ATTACK_LOCK = 2124,
  SKILL_LOCK = 1316,
  VAPOR_SHUFFLED = 1228;
export { holdAllowed, targetAt, makeRecipe, world };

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
    ...ruleScratch(),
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

export function recoveryBoundary(p: PlayerState, ground: boolean) {
  return atRecovery(p, ground, p.sequenceLength, short(p, 2006));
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
  ctx.ground = !!onGround(ctx, p);
  ctx.freeze = freeze(p, opp);
  ctx.weather = moveWeather(p);
  ctx.facing = p.direction;
  ctx.fighting = state.matchState === fighting && p.hp > 0;
  ctx.charge = actionable ? meaningfulCharge(p) : chargeButton(p);
  ctx.actionable = actionable;
  ctx.v4 = v4;
  ctx.defensePlanVersion = defensePlanVersion;
  ctx.handSize = p.hand.cards.length;
  ctx.card = p.hand.cards[0]?.id ?? -1;
  ctx.borderLocked = isBorderEscapeLocked(p);
  ctx.opponentAction = opp.actionId;
  ctx.techChoice = short(p, TECH_CHOICE);
  ctx.attackLock = short(p, ATTACK_LOCK);
  ctx.skillLock = short(p, SKILL_LOCK);
  ctx.cardLocked = !!byte(p, CARD_LOCK);
  ctx.pennyActive = !!byte(p, PENNY_LATCH);
  ctx.rekkaLevel = byte(p, 1702);
  ctx.usedSkills = p.mem.subarray(USED_SKILL, USED_SKILL + 4);
  ctx.history = p.inputData.commandInputBuffer;
  ctx.movement = p.inputData.movementCombination;
  ctx.command = p.inputData.commandCombination;
  ctx.bufferTimer = p.inputData.bufferTimer;
  // Mountain Vapor replaces the hand before inputs on its opening tick.
  ctx.handStable = ctx.weather !== 11 || byte(p, VAPOR_SHUFFLED) !== 0;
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
  prepareRules(
    ctx,
    opp.positionX - p.positionX,
    p.hand.cards[0]?.cost ?? 0,
    p.sequenceLength,
    short(p, 2006),
  );
  return ctx;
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
    return next.cycle === 4 && ctx.handSize > 1 && p.inputManager.changeCard === 0 ? -52 : 0;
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
  const candidate = instantCandidate(ctx, macro);
  if (!candidate) return false;
  const { egoWord, reuse } = candidate;
  const { p } = ctx;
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

// delayMask is a uint16 per macro. Bit i refers to DELAY_BUCKETS[i].
// Pass caller-owned arrays in options to reuse them across frames.
// WAIT 始终开放。macroMask 每宏占一项，delayMask 同一项的第 b 位表示该宏可选第 b 个延迟桶。
/** WAIT 始终可用，delayMask 每宏占两字节，第 i 位对应 DELAY_BUCKETS[i] 帧。 */
export function extractMacroMasks(state: BattleState, side: Side, options: YoumuOptions = {}) {
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT);
  const delayMask = options.delayMask ?? new Uint16Array(MACRO_COUNT);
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
