/**
 * 【macro/ 宏动作层】跟踪妖梦指令、蓄力、飞行和换牌的实际执行过程。
 * 读取规划器的输入方案，每帧结合冻结、转向和动作反馈决定按键。
 */

import type { BattleState, Side } from '../../battle/types.ts';
import type {
  MacroExecutor,
  MacroState,
  MacroPlanTable,
  DelayBucket,
} from '../../contracts/index.ts';
import { byte, freeze, chargeButton, meaningfulCharge } from '../mechanics/youmu.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { isOnGround as onGround } from '../../battle/queries/index.ts';
import { canDeliverMyon, deliveryAllowed, staticMyonBusy } from '../mechanics/myon.ts';
import { canCycleCardNow } from '../mechanics/cards.ts';
import {
  MACRO_NAMES,
  MACRO_COUNT,
  MACRO_OUTCOME,
  DELAY_BUCKETS,
  DEFAULT_HOLD_CADENCE,
  BASIC_HOLD_CADENCE,
  holdNeedsNextFrame,
} from '../vocabulary.ts';
import { extractBattleFacts } from '../planner/static/facts.ts';
import { prepareStatic, staticAirAttackOpen } from '../planner/static/youmu.ts';
import type { Command } from '../planner/generic.ts';
import {
  type YoumuOptions,
  defaultData,
  didCycleHand,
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
  world,
  away,
  fallback,
  createScratch,
  prepare,
  recoveryBoundary,
  holdAllowed,
  compile,
  airAttackOpen,
  canPlanCardCycle,
  targetAt,
  makeRecipe,
} from '../planner/youmu.ts';

const fighting = MATCH_PHASE.FIGHTING;
// Scalar receipts survive in-place ticks, including time stop, hand cycling and Penny.
function capture(state: BattleState, side: Side) {
  const p = state.players[side],
    opp = state.players[1 - side];
  return {
    state,
    frame: state.frame,
    currentRound: state.currentRound,
    inputIndex: state.inputIndex,
    frozen: freeze(p, opp) > 0,
    opponentAction: opp.actionId,
    actionId: p.actionId,
    currentFrame: p.currentFrame,
    sequenceId: p.sequenceId,
    hitstop: p.hitstop,
    direction: p.direction,
    collisionType: p.collisionType,
    poseCancellable: p.poseCancellable,
    poseHighJumpCancellable: p.poseHighJumpCancellable,
    penny: byte(p, PENNY_LATCH),
    hand: { cards: { length: p.hand.cards.length } },
    inputData: { keyInput: { changeCard: p.inputData.keyInput.changeCard } },
  };
}
interface ActivePlan {
  macro: number;
  delay: DelayBucket;
  source: number;
  hold: boolean;
  steering: boolean;
  elapsed: number;
  activeTicks: number;
  committed: boolean;
  triggered: boolean;
  expected: number;
  awaitAirAttack: boolean;
  startedPrefix: boolean;
  words: number[];
  acceptAt: number;
  card: number | null;
  handSize: number;
  dashStart: boolean;
  instant: boolean;
  command?: Command;
}
const EMPTY_OUTCOME: Required<MacroState> = {
  active: false,
  macroId: null,
  delayBucket: 0,
  elapsedFrames: 0,
  committed: false,
  interrupted: false,
  interruptReason: null,
};

/** 基础持续动作按席位设置决策间隔，延迟按有效帧计，经过帧数包括停顿。 */
export function createYoumuMacroExecutor({
  side,
  holdCadence = DEFAULT_HOLD_CADENCE,
  basicHoldCadence = BASIC_HOLD_CADENCE,
  cycleHead = false,
  legacyActiveHold = false,
  data = defaultData,
  v5 = false,
  v4 = v5,
  v3 = v4,
  actionable = v3,
  myonDeliveryGate = v3,
  exactHold = true,
  advanceOptions,
  defensePlanVersion,
  decisionPlans,
  plannerMode = 'forecast',
  onOutcome,
}: YoumuOptions & {
  side: Side;
  holdCadence?: number;
  basicHoldCadence?: number;
  cycleHead?: boolean;
  legacyActiveHold?: boolean;
  exactHold?: boolean;
  plannerMode?: 'static' | 'forecast';
  onOutcome?: (state: BattleState, result: MacroState) => void;
}): MacroExecutor {
  if (side !== 0 && side !== 1) throw new RangeError('side must be 0 or 1');
  if (!Number.isInteger(holdCadence) || holdCadence < 1)
    throw new RangeError('holdCadence must be positive');
  if (!Number.isSafeInteger(basicHoldCadence) || basicHoldCadence < 1)
    throw new RangeError('basicHoldCadence must be positive');
  const scratch = createScratch();
  let plan: ActivePlan | null = null;
  let outcome = EMPTY_OUTCOME;
  let observed: BattleState | undefined;
  let observedFrame: number | undefined;
  let emitted: ReturnType<typeof capture> | undefined;
  let word = 0;

  function finish(reason: string | null = null) {
    if (!plan) return;
    outcome = {
      active: false,
      macroId: plan.macro,
      delayBucket: plan.delay,
      elapsedFrames: plan.elapsed,
      committed: plan.committed,
      interrupted: reason !== null,
      interruptReason: reason,
    };
    plan = null;
    onOutcome?.(observed!, outcome);
  }

  // 每个观察只结算一次。elapsed 计经过的帧，activeTicks 只计未冻结的输入判定；发出按键后仍须核对动作或卡牌反馈。
  function sync(state: BattleState) {
    if (state === observed && state.frame === observedFrame) return;
    observedFrame = state.frame;
    observed = state;
    if (!plan || !emitted) return;
    if (state.frame < emitted.frame || state.inputIndex < emitted.inputIndex)
      return finish('timeline-reset');
    const p = state.players[side],
      old = emitted;
    const opp = state.players[1 - side];
    const wasFrozen = emitted.frozen;
    plan.elapsed += Math.max(1, state.frame - emitted.frame);
    if (!wasFrozen) plan.activeTicks++;
    const hold = plan.hold;
    const basic = hold && holdNeedsNextFrame(plan.macro) && !legacyActiveHold;
    const multiTick = basic && basicHoldCadence > 1;
    const isTech = plan.macro >= 25 && plan.macro <= 27;
    const reset =
      p.actionId !== old.actionId ||
      p.currentFrame < old.currentFrame ||
      p.sequenceId !== old.sequenceId;
    const cardAccepted =
      (plan.expected === -52 &&
        (v4 ? didCycleHand(old, p) : p.inputData.keyInput.changeCard === 4)) ||
      (plan.expected === -12 && byte(p, PENNY_LATCH) && !old.penny);
    const sameNormal =
      (plan.macro === 28 &&
        (p.actionId === 300 || p.actionId === 301) &&
        (plan.expected === 300 || plan.expected === 301)) ||
      (plan.macro === 30 &&
        (p.actionId === 303 || p.actionId === 311) &&
        (plan.expected === 303 || plan.expected === 311));
    if (
      plan.triggered &&
      (cardAccepted || ((p.actionId === plan.expected || sameNormal) && reset))
    ) {
      plan.committed = true;
      if (!hold) return finish();
    }
    if (
      isTech &&
      plan.triggered &&
      p.actionId !== old.actionId &&
      (p.actionId === 180 || p.actionId === 181 || (p.actionId >= 197 && p.actionId <= 199))
    ) {
      return finish('tech-direction-changed');
    }
    if (state.matchState !== fighting || state.currentRound !== emitted.currentRound)
      return finish('round-change');
    // Input history is written even in hitstop. A basic hold can complete
    // there without spending an active tick or delaying the next decision.
    if (
      plannerMode === 'static' &&
      !multiTick &&
      hold &&
      p.prevWord === word &&
      ((wasFrozen && holdNeedsNextFrame(plan.macro) && p.actionId === old.actionId) ||
        (plan.macro === 0 && HIT(old.actionId) && HIT(p.actionId)) ||
        ((plan.macro === 2 || plan.macro === 4) && GUARD(p.actionId)) ||
        p.actionId === 10 ||
        p.actionId === 215)
    )
      plan.committed = true;
    if (p.hitstop > old.hitstop && GUARD(p.actionId)) return finish('guardstun');
    if (p.actionId !== old.actionId) {
      if (HIT(p.actionId) && !(isTech && p.actionId === 98 && old.actionId === 97))
        return finish('hitstun');
      if (GUARD(p.actionId) && !GUARD(old.actionId)) return finish('guardstun');
      if (p.actionId === 10 || p.actionId === 215) return finish('landing');
      if (
        hold &&
        (plan.source >= 300 || plan.steering || old.actionId === 200 || GUARD(old.actionId))
      ) {
        plan.committed ||= !wasFrozen;
        return finish();
      }
      if (plan.macro !== 52 && (plan.source >= 300 || (plan.triggered && !isTech)))
        return finish('action-change');
    }
    if (hold) {
      plan.committed ||= !wasFrozen;
      // Cadence one preserves per-frame decisions even during hitstop.
      if (basic && !multiTick) return finish();
      if (exactHold) {
        const ground = onGround({ state, data }, p);
        if (plan.awaitAirAttack && !ground) {
          if (plannerMode === 'static') {
            if (
              staticAirAttackOpen(extractBattleFacts(state, side, data), data, {
                v3,
                v4,
                v5,
                actionable,
              })
            )
              return finish();
          } else {
            using ctx = prepare(state, side, data, scratch, actionable, advanceOptions);
            if (airAttackOpen(ctx)) return finish();
          }
        }
        if (
          actionable &&
          ground &&
          p.actionId >= 300 &&
          !freeze(p, opp) &&
          recoveryBoundary(p, ground)
        )
          return finish();
      }
      const newlyOpen =
        p.actionId >= 300 &&
        ((p.poseCancellable && !old.poseCancellable) ||
          (p.poseHighJumpCancellable && !old.poseHighJumpCancellable));
      if (
        newlyOpen ||
        (p.actionId >= 300 &&
          (p.collisionType !== old.collisionType || (wasFrozen && !freeze(p, opp))))
      )
        return finish();
      const oldOpponentAction = emitted.opponentAction;
      if (
        actionable &&
        !wasFrozen &&
        opp.actionId !== oldOpponentAction &&
        (opp.actionId >= 300 || oldOpponentAction >= 300)
      )
        return finish();
      // 连段中的等待允许隔帧再换一张，其他宏继续遵守原指令与节拍。
      const cycleWindow =
        cycleHead &&
        plan.macro === 0 &&
        plan.source >= 300 &&
        plan.source < 600 &&
        plan.handSize >= 2;
      if (
        (cycleWindow && plan.activeTicks >= 2) ||
        plan.activeTicks >= (multiTick ? basicHoldCadence : holdCadence) ||
        p.direction !== old.direction
      )
        return finish();
    } else if (plan.triggered && !isTech) return finish('command-rejected');
    if (isTech && plan.elapsed > 150) return finish('tech-expired');
    if (!hold && !isTech && p.direction !== old.direction && plan.startedPrefix)
      return finish('facing-invalidation');
    if (
      !hold &&
      plan.card !== null &&
      (p.hand.cards[0]?.id !== plan.card || p.hand.cards.length !== plan.handSize)
    )
      return finish('card-changed');
    if (!hold && plan.source >= 300 && old.collisionType !== p.collisionType && !plan.triggered) {
      // Youmu writes collisionType=1 on projectile release. This
      // predictable transition opens the planned high-jump window.
      const release =
        plannerMode === 'static' &&
        plan.macro >= 8 &&
        plan.macro <= 10 &&
        [510, 511, 560, 561].includes(plan.source) &&
        p.actionId === plan.source &&
        old.collisionType === 0 &&
        p.collisionType === 1;
      if (!release) return finish('contact-change');
    }
    if (opp.hp <= 0) finish('round-change');
  }

  // Accept an offset in active frames. Use DELAY_BUCKETS[index] for a mask bit.
  /** delayBucket 传入桶对应的有效帧数，冻结帧只计入实际经过时间。 */
  function startMacro(
    state: BattleState,
    macroId: number,
    delayBucket: DelayBucket = 0,
    plans?: MacroPlanTable,
  ) {
    sync(state);
    const bucket = DELAY_BUCKETS.indexOf(delayBucket);
    if (!Number.isInteger(macroId) || macroId < 0 || macroId >= MACRO_COUNT || bucket < 0) {
      throw new RangeError('Unknown macro ID or delay offset');
    }
    if (plan) throw new Error('A macro is already active');
    if (plannerMode === 'static') {
      const selected = plans?.[macroId]?.[bucket];
      if (!selected)
        throw new RangeError(
          'Missing static Youmu plan for ' + MACRO_NAMES[macroId] + ' at ' + delayBucket,
        );
      const p = state.players[side];
      const hold = !!selected.hold;
      // A single word dispatched on the decision tick was just checked by the
      // compiler. Longer plans must revalidate against the eventual input frame.
      const scheduled = !selected.hold && selected.acceptAt !== undefined && selected.elapsed > 1;
      plan = {
        macro: macroId,
        delay: delayBucket,
        source: p.actionId,
        hold,
        steering: hold && isFlight(macroId),
        elapsed: 0,
        activeTicks: 0,
        committed: false,
        triggered: false,
        expected: selected.expected ?? 0,
        awaitAirAttack:
          hold &&
          exactHold &&
          isJumpStartup(p.actionId) &&
          !staticAirAttackOpen(extractBattleFacts(state, side, data), data, {
            v3,
            v4,
            v5,
            actionable,
          }),
        startedPrefix: false,
        words: scheduled ? selected.words.map((w) => world(w, p.direction)) : [],
        acceptAt: scheduled ? selected.acceptAt! : 0,
        card:
          macroId === 51 || (macroId === 52 && !v4) || macroId === 54
            ? (p.hand.cards[0]?.id ?? -1)
            : null,
        handSize: p.hand.cards.length,
        dashStart: scheduled && isDashAttack(macroId) && p.actionId <= 5,
        instant: false,
        command: selected.hold || scheduled ? undefined : selected,
      };
      emitted = undefined;
      return;
    }
    const saved = decisionPlans?.context;
    const cached =
      decisionPlans &&
      saved &&
      saved.state === state &&
      decisionPlans.frame === state.frame &&
      decisionPlans.round === state.currentRound &&
      saved.data === data &&
      saved.side === side &&
      saved.actionable === actionable &&
      saved.advanceOptions === advanceOptions &&
      saved.v4 === v4 &&
      saved.defensePlanVersion === (defensePlanVersion ?? 2) &&
      decisionPlans.gate === myonDeliveryGate;
    using ctx = cached
      ? saved
      : prepare(state, side, data, scratch, actionable, advanceOptions, v4, defensePlanVersion);
    const row = cached ? decisionPlans.rows[macroId] : undefined;
    const hold = holdAllowed(ctx, macroId);
    const legal = hold
      ? bucket === 0
      : ctx.fighting &&
        !isHold(macroId) &&
        (row
          ? row.legal && row.accepted[bucket] >= 0
          : compile(ctx, macroId, myonDeliveryGate) && ctx.accepted[bucket] >= 0);
    if (!legal) {
      throw new RangeError(`Illegal macro ${MACRO_NAMES[macroId]} at delay ${delayBucket}`);
    }
    if (cached) decisionPlans.context = undefined;
    const steering = hold && isFlight(macroId);
    plan = {
      macro: macroId,
      delay: delayBucket,
      source: ctx.id,
      hold,
      steering,
      elapsed: 0,
      activeTicks: 0,
      committed: false,
      triggered: false,
      expected: 0,
      awaitAirAttack: hold && exactHold && isJumpStartup(ctx.id) && !airAttackOpen(ctx),
      startedPrefix: false,
      words: [],
      acceptAt: 0,
      card: null,
      handSize: ctx.handSize,
      dashStart: false,
      instant: false,
    };
    if (!hold) {
      const selected = row ?? ctx;
      const command = selected.replayPlan?.row[bucket];
      if (command && !command.hold) plan.command = command;
      plan.expected = selected.expected[bucket];
      plan.acceptAt = selected.accepted[bucket];
      plan.words = Array.from(
        selected.planWords.subarray(bucket * 5, bucket * 5 + selected.lengths[bucket]),
      );
      plan.card = macroId === 51 || (macroId === 52 && !v4) || macroId === 54 ? ctx.card : null;
      plan.dashStart = isDashAttack(macroId) && ctx.id <= 5;
      plan.instant = selected.instant;
    }
    emitted = undefined;
  }

  /** 按实际朝向和动作进度输出下一帧按键，临近触发时重新检查指令。 */
  function nextWord(state: BattleState) {
    sync(state);
    if (state === emitted?.state && state.frame === emitted.frame) return word;
    emitted = capture(state, side);
    const p = state.players[side],
      opp = state.players[1 - side];
    word = fallback(p, opp);
    if (!plan) return word;
    const macro = plan.macro;
    if (plan.hold) {
      if (macro === 2 || macro === 4) word = away(p, opp) | (macro === 4 ? DOWN : 0);
      else if (macro === 1)
        word =
          opp.positionX === p.positionX
            ? world(FORWARD, p.direction)
            : opp.positionX > p.positionX
              ? FORWARD
              : BACK;
      else if (macro === 11) word = world(FORWARD, p.direction);
      else if (macro === 3) word = DOWN;
      else if (macro === 53) word = actionable ? meaningfulCharge(p) : chargeButton(p);
      else if (plan.steering) word = world(D | FLY[macro - 13], p.direction);
      return word;
    }
    if (v4 && macro === 52) {
      if (!canPlanCardCycle(state, side)) {
        finish('card-unavailable');
        return word;
      }
      // Keep steering and charging while waiting for an unfrozen press edge.
      if (!GUARD(p.actionId)) word = p.prevWord & (15 | (p.actionId === 214 ? D : 0));
      word |= meaningfulCharge(p);
      if (canCycleCardNow(state, side)) {
        plan.triggered = true;
        word |= AB;
      }
      return word;
    }
    if (macro >= 25 && macro <= 27 && GROUND_TECH(p.actionId)) {
      plan.triggered = true;
      return (word = plan.command?.words.at(-1) ?? world(plan.words.at(-1)!, p.direction));
    }
    if (plan.command) {
      const { wait, waitWord, words } = plan.command;
      if (plan.elapsed < wait) return (word = waitWord ?? 0);
      const index = plan.elapsed - wait;
      plan.triggered = index === words.length - 1;
      return (word = words[index] ?? 0);
    }
    if (plan.instant) {
      plan.triggered = true;
      return (word = plan.words[0]);
    }
    const frozen = freeze(p, opp);
    // Count the planned delay only on dispatch ticks. During a freeze, prime a
    // motion at the tail of the freeze so the button lands on a live tick.
    const until = frozen + plan.acceptAt - plan.activeTicks;
    if (plan.dashStart) {
      if (frozen) return word;
      if (until > 1) return word;
      if (until === 1) return (word = world(plan.words[0], p.direction));
      if (p.actionId !== 200) {
        finish('dash-not-entered');
        return word;
      }
      plan.triggered = true;
      return (word = world(plan.words[1], p.direction));
    }
    if (until >= plan.words.length) return word;
    if (until < 0) {
      finish('window-closed');
      return word;
    }
    if (until === 0) {
      const facts = plannerMode === 'static' ? extractBattleFacts(state, side, data) : undefined;
      const reference = facts
        ? undefined
        : prepare(state, side, data, scratch, actionable, advanceOptions);
      const ctx = reference ?? prepareStatic(facts!, data, { v3, v4, v5, actionable });
      const target = targetAt(ctx, macro, 0);
      if (!target || (target !== plan.expected && !(macro === 28 || macro === 30))) {
        finish('window-closed');
        return word;
      }
      if (
        myonDeliveryGate &&
        ((macro >= 37 && macro <= 39) || macro === 49 || macro === 50) &&
        !(reference
          ? deliveryAllowed(reference, target, 0)
          : canDeliverMyon(data, ctx.freeze, target, 0, {
              present: !!facts!.youmu!.myon,
              busy: staticMyonBusy(facts!.youmu!.myon, facts!, data),
            }))
      ) {
        finish('myon-busy');
        return word;
      }
      if (!makeRecipe(ctx, macro, target, 0, 0)) {
        finish('command-expired');
        return word;
      }
      plan.expected = target;
      plan.triggered = true;
      // Xqi faces the opponent before resolving the air-tech direction.
      const facing = macro >= 25 && macro <= 26 && !ctx.ground ? ctx.front : p.direction;
      return (word = world(ctx.words[0], facing));
    } else plan.startedPrefix = true;
    word = world(plan.words[plan.words.length - 1 - until], p.direction);
    return word;
  }

  return {
    /** 先用当前帧结算旧计划，战斗中且已空闲时才需要检查下一决策。 */
    needsDecision(state: BattleState) {
      sync(state);
      return plan === null && state.matchState === fighting;
    },
    startMacro,
    nextWord,
    /** 将执行中、成功、中断或无效映射为契约中的结果编号。 */
    outcomeCode() {
      if (plan) return MACRO_OUTCOME.pending;
      const reason = outcome.interruptReason;
      if (reason === 'hitstun' || reason === 'guardstun' || reason === 'round-change')
        return MACRO_OUTCOME.interrupted;
      return outcome.committed ? MACRO_OUTCOME.completed : MACRO_OUTCOME.invalid;
    },
    /** 执行中返回当前宏和已过帧数，空闲时返回最近一次结算状态。 */
    status() {
      return plan
        ? {
            active: true,
            macroId: plan.macro,
            delayBucket: plan.delay,
            elapsedFrames: plan.elapsed,
            committed: plan.committed,
            interrupted: false,
            interruptReason: null,
          }
        : { ...outcome };
    },
    /** 只看上一次已经结束的宏，便于在新宏执行中读取旧结果。 */
    lastOutcome() {
      return { ...outcome };
    },
  };
}
