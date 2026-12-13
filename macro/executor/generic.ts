/**
 * 【macro/ 宏动作层】把通用规划器选出的宏展开为逐帧输入。
 * 控制器提交宏与延迟，执行器按实战反馈核对动作是否生效。
 */

import type { BattleState, Side } from '../../battle/types.ts';
import type {
  MacroExecutor,
  MacroPlan,
  MacroPlanTable,
  MacroState,
  DelayBucket,
} from '../../contracts/index.ts';
import { downed, inRange, character } from '../mechanics/generic.ts';
import { getTimeStopFrames } from '../../battle/queries/index.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import {
  MACRO_NAMES,
  DELAY_BUCKETS,
  MACRO_OUTCOME,
  DEFAULT_HOLD_CADENCE,
  BASIC_HOLD_CADENCE,
  holdNeedsNextFrame,
} from '../vocabulary.ts';
import {
  type GenericOptions,
  entered,
  receipt,
  holdWord,
  framePlans,
  plansFor,
} from '../planner/generic.ts';

// Keep only values read by entered/receipt; the underlying engine state may be reused.
function capture(state: BattleState, side: Side) {
  const p = state.players[side];
  return {
    state,
    frame: state.frame,
    currentRound: state.currentRound,
    actionId: p.actionId,
    sequenceId: p.sequenceId,
    currentFrame: p.currentFrame,
    poseFrame: p.poseFrame,
    poseCancellable: p.poseCancellable,
    direction: p.direction,
    hand: {
      cards: p.hand.cards.length ? [{ id: p.hand.cards[0].id }] : [],
      used: { length: p.hand.used.length },
    },
    inputData: { keyInput: { changeCard: p.inputData.keyInput.changeCard } },
    mem: { 2108: p.mem[2108] },
  };
}

const fighting = MATCH_PHASE.FIGHTING;
interface GenericMacroExecutor extends MacroExecutor {
  startMacro(
    state: BattleState,
    macroId: number,
    delay?: DelayBucket,
    plans?: MacroPlanTable,
  ): void;
}

/** 按席位区分基础动作和其他持续动作的决策间隔，指令到期核对结果。 */
export function createGenericMacroExecutor(
  options: GenericOptions & {
    side: Side;
    holdCadence?: number;
    basicHoldCadence?: number;
    plannerMode?: 'forecast' | 'static';
    onOutcome?: (state: BattleState, result: MacroState) => void;
  },
): GenericMacroExecutor {
  const {
    side,
    holdCadence = DEFAULT_HOLD_CADENCE,
    basicHoldCadence = BASIC_HOLD_CADENCE,
  } = options;
  if (
    ![0, 1].includes(side) ||
    ![holdCadence, basicHoldCadence].every((n) => Number.isInteger(n) && n >= 1)
  )
    throw RangeError('Invalid macro executor options');
  let active: {
      m: number;
      delay: DelayBucket;
      plan: MacroPlan;
      staticPlan: boolean;
      extraWait: number;
      initialFreeze: number;
    } | null = null,
    previous: ReturnType<typeof capture> | null = null,
    elapsed = 0,
    last: MacroState = { active: false, committed: false, interrupted: false, elapsedFrames: 0 };
  function observe(state: BattleState) {
    if (!active || !previous || (state === previous.state && state.frame === previous.frame))
      return;
    const old = previous,
      p = state.players[side],
      { m, plan } = active;
    elapsed++;
    let reason = null,
      done = false;
    if (previous.currentRound !== state.currentRound) reason = 'round-change';
    else if (plan.hold)
      done =
        elapsed >= (holdNeedsNextFrame(m) ? basicHoldCadence : holdCadence) ||
        entered(old, p) ||
        old.poseCancellable !== p.poseCancellable;
    // 到预计完成帧，再从实战前后状态核对动作或换牌是否生效；据此记录完成或 command-rejected。
    else if (elapsed >= plan.elapsed + active.extraWait) {
      // A dive may reach the floor on the last command tick. Contact stops
      // displacement on impact, then the landing sequence starts one tick later.
      if (
        active.staticPlan &&
        elapsed < 180 &&
        p.characterId === 6 &&
        (m === 49 || m === 50) &&
        p.actionId === plan.expected &&
        p.sequenceId === 4 &&
        (p.hitstop > 0 || (p.positionY <= 0 && p.speedY < 0))
      ) {
        active.extraWait++;
        previous = null;
        return;
      }
      done = receipt(m, old, p, plan.ids) && (m === 52 || p.actionId === plan.expected);
      if (!done) reason = 'command-rejected';
    } else if (
      entered(old, p) &&
      ((inRange(p.actionId, 50, 166) && !downed(p.actionId)) || p.direction !== old.direction)
    )
      reason = 'interrupted';
    if (done || reason) {
      last = {
        active: false,
        macroId: m,
        delayBucket: active.delay,
        elapsedFrames: elapsed,
        committed: done,
        interrupted: !!reason,
        interruptReason: reason,
      };
      active = null;
      options.onOutcome?.(state, last);
    }
    previous = null;
  }
  return {
    /** 用延迟帧数查找当前合法方案，已有宏在执行或对应桶无解时抛错。 */
    startMacro(state, m, delay: DelayBucket = 0, plans) {
      observe(state);
      character(state.players[side], options.charId);
      let row = plans?.[m];
      if (!plans && options.plannerMode !== 'static') {
        const { sides, accepted } = framePlans(state, options.data);
        const selected = accepted[side];
        row =
          selected?.m === m
            ? selected.row
            : (sides[side] ?? plansFor(state, side, options)).rows[m];
      }
      const plan = row?.[DELAY_BUCKETS.indexOf(delay)];
      if (active || !plan)
        throw RangeError('Illegal generic macro ' + MACRO_NAMES[m] + ' at ' + delay);
      const hitstop = state.players[side].hitstop;
      const stop = plans ? getTimeStopFrames(state.players[1 - side]) : 0;
      active = {
        plan,
        m,
        delay,
        staticPlan: !!plans,
        extraWait: 0,
        initialFreeze: hitstop + stop - Number(hitstop > 0 && stop > 0),
      };
      elapsed = 0;
      previous = null;
    },
    /** 先用当前帧结算旧计划，战斗中且已空闲时才需要检查下一决策。 */
    needsDecision(state) {
      observe(state);
      return !active && state.matchState === fighting;
    },
    /** 等待期间按计划保持方向，等待结束后依次送出指令按键。 */
    nextWord(state) {
      observe(state);
      if (!active) return 0;
      previous = capture(state, side);
      const { plan, m } = active;
      if (plan.hold) return holdWord(m, state.players[side], state.players[1 - side]);
      // Delay buckets count active ticks. Include new hitstop during the wait
      // without counting the initial freeze already built into the plan twice.
      if (
        active.staticPlan &&
        plan.wait &&
        elapsed >= active.initialFreeze &&
        (elapsed <= plan.wait + active.extraWait ||
          ((m === 49 || m === 50) && state.players[side].sequenceId === 4)) &&
        elapsed < 180 &&
        (state.players[side].hitstop > 0 || getTimeStopFrames(state.players[1 - side]) > 0)
      )
        active.extraWait++;
      const index = elapsed - plan.wait - active.extraWait;
      return index < 0 ? (plan.waitWord ?? 0) : plan.words[Math.min(index, plan.words.length - 1)];
    },
    /** 执行中返回当前宏和已过帧数，空闲时返回最近一次结算状态。 */
    status() {
      return active
        ? {
            active: true,
            macroId: active.m,
            delayBucket: active.delay,
            elapsedFrames: elapsed,
            committed: false,
          }
        : last;
    },
    /** 只看上一次已经结束的宏，便于在新宏执行中读取旧结果。 */
    lastOutcome() {
      return last;
    },
    /** 将执行中、成功、中断或无效映射为契约中的结果编号。 */
    outcomeCode() {
      if (active) return MACRO_OUTCOME.pending;
      if (last.interruptReason === 'round-change') return MACRO_OUTCOME.interrupted;
      return last.committed ? MACRO_OUTCOME.completed : MACRO_OUTCOME.invalid;
    },
  };
}
