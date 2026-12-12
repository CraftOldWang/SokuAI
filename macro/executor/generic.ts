import type { BattleState, Side } from '../../battle/types.ts';
import type { MacroExecutor, MacroPlan, MacroState, DelayBucket } from '../../contracts/index.ts';
import { downed, inRange, character } from '../mechanics/generic.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { MACRO_NAMES, DELAY_BUCKETS, MACRO_OUTCOME, DEFAULT_HOLD_CADENCE } from '../vocabulary.ts';
import {
  type GenericOptions,
  entered,
  receipt,
  holdWord,
  framePlans,
  plansFor,
} from '../planner/generic.ts';

const fighting = MATCH_PHASE.FIGHTING;
export function createGenericMacroExecutor(
  options: GenericOptions & { side: Side; holdCadence?: number },
): MacroExecutor {
  const { side, holdCadence = DEFAULT_HOLD_CADENCE } = options;
  if (![0, 1].includes(side) || !Number.isInteger(holdCadence) || holdCadence < 1)
    throw RangeError('Invalid macro executor options');
  let active: { m: number; delay: DelayBucket; plan: MacroPlan } | null = null,
    previous: BattleState | null = null,
    elapsed = 0,
    last: MacroState = { active: false, committed: false, interrupted: false, elapsedFrames: 0 };
  function observe(state: BattleState) {
    if (!active || !previous || state === previous) return;
    const old = previous.players[side],
      p = state.players[side],
      { m, plan } = active;
    elapsed++;
    let reason = null,
      done = false;
    if (previous.currentRound !== state.currentRound) reason = 'round-change';
    else if (plan.hold)
      done = elapsed >= holdCadence || entered(old, p) || old.poseCancellable !== p.poseCancellable;
    // 到预计完成帧，再从实战前后状态核对动作或换牌是否生效；据此记录完成或 command-rejected。
    else if (elapsed >= plan.elapsed) {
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
    }
    previous = null;
  }
  return {
    startMacro(state, m, delay: DelayBucket = 0) {
      observe(state);
      character(state.players[side], options.charId);
      const accepted = framePlans(state, options.data).accepted[side];
      const row = accepted?.m === m ? accepted.row : plansFor(state, side, options).rows[m];
      const plan = row?.[DELAY_BUCKETS.indexOf(delay)];
      if (active || !plan)
        throw RangeError('Illegal generic macro ' + MACRO_NAMES[m] + ' at ' + delay);
      active = { plan, m, delay };
      elapsed = 0;
      previous = null;
    },
    needsDecision(state) {
      observe(state);
      return !active && state.matchState === fighting;
    },
    nextWord(state) {
      observe(state);
      if (!active) return 0;
      previous = state;
      const { plan, m } = active;
      if (plan.hold) return holdWord(m, state.players[side], state.players[1 - side]);
      return elapsed < plan.wait
        ? (plan.waitWord ?? 0)
        : plan.words[Math.min(elapsed - plan.wait, plan.words.length - 1)];
    },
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
    lastOutcome() {
      return last;
    },
    outcomeCode() {
      if (active) return MACRO_OUTCOME.pending;
      if (last.interruptReason === 'round-change') return MACRO_OUTCOME.interrupted;
      return last.committed ? MACRO_OUTCOME.completed : MACRO_OUTCOME.invalid;
    },
  };
}
