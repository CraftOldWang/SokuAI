/**
 * 【macro/ 宏动作层】用实际输入和仿真分支反推回放里的宏动作。
 * 角色适配器提供事件识别和执行器，标注器核对时机、动作及手牌结果。
 */

import type { BattleState, BattleData, PlayerState, Side, PlayerHand } from '../../battle/types.ts';
import type { MacroExecutor, MacroMasks } from '../../contracts/index.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { advance, cloneForecastFrame } from '../../battle/forecast/index.ts';
import { advanceWithEvents, type BattleEvent } from '../../battle/events.ts';
import { hitHistory } from '../../battle/queries/index.ts';
import { toEgoWord } from '../../battle/queries/input.ts';
import { DELAY_BUCKETS, isAttackMacro, isBasicHold, holdNeedsNextFrame } from '../vocabulary.ts';

// Use the full forecast fork (including effects and weather), with normal engine inputs.
const replayAdvance: typeof advance = (state, p1, p2, data, options) =>
  advance(state, p1, p2, data, { ...options, cloneFrame: cloneForecastFrame });

const fighting = MATCH_PHASE.FIGHTING;
type InputStream = { inputWords: ArrayLike<number> };
/** 双方按帧排列的原始按键流，frameCount 限定可读取范围。 */
export interface ReplayInputs {
  frameCount: number;
  player1: InputStream;
  player2: InputStream;
}
/** 记录实际动作编号和事件类别，macro 为 null 时保留未匹配的事件。 */
export interface ReplayEvent {
  macro: number | null;
  id: number;
  kind: string;
}
/** 注入角色对应的执行器和事件分类器，复用同一套回放匹配流程。 */
export interface LabelOptions {
  basicHoldCadence?: number;
  plannerMode?: 'static' | 'forecast';
  executor: (options: { side: Side; data: BattleData; actionable: boolean }) => MacroExecutor;
  labelEvent: (before: PlayerState, after: PlayerState) => ReplayEvent | null;
}
type Tape = ReturnType<typeof tapeFor>;
type Sample = {
  macro: number;
  bucket: number;
  dt: number;
  reason: string | null;
  command: boolean;
  split?: boolean;
  missed?: ReplayEvent;
};

/** 用线上执行器沿原始回放帧推进，统计已标注的攻击是否被上一个宏占用。 */
export function createReplayReachability(executor: MacroExecutor) {
  const counts = { attacks: 0, missed: 0, afterBasic: 0, missedAfterBasic: 0 };
  let previousBasic = false;
  return {
    counts,
    inspect(
      tape: Tape,
      label: Pick<Sample, 'macro' | 'bucket' | 'dt' | 'reason'>,
      plans?: MacroMasks['plans'],
    ) {
      const state = tape.get(0)!.state;
      const ready = executor.needsDecision(state);
      const valid = label.reason === null;
      if (valid && isAttackMacro(label.macro)) {
        counts.attacks++;
        if (!ready) counts.missed++;
        if (previousBasic) {
          counts.afterBasic++;
          if (!ready) counts.missedAfterBasic++;
        }
      }
      if (valid && ready)
        executor.startMacro(state, label.macro, DELAY_BUCKETS[label.bucket], plans);
      previousBasic = valid && isBasicHold(label.macro);
      for (let i = 0; i < label.dt && executor.status().active; i++) {
        const frame = tape.get(i)!.state;
        if (executor.needsDecision(frame)) break;
        executor.nextWord(frame);
      }
    },
  };
}
function position(tape: Tape) {
  const state = tape.get(0)!.state;
  if (!Number.isSafeInteger(state.currentRound) || !Number.isSafeInteger(state.frame))
    throw Error('Invalid replay coordinates');
  return { roundIndex: state.currentRound, frameIndex: state.frame };
}
const LOOKAHEAD = 80;
const FLY_WORDS = [6, 2, 10, 4, 8, 5, 1, 9];
const DASH_ATTACK = new Set([40, 41, 42]);
/** 将飞行中的水平输入按朝向转为前后，组合垂直轴得到相对方向位。 */
export function flightDirection(p: PlayerState) {
  const { horizontalAxis, verticalAxis } = p.inputData.keyInput;
  const x = Math.sign(horizontalAxis) * p.direction;
  return (x > 0 ? 8 : x < 0 ? 4 : 0) | (verticalAxis > 0 ? 2 : verticalAxis < 0 ? 1 : 0);
}

/** 将相对飞行方向映射为宏编号，无匹配方向时返回 null。 */
export function flightMacro(direction: number) {
  const i = FLY_WORDS.indexOf(direction);
  return i < 0 ? null : 13 + i;
}

function sameRealizedEvent(expected: ReplayEvent, actual: ReplayEvent | null) {
  return (
    actual &&
    expected.kind === actual.kind &&
    expected.id === actual.id &&
    expected.macro === actual.macro
  );
}

function sameHand(a: PlayerHand, b: PlayerHand) {
  return (
    a.cards.length === b.cards.length &&
    a.used.length === b.used.length &&
    a.used.every((id, i) => id === b.used[i]) &&
    a.cards.every((card, i) => card.id === b.cards[i].id && card.cost === b.cards[i].cost)
  );
}

function samePhysical(a: PlayerState, b: PlayerState) {
  return (
    a.actionId === b.actionId &&
    a.sequenceId === b.sequenceId &&
    a.poseId === b.poseId &&
    a.poseFrame === b.poseFrame &&
    a.currentFrame === b.currentFrame &&
    a.hp === b.hp &&
    a.positionX === b.positionX &&
    a.positionY === b.positionY &&
    a.speedX === b.speedX &&
    a.speedY === b.speedY &&
    a.direction === b.direction &&
    a.spirit === b.spirit &&
    a.maxSpirit === b.maxSpirit &&
    a.airDashCount === b.airDashCount &&
    a.collisionType === b.collisionType &&
    a.hitstop === b.hitstop &&
    a.mem[2036] === b.mem[2036] &&
    a.mem[2108] === b.mem[2108] &&
    sameHand(a.hand, b.hand)
  );
}

function sameCommit(
  before: BattleState,
  after: BattleState,
  reference: BattleState,
  side: Side,
  expected: ReplayEvent,
  actionable: boolean,
  options: LabelOptions,
) {
  const p = after.players[side],
    truth = reference.players[side];
  const opp = after.players[1 - side],
    target = reference.players[1 - side];
  const event = options.labelEvent(before.players[side], p);
  return (
    sameRealizedEvent(expected, event) &&
    p.sequenceId === truth.sequenceId &&
    p.poseId === truth.poseId &&
    p.poseFrame === truth.poseFrame &&
    p.direction === truth.direction &&
    p.hp === truth.hp &&
    p.spirit === truth.spirit &&
    p.maxSpirit === truth.maxSpirit &&
    p.airDashCount === truth.airDashCount &&
    sameHand(p.hand, truth.hand) &&
    opp.hp === target.hp &&
    opp.actionId === target.actionId
  );
}

/** 按需向前重演并缓存帧，consume 可丢弃已标注的前缀。 */
export function tapeFor(
  state: BattleState,
  replay: ReplayInputs,
  data: BattleData,
  side: Side,
  actionable: boolean,
  options: LabelOptions,
) {
  const records: {
    state: BattleState;
    event: ReplayEvent | null;
    events: readonly BattleEvent[];
  }[] = [{ state, event: null, events: [] }];
  let history = hitHistory(state);
  const round = state.currentRound;
  const end = (s: BattleState) =>
    s.matchState !== fighting || s.inputIndex >= replay.frameCount || s.currentRound !== round;
  const input = [replay.player1.inputWords, replay.player2.inputWords];
  function get(index: number) {
    while (index >= records.length) {
      const prev = records.at(-1)!.state;
      if (end(prev)) return null;
      const i = prev.inputIndex;
      const { state: next, events } = advanceWithEvents(
        replayAdvance,
        prev,
        input[0][i],
        input[1][i],
        data,
      );
      const event = options.labelEvent(prev.players[side], next.players[side]);
      records.push({ state: next, event, events });
    }
    return records[index];
  }
  // get() 可以前瞻。只有游标走过的真实输入才能改变观测，包括宏内部的强制帧。
  function consume(count: number, observe?: (state: BattleState, hits: typeof history) => void) {
    if (!Number.isSafeInteger(count) || count < 0 || !get(count))
      throw RangeError('Invalid replay span');
    for (let i = 1; i <= count; i++) {
      const { state, events } = records[i];
      history = hitHistory(state, history, events);
      observe?.(state, history);
    }
    records.splice(0, count);
  }
  return {
    get,
    end,
    input,
    options,
    consume,
    get hitHistory() {
      return history;
    },
  };
}

function holdChoices(state: BattleState, side: Side, ownWord: number) {
  const p = state.players[side],
    opponent = state.players[1 - side];
  const relative = toEgoWord(ownWord, p.direction);
  const dir = relative & 15;
  const choices = [];
  if (p.actionId === 214 && p.sequenceId < 5 && ownWord & 128) choices.push(flightMacro(dir));
  if (p.actionId === 200 && dir & 8) choices.push(11);
  if (ownWord & p.prevWord & 112) choices.push(53);
  const away =
    opponent.positionX < p.positionX
      ? 8
      : opponent.positionX > p.positionX
        ? 4
        : p.direction > 0
          ? 4
          : 8;
  if ((ownWord & 12) === away) choices.push(ownWord & 2 ? 4 : 2);
  else if (dir & 2) choices.push(3);
  else if (dir & 8) choices.push(1);
  choices.push(0);
  return choices;
}

function tryCommand(
  tape: Tape,
  side: Side,
  data: BattleData,
  event: ReplayEvent,
  due: number,
  bucket: number,
  actionable: boolean,
  plans?: MacroMasks['plans'],
) {
  const start = tape.get(0)!.state;
  const executor = tape.options.executor;
  const probe = executor({ ...tape.options, side, data, actionable });
  probe.startMacro(start, event.macro!, DELAY_BUCKETS[bucket], plans);
  let exact = true;
  // The reference pass is cheap and rejects timing mismatches before cloning engine states.
  for (let i = 0; i < due; i++) {
    const state = tape.get(i)!.state;
    if (probe.needsDecision(state)) return 'timing';
    const word = probe.nextWord(state);
    if (word !== tape.input[side][state.inputIndex]) exact = false;
  }
  const reference = tape.get(due)!.state;
  probe.needsDecision(reference);
  const result = probe.status();
  if (result.active || !result.committed || result.interrupted)
    return result.interruptReason ?? 'timing';
  // 时序和提交已通过检查。输入逐字一致可直接接受，否则固定对手原输入，分支模拟并核对提交结果。
  if (exact) return null;

  const runner = executor({ ...tape.options, side, data, actionable });
  runner.startMacro(start, event.macro!, DELAY_BUCKETS[bucket], plans);
  let branch = start,
    before = start;
  for (let i = 0; i < due; i++) {
    if (runner.needsDecision(branch) || tape.end(branch)) return 'branch-ended-early';
    const word = runner.nextWord(branch);
    const index = branch.inputIndex;
    const truth = tape.get(i)!.state;
    const opponent = tape.input[1 - side][index];
    before = branch;
    branch =
      branch === truth && word === tape.input[side][index]
        ? tape.get(i + 1)!.state
        : side === 0
          ? replayAdvance(branch, word, opponent, data, {})
          : replayAdvance(branch, opponent, word, data, {});
  }
  runner.needsDecision(branch);
  const verified = runner.status();
  return !verified.active &&
    verified.committed &&
    !verified.interrupted &&
    sameCommit(before, branch, reference, side, event, actionable, tape.options)
    ? null
    : 'branch-event-mismatch';
}

function tryHold(
  tape: Tape,
  side: Side,
  data: BattleData,
  macro: number,
  actionable: boolean,
  plans?: MacroMasks['plans'],
) {
  const state = tape.get(0)!.state;
  const executor = tape.options.executor({ ...tape.options, side, data, actionable });
  executor.startMacro(state, macro, 0, plans);
  let branch = state,
    reason = null;
  // 按可操作时机标注时，遇到新指令、转向或物理状态分歧就截取已匹配前缀；首帧即分歧则保留失败原因。
  // A multi-tick basic hold cannot release early on a human input change.
  // Keep the executor's full span and mark divergent runs unsupervised.
  const canSplit =
    actionable && !(holdNeedsNextFrame(macro) && (tape.options.basicHoldCadence ?? 1) > 1);
  const stopAt = (i: number, why: string) => ({
    dt: Math.max(1, i),
    reason: i ? null : why,
    split: i > 0,
  });
  for (let i = 0; ; i++) {
    const record = tape.get(i);
    const truth = record!.state;
    if (i && (tape.end(truth) || executor.needsDecision(truth) || !executor.status().active))
      return { dt: i, reason };
    const word = executor.nextWord(truth);
    if (reason) continue;
    const next = tape.get(i + 1)!;
    if (next.event && !(next.event.macro === 11 && macro === 11)) {
      if (canSplit) return stopAt(i, 'command-inside-hold');
      reason = 'command-inside-hold';
      continue;
    }
    const index = truth.inputIndex;
    if (branch === truth && tape.input[side][index] === word) {
      branch = next.state;
      continue;
    }
    // Steering/guard are intentions in their own right even if hitstop hides their effect.
    const human = tape.input[side][index];
    if (
      (macro >= 13 && macro <= 20 && (word & 143) !== (human & 143)) ||
      ((macro === 2 || macro === 4) && (word & 14) !== (human & 14))
    ) {
      if (canSplit) return stopAt(i, 'hold-direction-changed');
      reason = 'hold-direction-changed';
      continue;
    }
    const opponent = tape.input[1 - side][index];
    branch =
      side === 0
        ? replayAdvance(branch, word, opponent, data, {})
        : replayAdvance(branch, opponent, word, data, {});
    const self = branch.players[side],
      recorded = next.state.players[side];
    if (
      !samePhysical(self, recorded) ||
      !samePhysical(branch.players[1 - side], next.state.players[1 - side]) ||
      (self.actionId === 214 && flightDirection(self) !== flightDirection(recorded))
    ) {
      if (canSplit) return stopAt(i, 'hold-effect-mismatch');
      reason = 'hold-effect-mismatch';
    }
  }
}

function matchDecision(
  tape: Tape,
  side: Side,
  data: BattleData,
  masks: MacroMasks,
  actionable: boolean,
) {
  const state = tape.get(0)!.state;
  const plans = tape.options.plannerMode === 'static' ? masks.plans : undefined;
  let first = null,
    due = 0,
    dash = null,
    commandReason = null;
  // 最多前瞻 80 步，先试事件对应宏的合法延迟桶；冲刺起手后短暂继续观察，以识别冲刺攻击。
  for (let i = 1; i <= LOOKAHEAD; i++) {
    const record = tape.get(i);
    if (!record) break;
    const event = record.event;
    if (event && !first) {
      first = event;
      due = i;
    }
    if (first && (first.macro !== 11 || (event && event !== first) || i >= due + 6)) {
      if (
        event &&
        event.macro !== null &&
        DASH_ATTACK.has(event.macro) &&
        masks.macroMask[event.macro]
      ) {
        dash = { event: first, due };
        first = event;
        due = i;
      }
      break;
    }
    if (
      tape.end(record.state) ||
      record.state.players[side].hp !== state.players[side].hp ||
      (!first &&
        record.state.players[side].actionId >= 150 &&
        record.state.players[side].actionId <= 166 &&
        !(state.players[side].actionId >= 150 && state.players[side].actionId <= 166))
    )
      break;
  }
  if (first) {
    for (const candidate of actionable && dash
      ? [{ event: first, due }, dash]
      : [{ event: first, due }]) {
      const macro = candidate.event.macro;
      if (macro === null) commandReason ??= 'unmapped-event';
      else if (!masks.macroMask[macro]) commandReason ??= 'event-masked';
      else {
        for (let bucket = 0; bucket < DELAY_BUCKETS.length; bucket++) {
          if (!(masks.delayMask[macro] & (1 << bucket))) continue;
          const reason = tryCommand(
            tape,
            side,
            data,
            candidate.event,
            candidate.due,
            bucket,
            actionable,
            plans,
          );
          if (!reason) return { macro, bucket, dt: candidate.due, reason: null, command: true };
          if (!commandReason || reason.startsWith('branch')) commandReason = reason;
        }
      }
    }
  }
  const human = tape.input[side][state.inputIndex];
  let fallback: Sample | undefined, firstHoldFailure;
  for (const macro of holdChoices(state, side, human)) {
    if (macro === null || !masks.macroMask[macro]) continue;
    const choice = tryHold(tape, side, data, macro, actionable, plans);
    fallback ??= { ...choice, macro, bucket: 0, command: false };
    if (!choice.reason) return { ...choice, macro, bucket: 0, command: false };
    firstHoldFailure ??= choice.reason;
  }
  if (!fallback) throw Error('Missing legal hold in macro masks');
  if (first && due <= fallback.dt) fallback.reason = commandReason ?? 'command-inside-hold';
  else fallback.reason = firstHoldFailure ?? 'unmatched-hold';
  if (first && due <= fallback.dt) fallback.missed = first;
  return fallback;
}

function matchForcedSpan(
  tape: Tape,
  side: Side,
  detectChoices: (state: BattleState, side: Side) => boolean,
) {
  for (let dt = 1; ; dt++) {
    const { state, event } = tape.get(dt)!;
    if (event)
      return dt === 1
        ? { dt, reason: 'event-masked', missed: event }
        : { dt: dt - 1, reason: 'forced-wait' };
    if (tape.end(state) || detectChoices(state, side)) return { dt, reason: 'forced-wait' };
  }
}

/** 从当前回放位置尝试合法宏及延迟桶，返回匹配结果与帧坐标。 */
export function inverse(
  tape: Tape,
  side: Side,
  data: BattleData,
  masks: MacroMasks,
  actionable: boolean,
) {
  return { ...position(tape), ...matchDecision(tape, side, data, masks, actionable) };
}
/** 沿回放查找下一次可选择的时机，标记中间由游戏强制推进的跨度。 */
export function forcedSpan(
  tape: Tape,
  side: Side,
  detectChoices: (state: BattleState, side: Side) => boolean,
) {
  return { ...position(tape), ...matchForcedSpan(tape, side, detectChoices) };
}
