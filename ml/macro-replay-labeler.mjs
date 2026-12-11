// 链路 2｜inverse 从录像状态变化反推宏、延迟桶和持续帧数。tapeFor 按需推进并缓存当前回合的参考轨迹。
// 导出器以 reason 为空标记有效标签；取消上下文和所选宏是否有多个合法延迟桶由决策点掩码给出。
import { advance } from '../battle/engine.mjs';
import { Ha as fighting } from '../battle/game-rules.mjs';
import { toEgoWord } from './features.mjs';
import { DELAY_BUCKETS } from './macro-vocabulary.mjs';

const LOOKAHEAD = 80;
const FLY_WORDS = [6, 2, 10, 4, 8, 5, 1, 9];
const DASH_ATTACK = new Set([40, 41, 42]);
export function flightDirection(p) {
  const { horizontalAxis, verticalAxis } = p.inputData.keyInput;
  const x = Math.sign(horizontalAxis) * p.direction;
  return (x > 0 ? 8 : x < 0 ? 4 : 0) | (verticalAxis > 0 ? 2 : verticalAxis < 0 ? 1 : 0);
}

export function flightMacro(direction) {
  const i = FLY_WORDS.indexOf(direction);
  return i < 0 ? null : 13 + i;
}

function sameRealizedEvent(expected, actual) {
  return (
    actual &&
    expected.kind === actual.kind &&
    expected.id === actual.id &&
    expected.macro === actual.macro
  );
}

function sameHand(a, b) {
  return (
    a.cards.length === b.cards.length &&
    a.used.length === b.used.length &&
    a.used.every((id, i) => id === b.used[i]) &&
    a.cards.every((card, i) => card.id === b.cards[i].id && card.cost === b.cards[i].cost)
  );
}

function samePhysical(a, b) {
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

function sameCommit(before, after, reference, side, expected, actionable, options) {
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

export function tapeFor(state, replay, data, side, actionable, options) {
  const records = [{ state, event: null }];
  const round = state.currentRound;
  const end = (s) =>
    s.matchState !== fighting || s.inputIndex >= replay.frameCount || s.currentRound !== round;
  const input = [replay.player1.inputWords, replay.player2.inputWords];
  function get(index) {
    while (index >= records.length) {
      const prev = records.at(-1).state;
      if (end(prev)) return null;
      const i = prev.inputIndex;
      const next = advance(prev, input[0][i], input[1][i], data, {});
      const event = options.labelEvent(prev.players[side], next.players[side]);
      records.push({ state: next, event });
    }
    return records[index];
  }
  return { get, end, input, options, consume: (count) => records.splice(0, count) };
}

function holdChoices(state, side, ownWord) {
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

function tryCommand(tape, side, data, event, due, bucket, actionable) {
  const start = tape.get(0).state;
  const executor = tape.options.executor;
  const probe = executor({ ...tape.options, side, data, actionable });
  probe.startMacro(start, event.macro, DELAY_BUCKETS[bucket]);
  let exact = true;
  // The reference pass is cheap and rejects timing mismatches before cloning engine states.
  for (let i = 0; i < due; i++) {
    const state = tape.get(i).state;
    if (probe.needsDecision(state)) return 'timing';
    const word = probe.nextWord(state);
    if (word !== tape.input[side][state.inputIndex]) exact = false;
  }
  const reference = tape.get(due).state;
  probe.needsDecision(reference);
  const result = probe.status();
  if (result.active || !result.committed || result.interrupted)
    return result.interruptReason ?? 'timing';
  // 时序和提交已通过检查。输入逐字一致可直接接受，否则固定对手原输入，分支模拟并核对提交结果。
  if (exact) return null;

  const runner = executor({ ...tape.options, side, data, actionable });
  runner.startMacro(start, event.macro, DELAY_BUCKETS[bucket]);
  let branch = start,
    before = start;
  for (let i = 0; i < due; i++) {
    if (runner.needsDecision(branch) || tape.end(branch)) return 'branch-ended-early';
    const word = runner.nextWord(branch);
    const index = branch.inputIndex;
    const truth = tape.get(i).state;
    const opponent = tape.input[1 - side][index];
    before = branch;
    branch =
      branch === truth && word === tape.input[side][index]
        ? tape.get(i + 1).state
        : side === 0
          ? advance(branch, word, opponent, data, {})
          : advance(branch, opponent, word, data, {});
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

function tryHold(tape, side, data, macro, actionable) {
  const state = tape.get(0).state;
  const executor = tape.options.executor({ ...tape.options, side, data, actionable });
  executor.startMacro(state, macro);
  let branch = state,
    reason = null;
  // 按可操作时机标注时，遇到新指令、转向或物理状态分歧就截取已匹配前缀；首帧即分歧则保留失败原因。
  const stopAt = (i, why) => ({ dt: Math.max(1, i), reason: i ? null : why, split: i > 0 });
  for (let i = 0; ; i++) {
    const record = tape.get(i);
    const truth = record.state;
    if (i && (tape.end(truth) || executor.needsDecision(truth) || !executor.status().active))
      return { dt: i, reason };
    const word = executor.nextWord(truth);
    if (reason) continue;
    const next = tape.get(i + 1);
    if (next.event && !(next.event.macro === 11 && macro === 11)) {
      if (actionable) return stopAt(i, 'command-inside-hold');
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
      if (actionable) return stopAt(i, 'hold-direction-changed');
      reason = 'hold-direction-changed';
      continue;
    }
    const opponent = tape.input[1 - side][index];
    branch =
      side === 0
        ? advance(branch, word, opponent, data, {})
        : advance(branch, opponent, word, data, {});
    const self = branch.players[side],
      recorded = next.state.players[side];
    if (
      !samePhysical(self, recorded) ||
      !samePhysical(branch.players[1 - side], next.state.players[1 - side]) ||
      (self.actionId === 214 && flightDirection(self) !== flightDirection(recorded))
    ) {
      if (actionable) return stopAt(i, 'hold-effect-mismatch');
      reason = 'hold-effect-mismatch';
    }
  }
}

export function inverse(tape, side, data, masks, actionable) {
  const state = tape.get(0).state;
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
      if (event && DASH_ATTACK.has(event.macro) && masks.macroMask[event.macro]) {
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
          );
          if (!reason) return { macro, bucket, dt: candidate.due, reason: null, command: true };
          if (!commandReason || reason.startsWith('branch')) commandReason = reason;
        }
      }
    }
  }
  const human = tape.input[side][state.inputIndex];
  let fallback, firstHoldFailure;
  for (const macro of holdChoices(state, side, human)) {
    if (macro === null || !masks.macroMask[macro]) continue;
    const choice = tryHold(tape, side, data, macro, actionable);
    fallback ??= { ...choice, macro, bucket: 0, command: false };
    if (!choice.reason) return { ...choice, macro, bucket: 0, command: false };
    firstHoldFailure ??= choice.reason;
  }
  if (first && due <= fallback.dt) fallback.reason = commandReason ?? 'command-inside-hold';
  else fallback.reason = firstHoldFailure ?? 'unmatched-hold';
  if (first && due <= fallback.dt) fallback.missed = first;
  return fallback;
}

export function forcedSpan(tape, side, detectChoices) {
  for (let dt = 1; ; dt++) {
    const { state, event } = tape.get(dt);
    if (event)
      return dt === 1
        ? { dt, reason: 'event-masked', missed: event }
        : { dt: dt - 1, reason: 'forced-wait' };
    if (tape.end(state) || detectChoices(state, side)) return { dt, reason: 'forced-wait' };
  }
}
