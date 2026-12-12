import type { BattleState, BattleData, Side } from '../../../battle/types.ts';
// 链路五 · 在录像局面的副本上试跑脱压和反击动作，为教练指标判断当时是否存在机会。
import { fighting, stepper } from '../benchmarks/pressure-engine.ts';
const { cloneForecastFrame } = await import('../../../macro/timeline/generic.ts');

// The branch keeps the recorded opponent input at the engine's input index.
// Suppress the enclosing replay observer while stepping the independent copy.
interface Branch {
  copy: BattleState;
  p: import('../../../battle/types.ts').PlayerState;
  q: import('../../../battle/types.ts').PlayerState;
  events: import('../../../battle/types.ts').EngineEvent[];
  step(word: number): void;
}
function fork(
  state: BattleState,
  data: BattleData,
  replay: import('../../../battle/types.ts').ParsedReplay,
  side: Side,
  run: (branch: Branch) => boolean,
) {
  const oldTap = globalThis.pressureTap;
  globalThis.pressureTap = null;
  try {
    const copy = cloneForecastFrame(state),
      p = copy.players[side],
      q = copy.players[1 - side];
    const opponent = (side === 0 ? replay.player2 : replay.player1).inputWords;
    const events: Branch['events'] = [];
    const advance = stepper(copy, data, { event: (e) => events.push(e) });
    function step(word: number) {
      events.length = 0;
      const other = opponent[copy.inputIndex] ?? 0;
      advance(side === 0 ? word : other, side === 1 ? word : other);
    }
    return run({ copy, p, q, events, step });
  } finally {
    globalThis.pressureTap = oldTap;
  }
}

export function escapeBranch(
  kind: string,
  state: BattleState,
  data: BattleData,
  replay: import('../../../battle/types.ts').ParsedReplay,
  side: Side,
) {
  return fork(state, data, replay, side, ({ copy, p, events, step }) => {
    const forward = p.direction === 1 ? 8 : 4,
      old = p.actionId;
    // Preserve the current D edge and use a complete release/repress sequence.
    const words = kind === '2dd' ? [130, 2, 130] : kind === '28' ? [2, 1] : [0, 128 | forward];
    if (kind === '6D' && !(p.prevWord & 128)) words.shift();
    let previous = old;
    for (let t = 0; t < 8 && copy.matchState === fighting; t++) {
      const word = words[Math.min(t, words.length - 1)];
      step(word);
      if (
        kind === '2dd' &&
        events.some((e) => e.kind === 'borderEscape' && e.side === side) &&
        p.actionId === 220 &&
        p.inputData.keyInput.horizontalAxis === 0
      )
        return true;
      if (
        previous !== p.actionId &&
        ((kind === '28' && p.actionId >= 208 && p.actionId <= 212) ||
          (kind === '6D' && [200, 202, 214].includes(p.actionId)))
      )
        return true;
      if (events.some((e) => e.kind === 'comboHit' && e.side !== side && e.amount > 0)) break;
      previous = p.actionId;
    }
    return false;
  });
}

// 反击归因排除分支开始前已存在的攻击对象，避免把残留弹幕当作新出招的收益。
export function punishBranch(
  state: BattleState,
  data: BattleData,
  replay: import('../../../battle/types.ts').ParsedReplay,
  side: Side,
  remaining: number,
) {
  const p = state.players[side],
    forward = p.direction === 1 ? 8 : 4,
    back = p.direction === 1 ? 4 : 8;
  const buttons = [16, 16 | back, 18, 16 | forward, 64 | forward, 'dashA'] as const;
  return buttons.some((button) =>
    fork(state, data, replay, side, ({ copy, p, q, events, step }) => {
      const target = q.actionId,
        own = p.actionId;
      const oldObjects = new Set(copy.objectManagers[side].order);
      let started = false;
      for (
        let t = 0;
        t < Math.min(remaining + 1, 90) && copy.matchState === fighting && q.actionId === target;
        t++
      ) {
        const word =
          button === 'dashA'
            ? t < 5
              ? 128 | forward
              : forward | (t % 2 ? 16 : 0)
            : t % 2 === 0
              ? button
              : 0;
        step(word);
        started ||= p.actionId >= 300 && (p.actionId !== own || p.currentFrame === 0);
        if (
          started &&
          events.some((e) => e.side === side && e.kind === 'hit' && e.actionId === target) &&
          events.some(
            (e) =>
              e.side === side &&
              e.kind === 'comboHit' &&
              e.amount > 0 &&
              (e.object ? !oldObjects.has(e.object.handle) : p.actionId === e.actionId),
          )
        )
          return true;
      }
      return false;
    }),
  );
}
