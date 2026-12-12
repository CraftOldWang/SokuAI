/**
 * 【ml/analyzers/ 对局分析层】从同一回放帧试走不同防守或抢招输入。
 * 复制战局与回放观察器，让各分支独立记录出招和接触时机。
 */

import type { PlayerState, BattleData, BattleState, Side } from '../../battle/types.ts';
import { moveSequences } from '../../battle/queries/index.ts';
import { observer, stepper, live, fighting } from './replay.ts';
/** 按双方站位选择后方向，供防御分支持续按住。 */
export const away = (p: PlayerState, q: PlayerState) =>
  p.positionX > q.positionX ? 8 : p.positionX < q.positionX ? 4 : p.direction === 1 ? 4 : 8;
/** 按本方朝向把相对按键换回屏幕左右。 */
export const world = (word: number, p: PlayerState) =>
  p.direction === 1 ? word : (word & ~12) | ((word & 4) << 1) | ((word & 8) >> 1);
/** 按住远离对手的方向，low 开启时追加下方向。 */
export const hold = (p: PlayerState, q: PlayerState, low: boolean) => away(p, q) | (low ? 2 : 0);
/** 复制分支仍需的观察历史，物件来源只保留当前仍存活的句柄。 */
export function forkObserver(
  base: ReturnType<typeof observer>,
  data: BattleData,
  state: BattleState,
) {
  const obs = observer(data);
  base.sides.forEach((s, i) => {
    const sources = new Map([...s.sources].filter(([h]) => live(state, i, h)));
    Object.assign(
      obs.sides[i],
      structuredClone({
        current: s.current,
        command: s.command,
        lastWrite: s.lastWrite,
        sources,
        first: s.first,
        dispatches: s.dispatches,
        follower: s.follower,
      }),
    );
  });
  return obs;
}
/** 从种子局面深复制一条分支，推进时按攻击方席位排列双方输入。 */
export function makeBranch(seed: BattleState, data: BattleData, base: ReturnType<typeof observer>) {
  const state = structuredClone(seed),
    obs = forkObserver(base, data, state),
    step = stepper(state, data, obs.stats);
  return {
    state,
    obs,
    step: (side: Side, attack: number, defend: number) => {
      globalThis.pressureTap = obs.tap;
      obs.setState(state);
      step(side === 0 ? attack : defend, side === 0 ? defend : attack);
      obs.finalizeFrame(state);
    },
  };
}
/** 把 5A、4A 等记号中的方向转换为当前站位下的屏幕方向位。 */
export function jabDirection(input: string, p: PlayerState, q: PlayerState) {
  const back = away(p, q),
    forward = back === 8 ? 4 : 8;
  const directions: Record<string, number> = {
    '5A': 0,
    '4A': back,
    '2A': 2,
    '6A': forward,
    '3A': forward | 2,
  };
  return directions[input];
}
// Probe the specified jab inputs with this character, spacing and input history. Pick the earliest live attack box.
/** 在当前间距和输入历史下试招，选出最早出现攻击框的候选并保留试验记录。 */
export function chooseJab(
  seed: BattleState,
  data: BattleData,
  base: ReturnType<typeof observer>,
  s: Record<string, any>,
  inputs = ['5A', '4A'],
) {
  const trials = [];
  for (const input of inputs) {
    const back = input === '4A';
    const { state, obs, step } = makeBranch(seed, data, base);
    let active = null,
      action = null,
      start = null;
    for (let i = 0; i < 95 && state.matchState === fighting; i++) {
      const p = state.players[1 - s.side],
        y = state.players[s.side];
      step(s.side, 0, jabDirection(input, p, y) | (i % 2 === 0 ? 16 : 0));
      const a = obs.sides[1 - s.side].actions.find((x) => x.id >= 300 && x.id < 400);
      if (!a || p.actionId !== a.id) continue;
      start = a.f;
      action = a.id;
      if (
        moveSequences(data, p.characterId, p.actionId)?.[p.sequenceId]?.poses[
          p.framePoseId ?? p.poseId
        ]?.hitBoxes?.length
      ) {
        active = state.frame;
        break;
      }
    }
    trials.push({ input, back, action, start, active });
  }
  const best = [...trials].sort((a, b) => (a.active ?? Infinity) - (b.active ?? Infinity))[0];
  return { trials, back: best.back, input: best.input };
}
