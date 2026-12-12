import type { PlayerState, BattleData, BattleState, Side } from '../../battle/types.ts';
import { moveSequences } from '../../battle/queries/index.ts';
import { observer, stepper, live, fighting } from './replay.ts';
export const away = (p: PlayerState, q: PlayerState) =>
  p.positionX > q.positionX ? 8 : p.positionX < q.positionX ? 4 : p.direction === 1 ? 4 : 8;
export const world = (word: number, p: PlayerState) =>
  p.direction === 1 ? word : (word & ~12) | ((word & 4) << 1) | ((word & 8) >> 1);
export const hold = (p: PlayerState, q: PlayerState, low: boolean) => away(p, q) | (low ? 2 : 0);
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
