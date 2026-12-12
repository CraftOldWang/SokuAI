import { startMatch } from '../../battle/engine.ts';
import { cloneBattleState } from '../../battle/state.ts';
import type { BattleState, BattleData, Side } from '../../battle/types.ts';
import {
  selectDecks,
  startYoumuDeckMatch,
  type ScenarioSpec,
} from '../../scenarios/decks/index.ts';
import type { SnapshotPool } from '../../scenarios/snapshots/pool.ts';
import { episodeRng } from './sampler.ts';
export * from './sampler.ts';

export type ResetSpec = { seed: number; side?: Side } & (
  | {
      kind: 'match';
      scenario?: ScenarioSpec;
      characters?: readonly [number, number];
      stageId?: number;
    }
  | { kind: 'snapshot'; pool: Pick<SnapshotPool, 'at' | 'sample'>; index: number; opponent?: never }
  | { kind: 'snapshot'; pool: Pick<SnapshotPool, 'at' | 'sample'>; opponent: number; index?: never }
  | { kind: 'drill'; initial: BattleState | ((data: BattleData, seed: number) => BattleState) }
);
export function resetBattle(data: BattleData, spec: ResetSpec) {
  const { seed } = spec;
  if (spec.kind === 'snapshot') {
    const { state, key } =
      spec.index !== undefined
        ? spec.pool.at(spec.index)
        : spec.pool.sample(spec.opponent, episodeRng(seed, 'snapshot'));
    if (spec.side !== undefined && spec.side !== key.side) throw Error('Snapshot side mismatch');
    return { side: key.side, state };
  }
  const side = spec.side ?? 0;
  if (spec.kind === 'drill')
    return {
      side,
      state: cloneBattleState(
        typeof spec.initial === 'function' ? spec.initial(data, seed) : spec.initial,
      ),
    };
  if (spec.scenario) {
    const decks = selectDecks(data, spec.scenario, episodeRng(seed, 'decks'));
    const [a, b] = spec.scenario.characters;
    return { side, state: startYoumuDeckMatch(data, seed, {}, b, decks, a) };
  }
  const [a, b] = spec.characters ?? [5, 5];
  return { side, state: startMatch(data, a, seed, spec.stageId, b) };
}
