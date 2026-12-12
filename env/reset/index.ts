/**
 * 【env/ 对局编排层】将不同开局方式统一为初始战局和受控席位。
 * Episode 传入开局描述，这里选择快照、专项练习或常规开局。
 */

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

/** 用 kind 指定开局来源，快照可按固定下标或对手抽取。 */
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
/** 快照沿用记录的席位，练习局复制初始状态，常规局按种子建局。 */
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
    return { side, state: startYoumuDeckMatch(data, seed, { owned: true }, b, decks, a) };
  }
  const [a, b] = spec.characters ?? [5, 5];
  return { side, state: startMatch(data, a, seed, spec.stageId, b) };
}
