import type { BattleEvent } from '../../../battle/events.ts';
import type { Side } from '../../../battle/types.ts';
import type { BattleObserver, ObserverFrame } from '../../analyzers/observer.ts';
import { assertRewardAccounting } from '../../reporting/accounting.ts';
import {
  WinLoss,
  DamageDelta,
  SpiritGuard,
  CombatShaping,
  type TermName,
  type RewardTerm,
} from './terms.ts';
export * from './terms.ts';
const registry = {
  winLoss: WinLoss,
  damage: DamageDelta,
  spiritGuard: SpiritGuard,
  combat: CombatShaping,
};
export class CompositeReward implements BattleObserver<{
  total: number;
  terms: Record<string, number>;
}> {
  private total = 0;
  private readonly terms: readonly RewardTerm[];
  constructor(terms: readonly RewardTerm[]) {
    if (new Set(terms.map((t) => t.name)).size !== terms.length)
      throw Error('Duplicate reward term');
    this.terms = terms;
    this.reset();
  }
  reset() {
    this.total = 0;
    for (const term of this.terms) term.reset();
  }
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    for (const term of this.terms) {
      const start = term.summary();
      term.observe(events, frame);
      this.total += term.summary() - start;
    }
    this.summary();
  }
  reward(frame: ObserverFrame) {
    const before = this.total;
    this.observe(frame.events, frame);
    return this.total - before;
  }
  summary() {
    const terms = Object.fromEntries(this.terms.map((t) => [t.name, t.summary()]));
    assertRewardAccounting(terms, this.total);
    return { terms, total: this.total };
  }
}
export function rewardFromRecipe(recipe: { rewardTerms: readonly string[] }, side: Side = 0) {
  return new CompositeReward(
    recipe.rewardTerms.map((name) => {
      if (!Object.hasOwn(registry, name)) throw Error('Unknown reward term ' + name);
      return new registry[name as TermName](side);
    }),
  );
}
