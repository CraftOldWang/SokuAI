/**
 * 【ml/train/rewards/ 奖励层】按训练配方组合多个独立计分项。
 * 环境传入帧事件，组合器累计各项增量并调用报表层对账。
 */

import type { BattleEvent } from '../../../battle/events.ts';
import type { Side } from '../../../battle/types.ts';
import type { BattleObserver, RewardFrame } from '../../analyzers/observer.ts';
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
/** 同时维护累计总分和具名分项，供逐帧训练与整局报表共用。 */
export class CompositeReward implements BattleObserver<{
  total: number;
  terms: Record<string, number>;
}> {
  private total = 0;
  private readonly terms: readonly RewardTerm[];
  /** 按名称检查分项唯一性，随后统一初始化。 */
  constructor(terms: readonly RewardTerm[]) {
    if (new Set(terms.map((t) => t.name)).size !== terms.length)
      throw Error('Duplicate reward term');
    this.terms = terms;
    this.reset();
  }
  /** 将总分和每个分项的内部计分状态归零。 */
  reset() {
    this.total = 0;
    for (const term of this.terms) term.reset();
  }
  /** 用各项更新前后的差值累计总分，每次更新后核对明细。 */
  observe(events: readonly BattleEvent[], frame?: RewardFrame) {
    for (const term of this.terms) {
      const start = term.summary();
      term.observe(events, frame);
      this.total += term.summary() - start;
    }
    this.summary();
  }
  /** 处理这一帧并只返回新增分值，同一帧只需提交一次。 */
  reward(frame: RewardFrame) {
    const before = this.total;
    this.observe(frame.events, frame);
    return this.total - before;
  }
  /** 核对分项和与总分的绝对差不超过 1e-9 后返回两者。 */
  summary() {
    const terms = Object.fromEntries(this.terms.map((t) => [t.name, t.summary()]));
    assertRewardAccounting(terms, this.total);
    return { terms, total: this.total };
  }
}
/** 按配方中的名称为指定席位创建奖励项，未知名称会报错。 */
export function rewardFromRecipe(
  recipe: { rewardTerms: readonly string[]; damageTakenWeight?: number },
  side: Side = 0,
) {
  return new CompositeReward(
    recipe.rewardTerms.map((name) => {
      if (!Object.hasOwn(registry, name)) throw Error('Unknown reward term ' + name);
      if (name === 'damage') return new DamageDelta(side, recipe.damageTakenWeight);
      return new registry[name as TermName](side);
    }),
  );
}
