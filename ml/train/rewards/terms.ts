/**
 * 【ml/train/rewards/ 奖励层】定义可按名称组合的胜负、伤害、防御和压制奖励。
 * 组合器分发每帧事件，各项按自身席位维护累计分数。
 */

import type { BattleEvent } from '../../../battle/events.ts';
import type { Side } from '../../../battle/types.ts';
import { PressurePunish, type BattleObserver, type RewardFrame } from '../../analyzers/index.ts';

export const rewardTerms = ['winLoss', 'damage', 'spiritGuard', 'combat'] as const;
/** 配方可以引用的注册名称，决定报表中的分项键。 */
export type TermName = (typeof rewardTerms)[number];
/** 每个计分项绑定一个席位，summary 返回从重置起的累计值。 */
export interface RewardTerm extends BattleObserver<number> {
  readonly name: TermName;
  observe(events: readonly BattleEvent[], frame?: RewardFrame): void;
}
abstract class Term implements RewardTerm {
  abstract readonly name: TermName;
  readonly side: Side;
  protected total = 0;
  constructor(side: Side) {
    this.side = side;
  }
  reset() {
    this.total = 0;
  }
  summary() {
    return this.total;
  }
  abstract observe(events: readonly BattleEvent[], frame?: RewardFrame): void;
}
/** 按本方每回合胜负计分，平局等无明确胜者的结果跳过。 */
export class WinLoss extends Term {
  readonly name = 'winLoss';
  /** 只处理明确胜负的回合结束事件，胜加十分、负扣十分。 */
  observe(events: readonly BattleEvent[]) {
    for (const e of events)
      if (e.kind === 'round_ended' && (e.outcome === 'p1_win' || e.outcome === 'p2_win'))
        this.total += ((e.outcome === 'p1_win') === (this.side === 0) ? 1 : -1) * 10;
  }
}
/** 将对方失血减去本方失血后按千分之一计分。 */
export class DamageDelta extends Term {
  readonly name = 'damage';
  readonly damageTakenWeight: number;
  constructor(side: Side, damageTakenWeight = 1) {
    super(side);
    if (!Number.isFinite(damageTakenWeight) || damageTakenWeight <= 0)
      throw RangeError('Invalid damageTakenWeight');
    this.damageTakenWeight = damageTakenWeight;
  }
  private score(dealt: number, taken: number) {
    // Keep the original rounding for default recipes.
    return this.damageTakenWeight === 1
      ? (dealt - taken) * 0.001
      : (dealt - this.damageTakenWeight * taken) / 1000;
  }
  /** 只统计失血，保留击倒帧并忽略回合间补血，缺少帧状态时改按命中事件计分。 */
  observe(events: readonly BattleEvent[], frame?: RewardFrame) {
    if (frame) {
      const lost = (side: number) =>
        Math.max(0, frame.before.state.players[side].hp - frame.after.state.players[side].hp);
      this.total += this.score(lost(1 - this.side), lost(this.side));
    } else
      for (const e of events)
        if (e.kind === 'hit_landed')
          this.total +=
            e.attacker === this.side ? this.score(e.damage, 0) : this.score(0, e.damage);
  }
}
/** 让对手防御耗灵或破防时加分，本方承受时扣分。 */
export class SpiritGuard extends Term {
  readonly name = 'spiritGuard';
  /** 按防守方确定正负，破防使用固定分值，普通防御按耗灵量折算。 */
  observe(events: readonly BattleEvent[]) {
    for (const e of events)
      if (e.kind === 'guard_crushed' || e.kind === 'guard_occurred')
        this.total +=
          (e.defender === this.side ? -1 : 1) *
          (e.kind === 'guard_crushed' ? 0.2 : e.spiritCost * 0.00025);
  }
}
/** 把抓逃和成功反击转成可单独查看的战斗奖励。 */
export class CombatShaping extends Term {
  readonly name = 'combat';
  private tracker: PressurePunish;
  /** 为本方建立跨帧压制跟踪器。 */
  constructor(side: Side) {
    super(side);
    this.tracker = new PressurePunish(side);
  }
  /** 同时清空累计奖励和进行中的压制窗口。 */
  override reset() {
    super.reset();
    this.tracker.reset();
  }
  /** 按抓逃次数乘 0.1、反击 623C 次数乘 0.15 重算累计分。 */
  observe(events: readonly BattleEvent[], frame?: RewardFrame) {
    this.tracker.observe(events, frame);
    const { escapeCatches, punished623C } = this.tracker.summary();
    this.total = 0.1 * escapeCatches + 0.15 * punished623C;
  }
}
