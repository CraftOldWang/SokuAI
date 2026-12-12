import type { BattleEvent } from '../../../battle/events.ts';
import type { Side } from '../../../battle/types.ts';
import { PressurePunish, type BattleObserver, type ObserverFrame } from '../../analyzers/index.ts';

export const rewardTerms = ['winLoss', 'damage', 'spiritGuard', 'combat'] as const;
export type TermName = (typeof rewardTerms)[number];
export interface RewardTerm extends BattleObserver<number> {
  readonly name: TermName;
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
  abstract observe(events: readonly BattleEvent[], frame?: ObserverFrame): void;
}
export class WinLoss extends Term {
  readonly name = 'winLoss';
  observe(events: readonly BattleEvent[]) {
    for (const e of events)
      if (e.kind === 'round_ended' && (e.outcome === 'p1_win' || e.outcome === 'p2_win'))
        this.total += ((e.outcome === 'p1_win') === (this.side === 0) ? 1 : -1) * 10;
  }
}
export class DamageDelta extends Term {
  readonly name = 'damage';
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    if (frame) {
      const lost = (side: number) =>
        frame.before.state.players[side].hp - frame.after.state.players[side].hp;
      if (frame.before.state.currentRound === frame.after.state.currentRound)
        this.total += (lost(1 - this.side) - lost(this.side)) * 0.001;
    } else
      for (const e of events)
        if (e.kind === 'hit_landed')
          this.total += (e.attacker === this.side ? 1 : -1) * e.damage * 0.001;
  }
}
export class SpiritGuard extends Term {
  readonly name = 'spiritGuard';
  observe(events: readonly BattleEvent[]) {
    for (const e of events)
      if (e.kind === 'guard_crushed' || e.kind === 'guard_occurred')
        this.total +=
          (e.defender === this.side ? -1 : 1) *
          (e.kind === 'guard_crushed' ? 0.2 : e.spiritCost * 0.00025);
  }
}
export class CombatShaping extends Term {
  readonly name = 'combat';
  private tracker: PressurePunish;
  constructor(side: Side) {
    super(side);
    this.tracker = new PressurePunish(side);
  }
  override reset() {
    super.reset();
    this.tracker.reset();
  }
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    this.tracker.observe(events, frame);
    const { escapeCatches, punished623C } = this.tracker.summary();
    this.total = 0.1 * escapeCatches + 0.15 * punished623C;
  }
}
