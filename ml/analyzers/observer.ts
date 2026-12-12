import type { BattleEvent } from '../../battle/events.ts';
import type { BattleState } from '../../battle/types.ts';

export interface ObserverFrame {
  before: { state: BattleState };
  after: { state: BattleState };
  events: readonly BattleEvent[];
}
export interface BattleObserver<TSummary> {
  reset(): void;
  observe(events: readonly BattleEvent[], frame?: ObserverFrame): void;
  summary(): TSummary;
}

export class ObserverHub implements BattleObserver<unknown[]> {
  readonly observers: readonly BattleObserver<unknown>[];
  constructor(observers: readonly BattleObserver<unknown>[] = []) {
    this.observers = observers;
  }
  reset() {
    for (const o of this.observers) o.reset();
  }
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    for (const o of this.observers) o.observe(events, frame);
  }
  onFrame(frame: ObserverFrame) {
    this.observe(frame.events, frame);
  }
  summary() {
    return this.observers.map((o) => o.summary());
  }
}
