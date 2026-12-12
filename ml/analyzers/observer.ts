/**
 * 【ml/analyzers/ 对局分析层】约定分析器如何消费同一帧并输出统计。
 * 观察器组接收环境回调，将事件和前后战局分发给各分析器。
 */

import type { BattleEvent } from '../../battle/events.ts';
import type { BattleState } from '../../battle/types.ts';

/** 一帧的前后完整状态与事件，便于把数值变化归到具体动作。 */
export interface RewardFrame {
  before: { state: { players: readonly { hp: number; actionId: number }[] } };
  after: { state: BattleState };
  events: readonly BattleEvent[];
}
export interface ObserverFrame extends RewardFrame {
  before: { state: BattleState };
  after: { state: BattleState };
  events: readonly BattleEvent[];
}
/** 按局初始化、逐帧累积并输出指定类型统计的分析接口。 */
export interface BattleObserver<TSummary> {
  /** 清除上一局统计和仍在跟踪的事件窗口。 */
  reset(): void;
  /** 消费一帧事件，可结合前后状态识别事件之外的变化。 */
  observe(events: readonly BattleEvent[], frame?: ObserverFrame): void;
  /** 返回截至当前帧的累计分析结果。 */
  summary(): TSummary;
}

/** 让多个分析器共用一次环境回调，按注册顺序收集结果。 */
export class ObserverHub implements BattleObserver<unknown[]> {
  readonly observers: readonly BattleObserver<unknown>[];
  /** 保存观察器列表，顺序同时决定结果数组的位置。 */
  constructor(observers: readonly BattleObserver<unknown>[] = []) {
    this.observers = observers;
  }
  /** 在同一局面边界重置全部分析器。 */
  reset() {
    for (const o of this.observers) o.reset();
  }
  /** 把同一组事件和可选帧上下文依次交给各分析器。 */
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    for (const o of this.observers) o.observe(events, frame);
  }
  /** 适配环境的整帧回调，从帧中取出事件并分发。 */
  onFrame(frame: ObserverFrame) {
    this.observe(frame.events, frame);
  }
  /** 按注册顺序返回每个分析器的独立结果。 */
  summary() {
    return this.observers.map((o) => o.summary());
  }
}
