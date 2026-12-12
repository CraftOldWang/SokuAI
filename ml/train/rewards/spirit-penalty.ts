/**
 * 【ml/train/rewards/ 奖励层】按局限制自身破防和低灵飞行的扣分。
 * 工作端送入破防事件和双方状态，行为观察器同步记录负奖励。
 */

import type { Side, EngineEvent, PlayerState } from '../../../battle/types.ts';
import { rewardIndex, type BehaviorObserver } from '../../analyzers/behavior-counters.ts';
/** 费用传非负值，take 返回待扣金额，每个实例最多计三次破防和一百帧低灵飞行。 */
export function spiritPenalty(
  side: Side,
  crushCost: number,
  flightCost: number,
  observer?: BehaviorObserver,
) {
  if (![crushCost, flightCost].every((n) => Number.isFinite(n) && n >= 0))
    throw Error('Invalid spirit penalty');
  let crushes = 0,
    frames = 0,
    pending = 0;
  return {
    /** 记录本方破防并累加待扣金额，达到本局次数上限后停止。 */
    event(e: EngineEvent) {
      if (e.kind === 'guardCrush' && e.side === side && crushes < 3) {
        crushes++;
        pending += crushCost;
        if (observer?.active && crushCost) observer.reward(rewardIndex.selfGuardCrush, -crushCost);
      }
    },
    // 每个实例最多计三次破防和一百帧低灵飞行；返回后只清空待扣金额，累计次数继续用于限额。
    /** 判定本帧低灵飞行后返回待扣的正金额，仅清空金额，次数上限按局累计。 */
    take(player: PlayerState, opponent: PlayerState) {
      if (
        player.actionId === 214 &&
        player.spirit <= 200 &&
        !(opponent.actionId >= 50 && opponent.actionId < 150) &&
        frames < 100
      ) {
        frames++;
        pending += flightCost;
        if (observer?.active && flightCost)
          observer.reward(rewardIndex.lowSpiritFlight, -flightCost);
      }
      const cost = pending;
      pending = 0;
      return cost;
    },
  };
}
