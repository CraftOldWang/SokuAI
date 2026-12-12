import type { Side, EngineEvent, PlayerState } from '../../../battle/types.ts';
import { rewardIndex, type BehaviorObserver } from '../../analyzers/behavior-counters.ts';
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
    event(e: EngineEvent) {
      if (e.kind === 'guardCrush' && e.side === side && crushes < 3) {
        crushes++;
        pending += crushCost;
        if (observer?.active && crushCost) observer.reward(rewardIndex.selfGuardCrush, -crushCost);
      }
    },
    // 每个实例最多计三次破防和一百帧低灵飞行；返回后只清空待扣金额，累计次数继续用于限额。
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
