// 链路 4 · 灵力统计与惩罚。spiritPenalty 累计本方破防及低灵飞行的扣分，take 返回待扣金额；spiritObserver 按实战帧记录消耗供复盘汇总。
import { Ha as fighting } from '../battle/game-rules.mjs';
import { rewardIndex } from './behavior-telemetry.mjs';

export function spiritPenalty(side, crushCost, flightCost, observer) {
  if (![crushCost, flightCost].every((n) => Number.isFinite(n) && n >= 0))
    throw Error('Invalid spirit penalty');
  let crushes = 0,
    frames = 0,
    pending = 0;
  return {
    event(e) {
      if (e.kind === 'guardCrush' && e.side === side && crushes < 3) {
        crushes++;
        pending += crushCost;
        if (observer?.active && crushCost) observer.reward(rewardIndex.selfGuardCrush, -crushCost);
      }
    },
    // 每个实例最多计三次破防和一百帧低灵飞行；返回后只清空待扣金额，累计次数继续用于限额。
    take(player, opponent) {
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

function spiritCounters() {
  return {
    fightingFrames: 0,
    lowSpiritFrames: 0,
    zeroSpiritFrames: 0,
    flightFrames: 0,
    flightSpiritSpent: 0,
    selfGuardCrushes: 0,
  };
}

export function spiritObserver(sides) {
  const counts = spiritCounters();
  // Replay playback mutates the players in place. Remember only the two
  // pre-step scalars needed to attribute the drop on a flight boundary.
  const tracked = sides.map((side) => ({ side, spirit: 0, actionId: 0 }));
  let active = false;

  return {
    counts,
    before(state) {
      active = state.matchState === fighting;
      if (!active) return;
      for (const prior of tracked) {
        const { spirit, actionId } = state.players[prior.side];
        prior.spirit = spirit;
        prior.actionId = actionId;
        counts.fightingFrames++;
        counts.lowSpiritFrames += Number(spirit <= 200);
        counts.zeroSpiritFrames += Number(spirit <= 0);
        counts.flightFrames += Number(actionId === 214);
      }
    },
    after(state) {
      if (!active) return;
      for (const prior of tracked) {
        const player = state.players[prior.side];
        if (prior.actionId === 214 || player.actionId === 214) {
          counts.flightSpiritSpent += Math.max(0, prior.spirit - player.spirit);
        }
      }
    },
    event(event) {
      if (active && event.kind === 'guardCrush' && sides.includes(event.side)) {
        counts.selfGuardCrushes++;
      }
    },
  };
}

export function spiritSummary(matches) {
  const totals = spiritCounters();
  const fields = Object.keys(totals);
  for (const match of matches) {
    for (const field of fields) totals[field] += match[field];
  }
  const share = (frames) => (totals.fightingFrames ? frames / totals.fightingFrames : null);
  return {
    ...totals,
    lowSpiritShare: share(totals.lowSpiritFrames),
    zeroSpiritShare: share(totals.zeroSpiritFrames),
    flightFrameShare: share(totals.flightFrames),
    flightSpiritSpentPerMatch: matches.length ? totals.flightSpiritSpent / matches.length : null,
  };
}
