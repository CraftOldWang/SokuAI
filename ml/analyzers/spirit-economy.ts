/**
 * 【ml/analyzers/ 对局分析层】统计低灵力、飞行消耗和自身破防情况。
 * 既可跟随回放原地推进，也可接收环境帧事件汇总整局资源使用。
 */

import type { BattleState, EngineEvent, Side } from '../../battle/types.ts';
import type { BattleObserver, ObserverFrame } from './observer.ts';
import type { BattleEvent } from '../../battle/events.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
const fighting = MATCH_PHASE.FIGHTING;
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

/** 对指定席位在推进前记录灵力和动作，推进后计算跨飞行边界的消耗。 */
export function spiritObserver(sides: readonly Side[]) {
  const counts = spiritCounters();
  // Replay playback mutates the players in place. Remember only the two
  // pre-step scalars needed to attribute the drop on a flight boundary.
  const tracked = sides.map((side) => ({ side, spirit: 0, actionId: 0 }));
  let active = false;

  return {
    counts,
    /** 在原地推进前保存灵力与动作，统计战斗帧中的低灵和飞行占比所需次数。 */
    before(state: BattleState) {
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
    /** 只要前后任一帧处于飞行，就把本帧灵力净减少计入飞行消耗。 */
    after(state: BattleState) {
      if (!active) return;
      for (const prior of tracked) {
        const player = state.players[prior.side];
        if (prior.actionId === 214 || player.actionId === 214) {
          counts.flightSpiritSpent += Math.max(0, prior.spirit - player.spirit);
        }
      }
    },
    /** 统计所选席位在战斗阶段遭受的破防。 */
    event(event: EngineEvent) {
      if (active && event.kind === 'guardCrush' && sides.includes(event.side)) {
        counts.selfGuardCrushes++;
      }
    },
  };
}

/** 先合并各场帧数再算占比，分母为零时对应统计返回 null。 */
export function spiritSummary(matches: ReturnType<typeof spiritCounters>[]) {
  const totals = spiritCounters();
  const fields = Object.keys(totals) as (keyof typeof totals)[];
  for (const match of matches) {
    for (const field of fields) totals[field] += match[field];
  }
  const share = (frames: number) => (totals.fightingFrames ? frames / totals.fightingFrames : null);
  return {
    ...totals,
    lowSpiritShare: share(totals.lowSpiritFrames),
    zeroSpiritShare: share(totals.zeroSpiritFrames),
    flightFrameShare: share(totals.flightFrames),
    flightSpiritSpentPerMatch: matches.length ? totals.flightSpiritSpent / matches.length : null,
  };
}

/** 从单方视角合并飞行消耗、破防次数和防御耗灵。 */
export class SpiritEconomy implements BattleObserver<
  ReturnType<typeof spiritCounters> & { blockedCost: number }
> {
  readonly side: Side;
  private tracker: ReturnType<typeof spiritObserver>;
  private blockedCost = 0;
  /** 选定要统计灵力变化的席位。 */
  constructor(side: Side = 0) {
    this.side = side;
    this.tracker = spiritObserver([side]);
  }
  /** 重建逐帧跟踪器并清空累计防御消耗。 */
  reset() {
    this.tracker = spiritObserver([this.side]);
    this.blockedCost = 0;
  }
  /** 从事件累计防御成本，提供前后帧时还可计算飞行资源变化。 */
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    if (frame) {
      this.tracker.before(frame.before.state);
      this.tracker.after(frame.after.state);
    }
    for (const e of events) {
      if (e.kind === 'guard_occurred' && e.defender === this.side) this.blockedCost += e.spiritCost;
      if (e.kind === 'guard_crushed' && e.defender === this.side)
        this.tracker.counts.selfGuardCrushes++;
    }
  }
  /** 输出本方资源计数并附上累计防御成本。 */
  summary() {
    return { ...this.tracker.counts, blockedCost: this.blockedCost };
  }
}
