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

export function spiritObserver(sides: readonly Side[]) {
  const counts = spiritCounters();
  // Replay playback mutates the players in place. Remember only the two
  // pre-step scalars needed to attribute the drop on a flight boundary.
  const tracked = sides.map((side) => ({ side, spirit: 0, actionId: 0 }));
  let active = false;

  return {
    counts,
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
    after(state: BattleState) {
      if (!active) return;
      for (const prior of tracked) {
        const player = state.players[prior.side];
        if (prior.actionId === 214 || player.actionId === 214) {
          counts.flightSpiritSpent += Math.max(0, prior.spirit - player.spirit);
        }
      }
    },
    event(event: EngineEvent) {
      if (active && event.kind === 'guardCrush' && sides.includes(event.side)) {
        counts.selfGuardCrushes++;
      }
    },
  };
}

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

export class SpiritEconomy implements BattleObserver<
  ReturnType<typeof spiritCounters> & { blockedCost: number }
> {
  readonly side: Side;
  private tracker: ReturnType<typeof spiritObserver>;
  private blockedCost = 0;
  constructor(side: Side = 0) {
    this.side = side;
    this.tracker = spiritObserver([side]);
  }
  reset() {
    this.tracker = spiritObserver([this.side]);
    this.blockedCost = 0;
  }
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
  summary() {
    return { ...this.tracker.counts, blockedCost: this.blockedCost };
  }
}
