import { cloneForecastFrame } from '../battle/forecast/index.ts';
import { isFighting, type HitHistorySnapshot } from '../battle/queries/index.ts';
import type { BattleState, Side } from '../battle/types.ts';

export function obsDelayFrames(value = 0) {
  if (!Number.isInteger(value) || value < 0 || value > 30)
    throw RangeError('obsDelayFrames must be an integer in [0, 30]');
  return value;
}

// Feature-only view shared by replay, rollout and live. Keep current self and stage,
// but pair them with the old opponent and their objects. Outgoing contact and combo
// counters live on the attacker, so delay those too. Never plan or step this view.
export function composeDelayedObservationState(
  current: BattleState,
  delayed: BattleState,
  side: Side,
): BattleState {
  const old = delayed.players[side];
  const self = {
    ...current.players[side],
    collisionType: old.collisionType,
    attackHasHit: old.attackHasHit,
    comboCount: old.comboCount,
    comboDamage: old.comboDamage,
    comboLimit: old.comboLimit,
    comboRate: old.comboRate,
    bonusProration: old.bonusProration,
  };
  // The engine stores remaining attack collisions in the fighter byte image.
  // Move timing reads it even when collisionType is clear.
  const collisionLimit = 0x194;
  if (self.mem[collisionLimit] !== old.mem[collisionLimit]) {
    self.mem = self.mem.slice();
    self.mem[collisionLimit] = old.mem[collisionLimit];
  }
  const view: BattleState = {
    ...current,
    players: [...delayed.players],
    objectManagers: [...delayed.objectManagers],
    wallPin: [...delayed.wallPin],
  };
  view.players[side] = self;
  view.objectManagers[side] = current.objectManagers[side];
  view.wallPin[side] = current.wallPin[side];
  return view;
}

type Sample = { state: BattleState; hitHistory?: HitHistorySnapshot; cancelContactAge: number };

export class ObsDelayBuffer {
  readonly #ring: Sample[];
  #last?: BattleState;
  #next = 0;
  #size = 0;
  constructor(delay: number) {
    this.#ring = new Array(obsDelayFrames(delay) + 1);
  }

  reset() {
    this.#last = undefined;
    this.#size = this.#next = 0;
  }

  // Record real ticks, including forced spans. Multiple reads of one tick are idempotent.
  push(state: BattleState, hitHistory?: HitHistorySnapshot, cancelContactAge = 0) {
    const last = this.#last;
    if (
      last &&
      last.currentRound === state.currentRound &&
      (!isFighting(state) || isFighting(last))
    ) {
      if (state.frame === last.frame) return;
      if (state.frame !== last.frame + 1) this.reset();
    } else this.reset();
    this.#last = cloneForecastFrame(state);
    this.#ring[this.#next] = { state: this.#last, hitHistory, cancelContactAge };
    this.#next = (this.#next + 1) % this.#ring.length;
    this.#size = Math.min(this.#size + 1, this.#ring.length);
  }

  view(current: BattleState, side: Side): Sample {
    if (!this.#size) throw Error('Missing observation frame');
    const oldest = this.#ring[this.#size === this.#ring.length ? this.#next : 0];
    return { ...oldest, state: composeDelayedObservationState(current, oldest.state, side) };
  }
}

export function observationBuffer(delay = 0) {
  return obsDelayFrames(delay) ? new ObsDelayBuffer(delay) : undefined;
}
