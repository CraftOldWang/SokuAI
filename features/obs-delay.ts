import type { MacroState } from '../contracts/index.ts';
import { cloneForecastFrame } from '../battle/forecast/index.ts';
import { isFighting, type HitHistorySnapshot } from '../battle/queries/index.ts';
import type { BattleState } from '../battle/types.ts';

export function obsDelayFrames(value = 0) {
  if (!Number.isInteger(value) || value < 0 || value > 30)
    throw RangeError('obsDelayFrames must be an integer in [0, 30]');
  return value;
}

type Sample = {
  state: BattleState;
  hitHistory?: HitHistorySnapshot;
  cancelContactAge: number;
  macroState?: MacroState;
};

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
  push(
    state: BattleState,
    hitHistory?: HitHistorySnapshot,
    cancelContactAge = 0,
    macroState?: MacroState,
  ) {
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
    // Forecast forks share individual cards. A live source can update a slot in place.
    for (const { hand } of this.#last.players)
      for (let i = 0; i < hand.cards.length; i++) hand.cards[i] = { ...hand.cards[i] };
    this.#ring[this.#next] = {
      state: this.#last,
      hitHistory: hitHistory && [{ ...hitHistory[0] }, { ...hitHistory[1] }],
      cancelContactAge,
      macroState: macroState && { ...macroState },
    };
    this.#next = (this.#next + 1) % this.#ring.length;
    this.#size = Math.min(this.#size + 1, this.#ring.length);
  }

  // Until the ring fills, the first tick of this segment is the oldest available sample.
  view(): Sample {
    if (!this.#size) throw Error('Missing observation frame');
    return this.#ring[this.#size === this.#ring.length ? this.#next : 0];
  }
}

export function observationBuffer(delay = 0) {
  return obsDelayFrames(delay) ? new ObsDelayBuffer(delay) : undefined;
}
