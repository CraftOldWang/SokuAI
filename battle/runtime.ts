import { NoopMetricSink, type MetricSink } from '../metrics/index.ts';
import type { BattleData, BattleState, InputWord } from '../types/soku.d.ts';
import { replayStepper } from './core/advance-frame.mjs';
import {
  captureBattleEventState,
  extractBattleEvents,
  type BattleEvent,
  type BattleEventState,
  type RawBattleEvent,
} from './events.ts';
import {
  cloneBattleState,
  deserializeBattleState,
  serializeBattleState,
  type BattleSnapshot,
} from './state.ts';
import { createBattleView, type BattleView } from './view.ts';

export interface StepResult {
  view: BattleView;
  events: readonly BattleEvent[];
}

export interface GameRuntime {
  step(p1Input: InputWord, p2Input: InputWord): StepResult;
  clone(): GameRuntime;
  getView(): BattleView;
  saveSnapshot(): BattleSnapshot;
  loadSnapshot(snapshot: BattleSnapshot): BattleView;
}

function validateInput(word: InputWord, name: string) {
  if (!Number.isInteger(word) || word < 0 || word > 0xffff) {
    throw new RangeError(`${name} must be an unsigned 16-bit input word`);
  }
}

/** Takes ownership of the supplied state. Branches share only match data and the metric sink. */
export class LocalSimulatorRuntime implements GameRuntime {
  #state: BattleState;
  #advance: ReturnType<typeof replayStepper>;
  readonly #data: BattleData;
  readonly #metrics?: MetricSink;
  readonly #before: BattleEventState;
  readonly #raw: RawBattleEvent[] = [];

  constructor(state: BattleState, data: BattleData, metrics?: MetricSink) {
    this.#state = state;
    this.#data = data;
    this.#metrics = metrics instanceof NoopMetricSink ? undefined : metrics;
    this.#before = captureBattleEventState(state);
    this.#advance = this.#bind(state);
  }

  #bind(state: BattleState) {
    return replayStepper(state, this.#data, { event: (event) => this.#raw.push(event) });
  }

  step(p1Input: InputWord, p2Input: InputWord): StepResult {
    validateInput(p1Input, 'p1Input');
    validateInput(p2Input, 'p2Input');
    const start = this.#metrics ? performance.now() : 0;
    captureBattleEventState(this.#state, this.#before);
    this.#raw.length = 0;
    this.#advance(p1Input, p2Input);
    const events = extractBattleEvents(this.#before, this.#state, this.#raw);
    const view = this.getView();
    this.#metrics?.observe('battle.step_ms', performance.now() - start);
    return { view, events };
  }

  clone(): LocalSimulatorRuntime {
    return new LocalSimulatorRuntime(cloneBattleState(this.#state), this.#data, this.#metrics);
  }

  getView(): BattleView {
    return createBattleView(this.#state);
  }

  saveSnapshot(): BattleSnapshot {
    return serializeBattleState(this.#state);
  }

  loadSnapshot(snapshot: BattleSnapshot): BattleView {
    const state = deserializeBattleState(snapshot);
    this.#advance = this.#bind(state);
    this.#state = state;
    return this.getView();
  }
}
