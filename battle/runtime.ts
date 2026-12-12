import { NoopMetricSink, type MetricSink } from '../metrics/index.ts';
import type {
  BattleData,
  BattleState,
  InputWord,
  BattleStats,
  BattleEvent as EngineEvent,
} from '../types/soku.d.ts';
import { advanceFrame, replayStepper } from './core/advance-frame.mjs';
import {
  captureBattleEventState,
  extractBattleEvents,
  type BattleEvent,
  type BattleEventState,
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
  engineEvents?: readonly EngineEvent[];
}

export interface GameRuntime {
  step(p1Input: InputWord, p2Input: InputWord): StepResult;
  clone(): GameRuntime;
  getView(): BattleView;
  /** Optional fast path for consumers needing full frame data. */
  getFrameState?(): BattleState;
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
  readonly #raw: EngineEvent[] = [];

  readonly #stats?: BattleStats;
  readonly #retainFrames: boolean;
  constructor(
    state: BattleState,
    data: BattleData,
    metrics?: MetricSink,
    stats?: BattleStats,
    retainFrames = false,
  ) {
    this.#stats = stats;
    this.#retainFrames = retainFrames;
    this.#state = state;
    this.#data = data;
    this.#metrics = metrics instanceof NoopMetricSink ? undefined : metrics;
    this.#before = captureBattleEventState(state);
    this.#advance = this.#bind(state);
  }

  #bind(state: BattleState) {
    const stats: BattleStats = {
      event: (event) => {
        this.#raw.push(event);
        this.#stats?.event(event);
      },
    };
    if (this.#retainFrames)
      return (a: InputWord, b: InputWord) =>
        (this.#state = advanceFrame(this.#state, a, b, this.#data, { stats }));
    return replayStepper(state, this.#data, stats);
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
    return this.#raw.length ? { view, events, engineEvents: this.#raw.slice() } : { view, events };
  }

  clone(): LocalSimulatorRuntime {
    return new LocalSimulatorRuntime(
      cloneBattleState(this.#state),
      this.#data,
      this.#metrics,
      this.#stats,
      this.#retainFrames,
    );
  }

  getView(): BattleView {
    return createBattleView(this.#state);
  }

  getFrameState(): BattleState {
    return this.#retainFrames ? this.#state : cloneBattleState(this.#state);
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
