import { LocalSimulatorRuntime, type GameRuntime } from '../battle/runtime.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { isFighting } from '../battle/queries/index.ts';
import type { BattleData, Side } from '../battle/types.ts';
import type { MetricSink } from '../metrics/index.ts';
import type { FrameAgent, FrameView } from '../agents/frame-agent.ts';
import {
  advanceFrame,
  contextFor,
  frameView,
  type BattleObserver,
  type FrameStep,
} from './match.ts';
import { resetBattle, type ResetSpec } from './reset/index.ts';

export interface RewardTerm {
  reset?(initial: FrameView, side: Side): void;
  reward(frame: FrameStep, side: Side): number;
}
export interface EpisodeOptions {
  data: BattleData;
  opponent: FrameAgent;
  horizon: number;
  observers?: readonly BattleObserver[];
  rewards?: readonly RewardTerm[];
  metrics?: MetricSink;
  terminate?: (frame: FrameStep, side: Side) => boolean;
  autoReset?: boolean;
}
export class Episode {
  readonly #options: EpisodeOptions;
  #spec!: ResetSpec;
  #runtime!: GameRuntime;
  #side!: Side;
  #view!: FrameView;
  #elapsed = 0;
  #done = true;
  constructor(options: EpisodeOptions) {
    if (!Number.isSafeInteger(options.horizon) || options.horizon < 1)
      throw RangeError('Invalid frame horizon');
    this.#options = options;
  }
  get view() {
    return this.#view;
  }
  get side() {
    return this.#side;
  }
  reset(spec: ResetSpec) {
    const { data, metrics, opponent, observers, rewards } = this.#options;
    const { state, side } = resetBattle(data, spec);
    this.#runtime = new LocalSimulatorRuntime(state, data, metrics, undefined, true);
    this.#spec = spec;
    this.#side = side;
    this.#elapsed = 0;
    this.#done = false;
    const initial = (this.#view = frameView(this.#runtime));
    opponent.reset(contextFor(initial, side === 0 ? 1 : 0, data, spec.seed));
    for (const o of observers ?? []) o.reset?.(initial);
    for (const term of rewards ?? []) term.reset?.(initial, side);
    return initial;
  }
  step(input: number) {
    if (this.#done) throw Error('Episode needs reset');
    const {
      opponent,
      observers,
      rewards,
      metrics,
      horizon,
      terminate,
      autoReset = true,
    } = this.#options;
    const other = opponent.step(this.#view);
    const inputs: FrameStep['inputs'] = !isFighting(this.#view)
      ? [0, 0]
      : this.#side === 0
        ? [input, other]
        : [other, input];
    const frame = advanceFrame(this.#runtime, this.#view, inputs, [opponent], observers, metrics);
    this.#view = frame.after;
    this.#elapsed++;
    const reward = (rewards ?? []).reduce((sum, term) => sum + term.reward(frame, this.#side), 0);
    if (!Number.isFinite(reward)) throw Error('Non-finite episode reward');
    const terminated =
      this.#view.matchState === MATCH_PHASE.MATCH_END || !!terminate?.(frame, this.#side);
    const truncated = !terminated && this.#elapsed >= horizon;
    this.#done = terminated || truncated;
    const finalObservation = this.#done ? this.#view : null;
    if (this.#done && autoReset) this.reset(this.#spec);
    return { reward, terminated, truncated, finalObservation, observation: this.#view };
  }
}
