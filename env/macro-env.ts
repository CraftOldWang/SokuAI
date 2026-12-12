import { createLayout, type FeatureLayout, type FeatureBuffers } from '../features/index.ts';
import type { SemiMdpTransition, RecurrentSemantics } from '../contracts/index.ts';
import {
  MacroController,
  defaultSemantics,
  type MacroOptions,
  type RecurrentObserver,
  type Decision,
  type MacroAction,
} from '../agents/neural/macro-controller.ts';
import { Episode, type EpisodeOptions } from './episode.ts';
import { contextFor } from './match.ts';
import type { ResetSpec } from './reset/index.ts';
export type { Decision, MacroAction };
export interface DecisionTransition extends SemiMdpTransition<FeatureBuffers> {
  readonly next: Decision;
}
export interface DecisionEnv {
  readonly layout?: FeatureLayout;
  readonly semantics?: RecurrentSemantics;
  reset(spec: ResetSpec): Decision;
  step(action: MacroAction): DecisionTransition;
}
export interface MacroEnvOptions extends Omit<EpisodeOptions, 'autoReset'>, MacroOptions {
  gamma: number;
  recurrent?: RecurrentObserver;
}

export class MacroEnv implements DecisionEnv {
  readonly layout: FeatureLayout;
  readonly semantics: RecurrentSemantics;
  readonly #options: MacroEnvOptions;
  readonly #episode: Episode;
  #spec!: ResetSpec;
  #controller!: MacroController;
  constructor(options: MacroEnvOptions) {
    if (!(options.gamma >= 0 && options.gamma <= 1)) throw RangeError('Invalid gamma');
    this.layout = options.layout ?? createLayout();
    this.semantics = options.semantics ?? defaultSemantics;
    this.#options = { ...options, layout: this.layout, semantics: this.semantics };
    this.#episode = new Episode({ ...options, autoReset: false });
  }
  reset(spec: ResetSpec): Decision {
    const episode = this.#episode;
    const initial = episode.reset(spec);
    this.#spec = spec;
    const context = contextFor(initial, episode.side, this.#options.data, spec.seed);
    this.#controller = new MacroController(context, this.#options, this.#options.recurrent);
    // A snapshot may start in hitstop. No policy action owns this leading span.
    for (;;) {
      const decision = this.#controller.inspect(episode.view);
      if (decision) return decision;
      if (episode.step(this.#controller.word()).finalObservation)
        throw Error('Episode ended before first decision');
    }
  }
  step(action: MacroAction): DecisionTransition {
    if (!this.#controller) throw Error('Decision environment needs reset');
    const { gamma } = this.#options;
    let reward = 0,
      durationFrames = 0;
    for (;;) {
      const word = this.#controller.word(durationFrames === 0 ? action : undefined);
      const tick = this.#episode.step(word);
      reward += gamma ** durationFrames * tick.reward;
      durationFrames++;
      const { terminated, truncated } = tick;
      // Encode before resetting either the world or the cancel clock.
      const finalObservation = tick.finalObservation
        ? this.#controller.observation(tick.finalObservation)
        : null;
      const next = finalObservation
        ? this.reset(this.#spec)
        : this.#controller.inspect(tick.observation);
      if (next)
        return {
          reward,
          durationFrames,
          discount: terminated ? 0 : gamma ** durationFrames,
          terminated,
          truncated,
          finalObservation,
          next,
        };
    }
  }
}
