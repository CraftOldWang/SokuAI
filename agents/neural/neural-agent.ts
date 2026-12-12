import type { AgentContext, FrameAgent, FrameView } from '../frame-agent.ts';
import { makeRng, sampleMasked } from '../random.ts';
import {
  MacroController,
  type MacroOptions,
  type Decision,
  type MacroAction,
} from './macro-controller.ts';
import type { InferenceBackend, InferenceResult } from './backend.ts';

export interface NeuralOptions extends MacroOptions {
  id?: string;
  temperature?: number;
  delayTemperature?: number;
  rng?: () => number;
  onDecision?: (decision: Decision, action: MacroAction) => void;
}
export class NeuralFrameAgent implements FrameAgent {
  readonly id: string;
  readonly #backend: InferenceBackend;
  readonly #options: NeuralOptions;
  #controller?: MacroController;
  #result?: InferenceResult;
  #random!: () => number;
  constructor(backend: InferenceBackend, options: NeuralOptions = {}) {
    if (
      backend.options?.layout &&
      options.layout &&
      backend.options.layout.fingerprint !== options.layout.fingerprint
    )
      throw Error('Model observation layout mismatch');
    this.#backend = backend;
    this.#options = { ...backend.options, ...options };
    this.id = options.id ?? 'neural';
  }
  reset(context: AgentContext) {
    this.#random = this.#options.rng ?? makeRng(context.seed);
    this.#result = undefined;
    this.#controller = new MacroController(context, this.#options, {
      reset: (semantics) => this.#backend.reset(semantics),
      observe: (observation) => {
        this.#result = this.#backend.infer(observation);
      },
    });
  }
  step(view: FrameView) {
    const controller = this.#controller;
    if (!controller) throw Error('Neural agent needs reset');
    const decision = controller.inspect(view);
    if (!decision) return controller.word();
    const { macroMask, delayMask } = decision.masks;
    const temp = this.#options.temperature ?? 0;
    const { macroLogits, delayLogits } = this.#result!;
    const macroId = sampleMasked(macroLogits, (i) => !!macroMask[i], temp, this.#random);
    const bits = delayMask[macroId];
    const delayBucket =
      bits === 1
        ? 0
        : sampleMasked(
            typeof delayLogits === 'function' ? delayLogits(macroId) : delayLogits,
            (i) => !!(bits & (1 << i)),
            this.#options.delayTemperature ?? temp,
            this.#random,
          );
    this.#options.onDecision?.(decision, { macroId, delayBucket });
    return controller.word({ macroId, delayBucket });
  }
}
