import {
  loadWorkerProtocolContract,
  type RecurrentSemantics,
  type MacroMasks,
} from '../../contracts/index.ts';
import {
  FeatureWriter,
  createLayout,
  type FeatureBuffers,
  type FeatureLayout,
} from '../../features/index.ts';
import {
  createCancelClock,
  createGenericMacroExecutor,
  createYoumuMacroExecutor,
  extractGenericMacroMasks,
  extractYoumuMacroMasks,
  hasGenericMacroDecision,
  hasYoumuMacroDecision,
  DELAY_BUCKETS,
  type MacroExecutor,
} from '../../macro/index.ts';
import type { AgentContext, FrameView } from '../frame-agent.ts';
import { isFighting } from '../../battle/queries/index.ts';

export const defaultSemantics = Object.freeze(loadWorkerProtocolContract().recurrentSemantics);
export interface MacroAction {
  readonly macroId: number;
  /** Index in DELAY_BUCKETS, as on the wire. */
  readonly delayBucket: number;
}
export interface MacroOptions {
  layout?: FeatureLayout;
  semantics?: RecurrentSemantics;
  macroMode?: 'generic' | 'youmu';
  holdCadence?: number;
}
export interface Decision {
  readonly observation: FeatureBuffers;
  readonly masks: MacroMasks;
  readonly frame: number;
  readonly round: number;
  readonly resetRecurrent: boolean;
}
export interface RecurrentObserver {
  reset(semantics: RecurrentSemantics): void;
  observe(observation: FeatureBuffers, forced: boolean): void;
}

// Both rollout and inference traverse exactly one controller tick per simulation frame.
export class MacroController {
  readonly layout: FeatureLayout;
  readonly semantics: RecurrentSemantics;
  readonly #observer?: RecurrentObserver;
  readonly #context: AgentContext;
  readonly #options: MacroOptions;
  readonly #clock = createCancelClock();
  readonly #writer: FeatureWriter;
  readonly #generic: boolean;
  #executor!: MacroExecutor;
  #round?: number;
  #pendingReset = true;
  #view?: FrameView;
  #decision?: Decision;
  constructor(context: AgentContext, options: MacroOptions = {}, observer?: RecurrentObserver) {
    this.#context = context;
    this.layout = options.layout ?? createLayout();
    this.#writer = new FeatureWriter(this.layout);
    this.semantics = options.semantics ?? defaultSemantics;
    this.#options = options;
    this.#generic =
      (options.macroMode ?? (context.charId === 5 ? 'youmu' : 'generic')) === 'generic';
    if (!this.#generic && context.charId !== 5) throw Error('Youmu executor requires character 5');
    this.#observer = observer;
    this.#observer?.reset(this.semantics);
  }
  #settings() {
    const { side, data, charId } = this.#context;
    return {
      side,
      data,
      charId,
      holdCadence: this.#options.holdCadence,
      actionable: true,
      v3: true,
      v4: true,
      v5: true,
    };
  }
  observation({ state }: FrameView) {
    const { side, data } = this.#context;
    const { dense, tokens, validityMask } = this.#writer.write({
      state,
      side,
      data,
      cancelContactAge: this.#clock(state, side),
    });
    return { dense: dense.slice(), tokens: tokens.slice(), validityMask: validityMask.slice() };
  }
  inspect(view: FrameView): Decision | undefined {
    if (this.#view === view) return this.#decision;
    this.#view = view;
    this.#decision = undefined;
    const { state, currentRound, frame } = view;
    const settings = this.#settings();
    const { side } = settings;
    if (currentRound !== this.#round) {
      if (this.#round !== undefined && this.semantics.resetOnRound) {
        this.#observer?.reset(this.semantics);
        this.#pendingReset = true;
      }
      this.#round = currentRound;
      this.#executor = this.#generic
        ? createGenericMacroExecutor(settings)
        : createYoumuMacroExecutor(settings);
    }
    this.#clock(state, side);
    if (this.#executor.needsDecision(state)) {
      const masks = this.#generic
        ? extractGenericMacroMasks(state, side, settings)
        : extractYoumuMacroMasks(state, side, settings);
      if ((this.#generic ? hasGenericMacroDecision : hasYoumuMacroDecision)(state, side, masks)) {
        const observation = this.observation(view);
        this.#decision = {
          observation,
          masks,
          frame,
          round: currentRound,
          resetRecurrent: this.#pendingReset,
        };
        this.#pendingReset = false;
        this.#observer?.observe(observation, false);
        return this.#decision;
      }
    }
    if (this.semantics.observeForcedSpan && this.#observer)
      this.#observer.observe(this.observation(view), true);
  }
  word(action?: MacroAction) {
    if (!this.#view) throw Error('Inspect a frame first');
    const { state } = this.#view;
    if (this.#decision) {
      if (!action) throw Error('Expected a macro decision');
      const { macroId, delayBucket } = action;
      const { macroMask, delayMask } = this.#decision.masks;
      if (
        !Number.isInteger(macroId) ||
        !macroMask[macroId] ||
        !Number.isInteger(delayBucket) ||
        DELAY_BUCKETS[delayBucket] === undefined ||
        !(delayMask[macroId] & (1 << delayBucket))
      )
        throw RangeError('Illegal macro or delay bucket');
      this.#executor.startMacro(state, macroId, DELAY_BUCKETS[delayBucket]);
      this.#decision = undefined;
    } else if (action) throw Error('Forced frame does not accept actions');
    return isFighting(state) ? this.#executor.nextWord(state) : 0;
  }
}
