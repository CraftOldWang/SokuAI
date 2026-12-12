/**
 * 【agents/neural/ 神经策略层】把模型推理和合法动作采样接入逐帧对局。
 * 宏控制器安排观察时机，后端打分后由执行器输出按键。
 */

import type { AgentContext, FrameAgent, FrameView } from '../frame-agent.ts';
import { makeRng, sampleMasked } from '../random.ts';
import {
  MacroController,
  type MacroOptions,
  type Decision,
  type MacroAction,
} from './macro-controller.ts';
import type { InferenceBackend, InferenceResult } from './backend.ts';

/** 可分开调节宏和延迟的采样温度，并监听实际选择。 */
export interface NeuralOptions extends MacroOptions {
  id?: string;
  temperature?: number;
  delayTemperature?: number;
  rng?: () => number;
  onDecision?: (decision: Decision, action: MacroAction) => void;
}
/** 为一方管理模型记忆、宏采样和强制执行帧。 */
export class NeuralFrameAgent implements FrameAgent {
  readonly id: string;
  readonly #backend: InferenceBackend;
  readonly #options: NeuralOptions;
  #controller?: MacroController;
  #result?: InferenceResult;
  #random!: () => number;
  /** 将推理后端与采样配置绑定到同一玩家。 */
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
  /** 重建宏控制器，把记忆重置和观测回调接到后端。 */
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
  /** 有决策时先选合法宏再选对应延迟，其余帧沿用执行计划。 */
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
