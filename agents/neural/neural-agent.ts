/**
 * 【agents/neural/ 神经策略层】把模型推理和合法动作采样接入逐帧对局。
 * 宏控制器安排观察时机，后端打分后由执行器输出按键。
 */

import type { AgentContext, FrameAgent, FrameView } from '../frame-agent.ts';
import { createMacroRanking, makeRng, sampleMasked } from '../random.ts';
import {
  MacroController,
  type MacroOptions,
  type Decision,
  type MacroAction,
} from './macro-controller.ts';
import type { InferenceBackend, InferenceResult } from './backend.ts';
import { CYCLE_HAND, MACRO_COUNT, permitsParallelCycle } from '../../macro/vocabulary.ts';

/** 可分开调节宏和延迟的采样温度，并监听实际选择。 */
export interface NeuralOptions extends MacroOptions {
  id?: string;
  temperature?: number;
  delayTemperature?: number;
  rng?: () => number;
  /** 每局由采集端注入，区分规划和网络前向。 */
  profiler?: { p2MaskMs: number; p2NnMs: number };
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
  #rankGeneric?: () => number[];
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
    if (
      this.#options.macroMode === 'generic' &&
      !this.#options.onDecision &&
      this.#options.opponentPlannerMode !== 'static'
    ) {
      const rank = createMacroRanking(MACRO_COUNT, this.#options.temperature ?? 0, this.#random);
      this.#rankGeneric = () => rank(this.#result!.macroLogits);
    }
    this.#result = undefined;
    this.#controller = new MacroController(context, this.#options, {
      reset: (semantics) => this.#backend.reset(semantics),
      observe: (observation) => {
        const timer = this.#options.profiler;
        const start = timer ? performance.now() : 0;
        this.#result = this.#backend.infer(observation);
        if (timer) timer.p2NnMs += performance.now() - start;
      },
    });
  }
  /** 有决策时先选合法宏再选对应延迟，其余帧沿用执行计划。 */
  step(view: FrameView) {
    const controller = this.#controller;
    if (!controller) throw Error('Neural agent needs reset');
    const timer = this.#options.profiler;
    const start = timer ? performance.now() : 0;
    const previous = timer?.p2NnMs ?? 0;
    const decision = controller.inspect(view, this.#rankGeneric);
    if (timer) timer.p2MaskMs += Math.max(0, performance.now() - start - (timer.p2NnMs - previous));
    if (!decision) return controller.word();
    const { macroMask, delayMask } = decision.masks;
    const temp = this.#options.temperature ?? 0;
    const { macroLogits, delayLogits, cycleLogits } = this.#result!;
    const conditional = !!this.#options.cycleHead;
    const macroId = sampleMasked(
      macroLogits,
      (i) => !!macroMask[i] && (!conditional || i !== CYCLE_HAND),
      temp,
      this.#random,
    );
    const bits = delayMask[macroId];
    const delayStart = timer && bits !== 1 ? performance.now() : 0;
    const delayBucket =
      bits === 1
        ? 0
        : sampleMasked(
            typeof delayLogits === 'function' ? delayLogits(macroId) : delayLogits,
            (i) => !!(bits & (1 << i)),
            this.#options.delayTemperature ?? temp,
            this.#random,
          );
    if (timer && bits !== 1) timer.p2NnMs += performance.now() - delayStart;
    const cycle =
      conditional &&
      !!macroMask[CYCLE_HAND] &&
      permitsParallelCycle(macroId) &&
      sampleMasked([0, cycleLogits![macroId]], () => true, temp, this.#random) === 1;
    const action = cycle ? { macroId, delayBucket, cycle } : { macroId, delayBucket };
    this.#options.onDecision?.(decision, action);
    return controller.word(action);
  }
}
