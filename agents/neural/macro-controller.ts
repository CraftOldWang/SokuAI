/**
 * 【agents/neural/ 神经策略层】在逐帧仿真与不定长宏动作之间协调决策时机。
 * 环境和神经玩家共用特征写入、合法动作规划和按键执行逻辑。
 */

import {
  loadWorkerProtocolContract,
  type RecurrentSemantics,
  type MacroMasks,
  type MacroState,
} from '../../contracts/index.ts';
import { observationBuffer, obsDelayFrames } from '../../features/obs-delay.ts';
import type { BattleState } from '../../battle/types.ts';
import {
  FeatureWriter,
  createLayout,
  type FeatureBuffers,
  type FeatureLayout,
} from '../../features/index.ts';
import {
  createYoumuDecisionPlans,
  createCancelClock,
  createGenericMacroExecutor,
  createYoumuMacroExecutor,
  extractGenericMacroMasks,
  extractYoumuMacroMasks,
  planYoumuStaticFromState,
  hasGenericMacroDecision,
  hasYoumuMacroDecision,
  DELAY_BUCKETS,
  type MacroExecutor,
} from '../../macro/index.ts';
import type { AgentContext, FrameView } from '../frame-agent.ts';
import { isFighting } from '../../battle/queries/index.ts';
import { genericStaticMask } from '../../macro/planner/static/generic.ts';

export const defaultSemantics = Object.freeze(loadWorkerProtocolContract().recurrentSemantics);
export type PlannerMode = 'forecast' | 'static';
/** 宏编号与延迟桶下标配对，实际等待帧数查 DELAY_BUCKETS。 */
export interface MacroAction {
  readonly macroId: number;
  /** Index in DELAY_BUCKETS, as on the wire. */
  /** 协议传输的是 DELAY_BUCKETS 的下标，执行前查表换成有效帧数。 */
  readonly delayBucket: number;
}
/** 让特征布局、记忆规则和执行节奏匹配训练时的配置。 */
export interface MacroOptions {
  obsDelayFrames?: number;
  layout?: FeatureLayout;
  semantics?: RecurrentSemantics;
  macroMode?: 'generic' | 'youmu';
  charId?: number;
  youmuPlannerMode?: PlannerMode;
  opponentPlannerMode?: PlannerMode;
  onOutcome?: (state: BattleState, outcome: MacroState) => void;
  /** 蓄力和飞行使用 holdCadence，基础动作和续按前冲使用 basicHoldCadence。 */
  holdCadence?: number;
  basicHoldCadence?: number;
}
/** 同一决策点的观测和合法掩码，resetRecurrent 标记此前发生过记忆重置。 */
export interface Decision {
  readonly observation: FeatureBuffers;
  readonly masks: MacroMasks;
  readonly frame: number;
  readonly round: number;
  /** 为真时，消费这次决策前应按约定重置循环记忆。 */
  readonly resetRecurrent: boolean;
  readonly forced?: boolean;
  readonly roundReset?: boolean;
}
/** 让策略在无需选动作的帧也能按约定更新记忆。 */
export interface RecurrentObserver {
  /** 初始化时清空记忆，后续换回合仅在 resetOnRound 开启时重置。 */
  reset(semantics: RecurrentSemantics): void;
  /** forced 为真时只推进记忆，本帧由执行器接管。 */
  observe(observation: FeatureBuffers, forced: boolean): void;
}

// Both rollout and inference traverse exactly one controller tick per simulation frame.
/** 每帧先 inspect 再 word，把一次宏选择展开为多帧按键。 */
export class MacroController {
  readonly layout: FeatureLayout;
  readonly semantics: RecurrentSemantics;
  readonly #observer?: RecurrentObserver;
  readonly #context: AgentContext;
  readonly #clock = createCancelClock();
  readonly #delay;
  readonly #writer: FeatureWriter;
  readonly #generic: boolean;
  readonly #settings;
  #executor!: MacroExecutor;
  #round?: number;
  #pendingReset = true;
  #roundChanged = true;
  #view?: FrameView;
  #decision?: Decision;
  /** 绑定本方和特征布局，并通知观察器开始新的一局。 */
  constructor(context: AgentContext, options: MacroOptions = {}, observer?: RecurrentObserver) {
    this.#context = context;
    this.#delay = observationBuffer(options.obsDelayFrames);
    if (options.charId !== undefined && options.charId !== context.charId)
      throw Error('Recipe character mismatch');
    this.layout = options.layout ?? createLayout();
    this.#writer = new FeatureWriter(this.layout);
    this.semantics = options.semantics ?? defaultSemantics;
    this.#generic =
      (options.macroMode ?? (context.charId === 5 ? 'youmu' : 'generic')) === 'generic';
    if (!this.#generic && context.charId !== 5) throw Error('Youmu executor requires character 5');
    const plannerMode =
      (this.#generic ? options.opponentPlannerMode : options.youmuPlannerMode) ?? 'forecast';
    if (plannerMode !== 'forecast' && plannerMode !== 'static')
      throw RangeError('Invalid Youmu planner mode');
    this.#observer = observer;
    this.#observer?.reset(this.semantics);
    this.#settings = {
      side: context.side,
      data: context.data,
      charId: context.charId,
      plannerMode,
      onOutcome: options.onOutcome,
      decisionPlans:
        this.#generic || plannerMode === 'static' ? undefined : createYoumuDecisionPlans(),
      holdCadence: options.holdCadence,
      basicHoldCadence: options.basicHoldCadence,
      interruptOnOpponentAction: obsDelayFrames(options.obsDelayFrames) === 0,
      actionable: true,
      exactHold: true,
      v3: true,
      v4: true,
      v5: true,
    } as const;
  }
  #record({ state, hitHistory }: FrameView) {
    const age = this.#clock(state, this.#context.side);
    this.#delay?.push(state, hitHistory, age, this.#executor?.status());
    return age;
  }

  /** 复制三组特征数组，保留结果时不会被下一帧写入覆盖。 */
  observation(view: FrameView) {
    const { state, hitHistory } = view;
    const { side, data } = this.#context;
    const age = this.#record(view);
    const { dense, tokens, validityMask } = this.#writer.write({
      state,
      side,
      data,
      hitHistory,
      macroMode: this.#generic ? 'generic' : 'youmu',
      youmuPlannerMode: this.#settings.plannerMode,
      cancelContactAge: age,
      ...this.#delay?.view(),
    });
    return { dense: dense.slice(), tokens: tokens.slice(), validityMask: validityMask.slice() };
  }
  /** 截断可能落在换回合后的强制帧，首次决策尚未消费回合标记。 */
  finalObservation(view: FrameView) {
    return {
      ...this.observation(view),
      roundReset: this.#roundChanged || view.currentRound !== this.#round,
    };
  }
  /** 同一视图只处理一次，强制帧返回 undefined，按 observeForcedSpan 决定是否仍观察。 */
  inspect(view: FrameView): Decision | undefined {
    if (this.#view === view) return this.#decision;
    this.#view = view;
    this.#decision = undefined;
    const { state, currentRound, frame } = view;
    const settings = this.#settings;
    const { side } = settings;
    if (currentRound !== this.#round) {
      if (this.#round !== undefined && this.semantics.resetOnRound) {
        this.#observer?.reset(this.semantics);
        this.#pendingReset = true;
      }
      this.#roundChanged = true;
      this.#round = currentRound;
      this.#executor = this.#generic
        ? createGenericMacroExecutor(settings)
        : createYoumuMacroExecutor(settings);
    }
    this.#record(view);
    if (this.#executor.needsDecision(state)) {
      const masks = this.#generic
        ? settings.plannerMode === 'static'
          ? genericStaticMask(state, side, settings.data)
          : extractGenericMacroMasks(state, side, settings)
        : settings.plannerMode === 'static'
          ? planYoumuStaticFromState(state, side, settings.data, settings)
          : extractYoumuMacroMasks(state, side, settings);
      if ((this.#generic ? hasGenericMacroDecision : hasYoumuMacroDecision)(state, side, masks)) {
        const observation = this.observation(view);
        this.#decision = {
          observation,
          masks,
          frame,
          round: currentRound,
          resetRecurrent: this.#pendingReset,
          roundReset: this.#roundChanged,
        };
        this.#pendingReset = false;
        this.#roundChanged = false;
        this.#observer?.observe(observation, false);
        return this.#decision;
      }
    }
    if (this.semantics.observeForcedSpan && this.#observer)
      this.#observer.observe(this.observation(view), true);
  }
  /** 远端策略需要逐帧观察时，用唯一的占位动作标出执行器接管的帧。 */
  forcedDecision(view: FrameView): Decision {
    const mask = new Uint8Array(55);
    mask[0] = 1;
    const decision = {
      observation: this.observation(view),
      frame: view.frame,
      round: view.currentRound,
      masks: {
        macroMask: mask,
        delayMask: Uint16Array.from(mask),
        legalMacroCount: 1,
        isCancelContext: false,
      },
      forced: true,
      resetRecurrent: this.#pendingReset,
      roundReset: this.#roundChanged,
    };
    this.#pendingReset = this.#roundChanged = false;
    return decision;
  }
  /** 决策帧校验宏与延迟桶后启动执行，强制帧须省略 action。 */
  word(action?: MacroAction) {
    if (!this.#view) throw Error('Inspect a frame first');
    const { state } = this.#view;
    if (this.#decision) {
      if (!action) throw Error('Expected a macro decision');
      const { macroId, delayBucket } = action;
      const { macroMask, delayMask, plans } = this.#decision.masks;
      if (
        !Number.isInteger(macroId) ||
        !macroMask[macroId] ||
        !Number.isInteger(delayBucket) ||
        DELAY_BUCKETS[delayBucket] === undefined ||
        !(delayMask[macroId] & (1 << delayBucket))
      )
        throw RangeError('Illegal macro or delay bucket');
      this.#executor.startMacro(state, macroId, DELAY_BUCKETS[delayBucket], plans);
      this.#decision = undefined;
    } else if (action) throw Error('Forced frame does not accept actions');
    return isFighting(state) ? this.#executor.nextWord(state) : 0;
  }
}
