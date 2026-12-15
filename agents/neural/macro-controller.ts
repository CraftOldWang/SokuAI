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
import type { BattleState } from '../../battle/types.ts';
import { INPUT_BITS } from '../../battle/constants/common.ts';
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
  createLazyPlanSession,
  isKnownForcedTick,
  MACRO_COUNT,
  createYoumuMacroExecutor,
  extractGenericMacroMasks,
  extractYoumuMacroMasks,
  planYoumuStaticFromState,
  hasGenericMacroDecision,
  hasYoumuMacroDecision,
  DELAY_BUCKETS,
  CYCLE_HAND,
  permitsParallelCycle,
  restrictCyclePulse,
  type MacroExecutor,
} from '../../macro/index.ts';
import type { AgentContext, FrameView } from '../frame-agent.ts';
import { isFighting } from '../../battle/queries/index.ts';
import { genericStaticMask } from '../../macro/planner/static/generic.ts';
import { attemptedWords } from '../../macro/planner/static/youmu-rules.ts';

export const defaultSemantics = Object.freeze(loadWorkerProtocolContract().recurrentSemantics);
export type PlannerMode = 'forecast' | 'static';
/** 宏编号与延迟桶下标配对，实际等待帧数查 DELAY_BUCKETS。 */
export interface MacroAction {
  readonly macroId: number;
  /** Index in DELAY_BUCKETS, as on the wire. */
  /** 协议传输的是 DELAY_BUCKETS 的下标，执行前查表换成有效帧数。 */
  readonly delayBucket: number;
  readonly cycle?: boolean;
}
/** 让特征布局、记忆规则和执行节奏匹配训练时的配置。 */
export interface MacroOptions {
  layout?: FeatureLayout;
  semantics?: RecurrentSemantics;
  macroMode?: 'generic' | 'youmu';
  charId?: number;
  youmuPlannerMode?: PlannerMode;
  opponentPlannerMode?: PlannerMode;
  onOutcome?: (state: BattleState, outcome: MacroState) => void;
  /** 其他持续动作的节奏。基础动作和续按前冲每帧结束。 */
  holdCadence?: number;
  basicHoldCadence?: number;
  cycleHead?: boolean;
  /** 实验开关。保留决策时机和延迟选择，让策略也能尝试原掩码外的主动作。 */
  unmaskPrimary?: boolean;
}
/** 同一决策点的观测和合法掩码，resetRecurrent 标记此前发生过记忆重置。 */
export interface Decision {
  readonly observation: FeatureBuffers;
  readonly masks: MacroMasks;
  readonly plannedMask?: Uint8Array;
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
  readonly #writer: FeatureWriter;
  readonly #generic: boolean;
  readonly #settings;
  #executor!: MacroExecutor;
  #round?: number;
  #pendingReset = true;
  #roundChanged = true;
  #view?: FrameView;
  #decision?: Decision;
  #attempt: number[] = [];
  /** 绑定本方和特征布局，并通知观察器开始新的一局。 */
  constructor(context: AgentContext, options: MacroOptions = {}, observer?: RecurrentObserver) {
    this.#context = context;
    if (options.charId !== undefined && options.charId !== context.charId)
      throw Error('Recipe character mismatch');
    this.layout = options.layout ?? createLayout();
    this.#writer = new FeatureWriter(this.layout);
    this.semantics = options.semantics ?? defaultSemantics;
    this.#generic =
      (options.macroMode ?? (context.charId === 5 ? 'youmu' : 'generic')) === 'generic';
    if (!this.#generic && context.charId !== 5) throw Error('Youmu executor requires character 5');
    if (options.cycleHead && this.#generic) throw Error('Conditional cycling requires Youmu');
    const plannerMode =
      (this.#generic ? options.opponentPlannerMode : options.youmuPlannerMode) ?? 'forecast';
    if (plannerMode !== 'forecast' && plannerMode !== 'static')
      throw RangeError('Invalid Youmu planner mode');
    if (options.unmaskPrimary && (!options.cycleHead || plannerMode !== 'static'))
      throw Error('Primary attempts require a static conditional Youmu policy');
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
      cycleHead: options.cycleHead ?? false,
      unmaskPrimary: !!options.unmaskPrimary,
      actionable: true,
      exactHold: true,
      v3: true,
      v4: true,
      v5: true,
    } as const;
  }
  /** 复制三组特征数组，保留结果时不会被下一帧写入覆盖。 */
  observation({ state, hitHistory }: FrameView) {
    const { side, data } = this.#context;
    const { dense, tokens, validityMask } = this.#writer.write({
      state,
      side,
      data,
      hitHistory,
      macroMode: this.#generic ? 'generic' : 'youmu',
      youmuPlannerMode: this.#settings.plannerMode,
      cancelContactAge: this.#clock(state, side),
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
  inspect(view: FrameView, rankGeneric?: () => number[]): Decision | undefined {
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
      this.#attempt.length = 0;
      this.#executor = this.#generic
        ? createGenericMacroExecutor(settings)
        : createYoumuMacroExecutor(settings);
    }
    this.#clock(state, side);
    if (this.#attempt.length && !isFighting(state)) this.#attempt.length = 0;
    if (!this.#attempt.length && this.#executor.needsDecision(state)) {
      let observation: FeatureBuffers | undefined;
      let masks: MacroMasks | undefined;
      if (this.#generic && settings.plannerMode === 'forecast' && rankGeneric) {
        // 冻结对手无需把完整掩码发回 Python。先确认有决策，再对得分最高的候选逐个仿真。
        if (!isKnownForcedTick(state, side, settings.charId, settings.data)) {
          using session = createLazyPlanSession(state, side, settings);
          // 纯规则陪练只需输出按键。等待只持续一帧，和强制帧的空输入相同。
          // 神经策略须先确定决策点再推进记忆，训练采样也始终保留完整掩码。
          const inputOnly =
            !this.#observer &&
            !settings.onOutcome &&
            settings.basicHoldCadence === 1 &&
            settings.holdCadence === 1;
          const preferred = inputOnly ? rankGeneric().find(session.planSingleMacro) : undefined;
          if (preferred !== 0 && session.hasDecision(preferred)) {
            observation = this.observation(view);
            this.#observer?.observe(observation, false);
            const m = preferred ?? rankGeneric().find(session.planSingleMacro);
            if (m === undefined) throw Error('Missing legal generic macro');
            const selected = session.completeMacro(m);
            const macroMask = new Uint8Array(MACRO_COUNT),
              delayMask = new Uint8Array(MACRO_COUNT);
            macroMask[m] = 1;
            delayMask[m] = selected.bits;
            masks = { macroMask, delayMask, isCancelContext: selected.cancel, legalMacroCount: 1 };
          }
        }
      } else {
        masks = this.#generic
          ? settings.plannerMode === 'static'
            ? genericStaticMask(state, side, settings.data)
            : extractGenericMacroMasks(state, side, settings)
          : settings.plannerMode === 'static'
            ? planYoumuStaticFromState(state, side, settings.data, settings)
            : extractYoumuMacroMasks(state, side, settings);
        if (settings.cycleHead) restrictCyclePulse(state, side, masks, settings.decisionPlans);
        if (!(this.#generic ? hasGenericMacroDecision : hasYoumuMacroDecision)(state, side, masks))
          masks = undefined;
      }
      if (masks) {
        if (!observation) {
          observation = this.observation(view);
          this.#observer?.observe(observation, false);
        }
        let plannedMask: Uint8Array | undefined;
        if (settings.unmaskPrimary) {
          plannedMask = masks.macroMask;
          const macroMask = new Uint8Array(MACRO_COUNT).fill(1);
          macroMask[CYCLE_HAND] = plannedMask[CYCLE_HAND];
          const delayMask = masks.delayMask.slice();
          for (let m = 0; m < MACRO_COUNT; m++)
            if (!plannedMask[m] && m !== CYCLE_HAND) delayMask[m] = 1;
          masks = {
            ...masks,
            macroMask,
            delayMask,
            legalMacroCount: MACRO_COUNT - 1 + macroMask[CYCLE_HAND],
          };
        }
        this.#decision = {
          observation,
          masks,
          ...(plannedMask ? { plannedMask } : {}),
          frame,
          round: currentRound,
          resetRecurrent: this.#pendingReset,
          roundReset: this.#roundChanged,
        };
        this.#pendingReset = false;
        this.#roundChanged = false;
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
      masks: { macroMask: mask, delayMask: mask, legalMacroCount: 1, isCancelContext: false },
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
      const { macroId, delayBucket, cycle } = action;
      const { macroMask, delayMask, plans } = this.#decision.masks;
      if (
        (this.#settings.cycleHead && macroId === CYCLE_HAND) ||
        (cycle &&
          (!this.#settings.cycleHead || !macroMask[CYCLE_HAND] || !permitsParallelCycle(macroId)))
      )
        throw RangeError('Illegal conditional cycle');
      if (
        !Number.isInteger(macroId) ||
        !macroMask[macroId] ||
        !Number.isInteger(delayBucket) ||
        DELAY_BUCKETS[delayBucket] === undefined ||
        !(delayMask[macroId] & (1 << delayBucket))
      )
        throw RangeError('Illegal macro or delay bucket');
      if (this.#decision.plannedMask && !this.#decision.plannedMask[macroId]) {
        const p = state.players[this.#settings.side];
        this.#attempt = attemptedWords(macroId, p.direction, !p.airborne, p.prevWord);
      } else this.#executor.startMacro(state, macroId, DELAY_BUCKETS[delayBucket], plans);
      this.#decision = undefined;
    } else if (action) throw Error('Forced frame does not accept actions');
    if (!isFighting(state)) return 0;
    const word = this.#attempt.length ? this.#attempt.shift()! : this.#executor.nextWord(state);
    return action?.cycle ? word | INPUT_BITS.CHANGE_CARD : word;
  }
}
