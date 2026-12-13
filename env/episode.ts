/**
 * 【env/ 对局编排层】管理单个玩家视角下的一局训练。
 * 每帧合并对手输入，调用仿真并把结果交给观察器和奖励项。
 */

import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { isFighting } from '../battle/queries/index.ts';
import type { BattleData, Side } from '../battle/types.ts';
import type { MetricSink } from '../metrics/index.ts';
import type { FrameAgent, FrameView } from '../agents/frame-agent.ts';
import {
  advanceFrame,
  borrowedFrame,
  type CompactView,
  contextFor,
  frameView,
  type BattleObserver,
  type FrameStep,
} from './match.ts';
import { resetBattle, type ResetSpec } from './reset/index.ts';

/** 以本方席位解释一帧变化，可跨帧保存计分所需的状态。 */
export interface RewardTerm<B extends FrameView | CompactView = FrameView> {
  /** 在新局首帧建立计分基线。 */
  reset?(initial: FrameView, side: Side): void;
  /** 返回当前帧对本方的奖励增量，各项相加得到帧奖励。 */
  reward(frame: FrameStep<B>, side: Side): number;
}
/** 每个环境独享计时器，按宏决策清零。神经网络前向与对手选招分别计时。 */
export interface StepTiming {
  advanceMs: number;
  p1PlanMs: number;
  p2MaskMs: number;
  p2NnMs: number;
}
/** 指定对手、帧数上限和额外结束条件，默认结束后自动重开。 */
export interface EpisodeOptions<B extends FrameView | CompactView = FrameView> {
  data: BattleData;
  opponent: FrameAgent;
  timing?: StepTiming;
  /** 神经对手自带规划和前向计时，脚本对手以完整选招耗时计入规划。 */
  profiledOpponent?: boolean;
  horizon: number;
  observers?: readonly BattleObserver<B>[];
  rewards?: readonly RewardTerm<B>[];
  metrics?: MetricSink;
  terminate?: (frame: FrameStep<B>, side: Side) => boolean;
  autoReset?: boolean;
}
export type EpisodeConfig =
  | (EpisodeOptions & { retainFrames?: true })
  | (EpisodeOptions<CompactView> & { retainFrames: false });
/** 把双人仿真包装为单方提交按键的逐帧环境。 */
export class Episode {
  readonly #options: EpisodeConfig;
  #spec!: ResetSpec;
  #runtime!: LocalSimulatorRuntime;
  #side!: Side;
  #view!: FrameView;
  #elapsed = 0;
  #done = true;
  /** horizon 必须为正整数，按实际推进帧数计数。 */
  constructor(options: EpisodeConfig) {
    if (!Number.isSafeInteger(options.horizon) || options.horizon < 1)
      throw RangeError('Invalid frame horizon');
    this.#options = options;
  }
  /** 当前可供策略观察的帧，自动重开后指向新局。 */
  get view() {
    return this.#view;
  }
  /** 当前受控玩家的固定席位，由开局配置或快照决定。 */
  get side() {
    return this.#side;
  }
  /** 按场景创建战局并重置对手、观察器和奖励项，返回初始帧。 */
  reset(spec: ResetSpec) {
    const { data, metrics, opponent, observers, rewards } = this.#options;
    const { state, side } = resetBattle(data, spec);
    this.#runtime = new LocalSimulatorRuntime(
      state,
      data,
      metrics,
      undefined,
      this.#options.retainFrames ?? true,
    );
    this.#spec = spec;
    this.#side = side;
    this.#elapsed = 0;
    this.#done = false;
    const initial = (this.#view =
      this.#options.retainFrames === false
        ? borrowedFrame(this.#runtime)
        : frameView(this.#runtime));
    opponent.reset(contextFor(initial, side === 0 ? 1 : 0, data, spec.seed));
    for (const o of observers ?? []) o.reset?.(initial);
    for (const term of rewards ?? []) term.reset?.(initial, side);
    return initial;
  }
  /** 自然结束优先于超时截断，自动重开后用 finalObservation 读取上一局末帧。 */
  step(input: number) {
    if (this.#done) throw Error('Episode needs reset');
    const options = this.#options;
    const { opponent, timing, profiledOpponent } = options;
    const start = timing && !profiledOpponent ? performance.now() : 0;
    const other = opponent.step(this.#view);
    if (timing && !profiledOpponent) timing.p2MaskMs += performance.now() - start;
    const inputs: FrameStep['inputs'] = !isFighting(this.#view)
      ? [0, 0]
      : this.#side === 0
        ? [input, other]
        : [other, input];
    if (options.retainFrames === false) {
      // The projection already contains stable HP, action, pose and round scalars.
      const { state: _borrowed, ...previous } = this.#view;
      return this.#tick({ ...previous, state: previous }, inputs, options, true);
    }
    return this.#tick(this.#view, inputs, options, false);
  }

  #tick<B extends FrameView | CompactView>(
    before: B,
    inputs: FrameStep['inputs'],
    options: EpisodeOptions<B>,
    borrow: boolean,
  ) {
    const { opponent, observers, rewards, metrics, horizon, terminate, autoReset = true } = options;
    const start = options.timing ? performance.now() : 0;
    const frame = advanceFrame(
      this.#runtime,
      before,
      inputs,
      [opponent],
      observers,
      metrics,
      borrow ? (view) => borrowedFrame(this.#runtime, view) : undefined,
    );
    if (options.timing) options.timing.advanceMs += performance.now() - start;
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
