/**
 * 【env/ 对局编排层】管理单个玩家视角下的一局训练。
 * 每帧合并对手输入，调用仿真并把结果交给观察器和奖励项。
 */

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

/** 以本方席位解释一帧变化，可跨帧保存计分所需的状态。 */
export interface RewardTerm {
  /** 在新局首帧建立计分基线。 */
  reset?(initial: FrameView, side: Side): void;
  /** 返回当前帧对本方的奖励增量，各项相加得到帧奖励。 */
  reward(frame: FrameStep, side: Side): number;
}
/** 指定对手、帧数上限和额外结束条件，默认结束后自动重开。 */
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
/** 把双人仿真包装为单方提交按键的逐帧环境。 */
export class Episode {
  readonly #options: EpisodeOptions;
  #spec!: ResetSpec;
  #runtime!: GameRuntime;
  #side!: Side;
  #view!: FrameView;
  #elapsed = 0;
  #done = true;
  /** horizon 必须为正整数，按实际推进帧数计数。 */
  constructor(options: EpisodeOptions) {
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
  /** 自然结束优先于超时截断，自动重开后用 finalObservation 读取上一局末帧。 */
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
