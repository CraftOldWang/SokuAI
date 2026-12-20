/**
 * 【env/ 对局编排层】把连续多帧合并成一次宏动作训练样本。
 * 宏控制器寻找决策点，Episode 逐帧计算奖励和结束条件。
 */

import { isFighting } from '../battle/queries/index.ts';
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
import { Episode, type EpisodeOptions, type StepTiming } from './episode.ts';
import { contextFor, type CompactView } from './match.ts';
import type { ResetSpec } from './reset/index.ts';
export type { Decision, MacroAction };
/** 末帧保存在 finalObservation，外部重置模式下 next 仅用于协议占位。 */
export interface DecisionTransition extends SemiMdpTransition<
  FeatureBuffers & { roundReset: boolean }
> {
  /** 自动重置时为新局的首个决策点。 */
  readonly next: Decision;
  readonly summary?: { doubleKO?: boolean; score: number; dealt: number; taken: number };
  readonly combat?: { fightingFrames: number; damageDealt: number; damageTaken: number };
}
/** 策略只在可选宏动作时交互，两次决策间隔可变。 */
export interface DecisionEnv {
  readonly timing?: StepTiming;
  readonly layout?: FeatureLayout;
  readonly semantics?: RecurrentSemantics;
  /** 从指定场景推进到首个可决策帧。 */
  reset(spec: ResetSpec): Decision;
  /** 执行一个合法的宏和延迟组合，返回这段时间的奖励及下一决策。 */
  step(action: MacroAction): DecisionTransition;
}
/** gamma 是每帧折现率，recurrent 可在强制帧更新策略记忆。 */
export type MacroEnvOptions = (
  | (Omit<EpisodeOptions, 'autoReset'> & { retainFrames?: true })
  | (Omit<EpisodeOptions<CompactView>, 'autoReset'> & { retainFrames: false })
) &
  MacroOptions & {
    gamma: number;
    recurrent?: RecurrentObserver;
    emitForced?: boolean;
    /** 课程采集器接管重置时，终局后等待下一次显式 reset。 */
    autoReset?: boolean;
  };

/** 按决策推进的半马尔可夫环境，内部保留每帧奖励的时间顺序。 */
export class MacroEnv implements DecisionEnv {
  readonly timing?: StepTiming;
  readonly layout: FeatureLayout;
  readonly semantics: RecurrentSemantics;
  readonly #options: MacroEnvOptions;
  readonly #episode: Episode;
  #spec!: ResetSpec;
  #forced = false;
  #dealt = 0;
  #taken = 0;
  #controller!: MacroController;
  /** 校验折现率在零到一之间，并统一控制器和环境的观测布局。 */
  constructor(options: MacroEnvOptions) {
    if (!(options.gamma >= 0 && options.gamma <= 1)) throw RangeError('Invalid gamma');
    this.timing = options.timing;
    this.layout = options.layout ?? createLayout();
    this.semantics = options.semantics ?? defaultSemantics;
    this.#options = { ...options, layout: this.layout, semantics: this.semantics };
    this.#episode = new Episode({ ...options, autoReset: false });
  }
  #inspect() {
    const view = this.#episode.view;
    const start = this.timing ? performance.now() : 0;
    const decision = this.#controller.inspect(view);
    if (this.timing) this.timing.p1PlanMs += performance.now() - start;
    this.#forced = !decision && !!this.#options.emitForced && this.semantics.observeForcedSpan;
    return this.#forced ? this.#controller.forcedDecision(view) : decision;
  }
  /** 跳过开局硬直等无人决策的帧，首个决策前就结束会报错。 */
  reset(spec: ResetSpec): Decision {
    const episode = this.#episode;
    const initial = episode.reset(spec);
    this.#spec = spec;
    this.#dealt = this.#taken = 0;
    const context = contextFor(initial, episode.side, this.#options.data, spec.seed);
    this.#controller = new MacroController(context, this.#options, this.#options.recurrent);
    // A snapshot may start in hitstop. No policy action owns this leading span.
    for (;;) {
      const decision = this.#inspect();
      if (decision) return decision;
      if (episode.step(this.#controller.word()).finalObservation)
        throw Error('Episode ended before first decision');
    }
  }
  /** 逐帧折现累加奖励，经过 dt 帧后折现为 gamma^dt，终止置零，截断保留重置前的 finalObservation。 */
  step(action: MacroAction): DecisionTransition {
    if (!this.#controller) throw Error('Decision environment needs reset');
    const { gamma, timing } = this.#options;
    if (timing) timing.advanceMs = timing.p1PlanMs = timing.p2MaskMs = timing.p2NnMs = 0;
    let reward = 0,
      durationFrames = 0;
    const combat = { fightingFrames: 0, damageDealt: 0, damageTaken: 0 };
    for (;;) {
      const word = this.#controller.word(
        durationFrames === 0 && !this.#forced ? action : undefined,
      );
      const before = this.#episode.view;
      const fighting = isFighting(before);
      const side = this.#episode.side;
      const tick = this.#episode.step(word);
      const after = tick.observation;
      const taken = Math.max(0, before.players[side].hp - after.players[side].hp);
      const dealt = Math.max(0, before.players[1 - side].hp - after.players[1 - side].hp);
      this.#taken += taken;
      this.#dealt += dealt;
      if (fighting) {
        combat.fightingFrames++;
        combat.damageTaken += taken;
        combat.damageDealt += dealt;
      }
      reward += gamma ** durationFrames * tick.reward;
      durationFrames++;
      const { terminated, truncated } = tick;
      // Encode before resetting either the world or the cancel clock.
      const finalObservation = tick.finalObservation
        ? this.#controller.finalObservation(tick.finalObservation)
        : null;
      const summary = finalObservation
        ? {
            doubleKO: after.players.every((p) => p.hp <= 0),
            score: terminated
              ? after.players[side].roundsWon - after.players[1 - side].roundsWon
              : 0,
            dealt: this.#dealt,
            taken: this.#taken,
          }
        : undefined;
      const next = !finalObservation
        ? this.#inspect()
        : this.#options.autoReset === false
          ? this.#controller.forcedDecision(after)
          : this.reset(this.#spec);
      if (next)
        return {
          reward,
          durationFrames,
          discount: terminated ? 0 : gamma ** durationFrames,
          terminated,
          truncated,
          finalObservation,
          summary,
          combat,
          next,
        };
    }
  }
}
