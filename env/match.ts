/**
 * 【env/ 对局编排层】驱动双方玩家完成逐帧对战和回合结算。
 * 连接运行时、玩家和观察器，保留可供回放的双方按键序列。
 */

import { matchFinished } from '../battle/engine.ts';
import { hitHistory, isFighting } from '../battle/queries/index.ts';
import { deserializeBattleState } from '../battle/state.ts';
import type { BattleView } from '../battle/view.ts';
import type { GameRuntime, LocalSimulatorRuntime } from '../battle/runtime.ts';
import type { BattleData, Side } from '../battle/types.ts';
import type { BattleEvent } from '../battle/events.ts';
import type { FrameAgent, FrameView } from '../agents/frame-agent.ts';
import type { MetricSink } from '../metrics/index.ts';

/** 同一仿真步的前后视图、双人输入与事件，供奖励和分析共用。 */
export type CompactView = BattleView & { readonly state: BattleView };
export interface FrameStep<B extends BattleView = FrameView> {
  before: B;
  after: FrameView;
  inputs: readonly [number, number];
  events: readonly BattleEvent[];
}
/** 跟随对局生命周期监听战斗事件或完整帧。 */
export interface BattleObserver<B extends BattleView = FrameView> {
  /** 以开局视图初始化本场统计。 */
  reset?(view: FrameView): void;
  /** 对本帧每个战斗事件调用一次，附带前后视图。 */
  onEvent?(event: BattleEvent, frame: FrameStep<B>): void;
  /** 本帧所有事件分发后调用一次，无事件的帧也会收到。 */
  onFrame?(frame: FrameStep<B>): void;
}
/** 固定按 P1、P2 排列的玩家组合。 */
export type Pair = readonly [FrameAgent, FrameAgent];
/** 为轻量视图附上规划器所需的完整战局状态。 */
export function frameView(runtime: GameRuntime, view = runtime.getView()): FrameView {
  return {
    ...view,
    state: runtime.getFrameState?.() ?? deserializeBattleState(runtime.saveSnapshot()),
  };
}
/** 从席位确定角色，并把本场数据和种子交给玩家。 */
export function contextFor(view: FrameView, side: Side, data: BattleData, seed: number) {
  return { data, side, seed, charId: view.players[side].characterId };
}
/** 完整状态只在本帧有效，投影字段仍可跨帧读取。 */
export function borrowedFrame(runtime: LocalSimulatorRuntime, view = runtime.getView()): FrameView {
  return { ...view, state: runtime.borrowFrameState() };
}

/** 推进后先向玩家回传原始事件，再按事件和整帧的顺序通知观察器。 */
export function advanceFrame<B extends BattleView & Pick<FrameView, 'hitHistory'>>(
  runtime: GameRuntime,
  before: B,
  inputs: FrameStep['inputs'],
  agents: readonly FrameAgent[],
  observers: readonly BattleObserver<B>[] = [],
  metrics?: MetricSink,
  readView: (view: BattleView) => FrameView = (view) => frameView(runtime, view),
) {
  // 首帧先取标量，借用的 state 会在 step 期间被原地改写。
  const history = before.hitHistory ?? hitHistory(readView(before).state);
  const result = runtime.step(...inputs);
  const next = readView(result.view);
  const after = { ...next, hitHistory: hitHistory(next.state, history, result.events) };
  const frame = { before, after, inputs, events: result.events };
  for (const e of result.engineEvents ?? []) for (const agent of agents) agent.event?.(e);
  for (const e of result.events) for (const observer of observers) observer.onEvent?.(e, frame);
  for (const observer of observers) observer.onFrame?.(frame);
  metrics?.increment('env.frames');
  return frame;
}
/** 记录该回合的帧数、是否击倒及双方比分。 */
export interface RoundResult {
  frames: number;
  p1Hp: number;
  p2Hp: number;
  ko: boolean;
  score: number[];
}
/** 选择固定玩家或逐回合工厂，并分别限制回合与整场的运行时间。 */
export type MatchOptions = {
  runtime: GameRuntime;
  data: BattleData;
  seed: number;
  maxFrames?: number;
  matchFrameLimit?: number;
  singleRound?: boolean;
  /** 工厂返回的常驻玩家在回合间继续观察，仅在开局 reset 一次。 */
  keepAcrossRounds?: readonly [boolean, boolean];
  postRoundFrames?: number;
  observers?: readonly BattleObserver[];
  metrics?: MetricSink;
  beforeFrame?: (view: FrameView) => void;
  onRoundEnd?: (round: RoundResult) => void;
} & (
  | { agents: Pair; makeRound?: never }
  | { agents?: never; makeRound: (seed: number) => Pair | Promise<Pair> }
);

/** Fixed agents keep their recurrent history across rounds. Legacy callers may supply round factories. */
/** 固定玩家跨回合复用实例，返回逐帧按键、各回合结果和停止原因。 */
export async function runMatch(options: MatchOptions) {
  const {
    runtime,
    data,
    seed,
    observers = [],
    metrics,
    maxFrames = 25000,
    matchFrameLimit = 25000,
  } = options;
  let view = frameView(runtime);
  const inputPairs: [number, number][] = [];
  const rounds: RoundResult[] = [];
  let stop = 'safety-cap';
  let agents = options.agents;
  function reset(pair: Pair, roundSeed: number) {
    for (const side of [0, 1] as const) {
      if (!rounds.length || !options.keepAcrossRounds?.[side])
        pair[side].reset(contextFor(view, side, data, roundSeed));
    }
  }
  if (agents) reset(agents, seed);
  for (const observer of observers) observer.reset?.(view);
  function tick(intermission = false) {
    const active = (side: Side) =>
      !options.makeRound || !intermission || options.keepAcrossRounds?.[side];
    const a = active(0) ? (agents?.[0].step(view) ?? 0) : 0,
      b = active(1) ? (agents?.[1].step(view) ?? 0) : 0;
    const inputs: [number, number] = isFighting(view) ? [a, b] : [0, 0];
    options.beforeFrame?.(view);
    const { after } = advanceFrame(runtime, view, inputs, agents ?? [], observers, metrics);
    if (after.inputIndex > view.inputIndex) inputPairs.push(inputs);
    view = after;
  }
  for (let i = 0; i < 900 && !isFighting(view) && view.frame < matchFrameLimit; i++) tick();
  if (!isFighting(view) && view.frame < matchFrameLimit)
    throw Error('Match did not reach the fighting phase');
  while (view.frame < matchFrameLimit && !matchFinished(view.state)) {
    if (options.makeRound) {
      const roundSeed = seed + rounds.length * 1000;
      agents = await options.makeRound(roundSeed);
      reset(agents, roundSeed);
    }
    let frames = 0;
    while (isFighting(view) && frames < maxFrames && view.frame < matchFrameLimit) {
      tick();
      frames++;
    }
    const ko = !isFighting(view);
    const round = {
      frames,
      p1Hp: view.players[0].hp,
      p2Hp: view.players[1].hp,
      ko,
      score: view.players.map((p) => p.roundsWon),
    };
    rounds.push(round);
    options.onRoundEnd?.(round);
    metrics?.observe('env.round_frames', frames);
    if (options.makeRound && !options.keepAcrossRounds) agents = undefined;
    if (!ko) {
      if (frames === maxFrames) stop = 'round-frame-limit';
      break;
    }
    if (options.singleRound) {
      for (let i = 0; i < (options.postRoundFrames ?? 0) && view.frame < matchFrameLimit; i++)
        tick();
      stop = 'single-round-ko';
      break;
    }
    while (!isFighting(view) && !matchFinished(view.state) && view.frame < matchFrameLimit)
      tick(true);
    if (matchFinished(view.state)) stop = 'match-complete';
  }
  return { inputPairs, finalFrame: view.frame, rounds, stop };
}
export const simulateMatch = runMatch;
