import { matchFinished } from '../battle/engine.ts';
import { isFighting } from '../battle/queries/index.ts';
import { deserializeBattleState } from '../battle/state.ts';
import type { GameRuntime } from '../battle/runtime.ts';
import type { BattleData, Side } from '../battle/types.ts';
import type { BattleEvent } from '../battle/events.ts';
import type { FrameAgent, FrameView } from '../agents/frame-agent.ts';
import type { MetricSink } from '../metrics/index.ts';

export interface FrameStep {
  before: FrameView;
  after: FrameView;
  inputs: readonly [number, number];
  events: readonly BattleEvent[];
}
export interface BattleObserver {
  reset?(view: FrameView): void;
  onEvent?(event: BattleEvent, frame: FrameStep): void;
  onFrame?(frame: FrameStep): void;
}
export type Pair = readonly [FrameAgent, FrameAgent];
export function frameView(runtime: GameRuntime, view = runtime.getView()): FrameView {
  return {
    ...view,
    state: runtime.getFrameState?.() ?? deserializeBattleState(runtime.saveSnapshot()),
  };
}
export function contextFor(view: FrameView, side: Side, data: BattleData, seed: number) {
  return { data, side, seed, charId: view.players[side].characterId };
}
export function advanceFrame(
  runtime: GameRuntime,
  before: FrameView,
  inputs: FrameStep['inputs'],
  agents: readonly FrameAgent[],
  observers: readonly BattleObserver[] = [],
  metrics?: MetricSink,
) {
  const result = runtime.step(...inputs);
  const after = frameView(runtime, result.view);
  const frame = { before, after, inputs, events: result.events };
  for (const e of result.engineEvents ?? []) for (const agent of agents) agent.event?.(e);
  for (const e of result.events) for (const observer of observers) observer.onEvent?.(e, frame);
  for (const observer of observers) observer.onFrame?.(frame);
  metrics?.increment('env.frames');
  return frame;
}
export interface RoundResult {
  frames: number;
  p1Hp: number;
  p2Hp: number;
  ko: boolean;
  score: number[];
}
export type MatchOptions = {
  runtime: GameRuntime;
  data: BattleData;
  seed: number;
  maxFrames?: number;
  matchFrameLimit?: number;
  singleRound?: boolean;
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
    pair[0].reset(contextFor(view, 0, data, roundSeed));
    pair[1].reset(contextFor(view, 1, data, roundSeed));
  }
  if (agents) reset(agents, seed);
  for (const observer of observers) observer.reset?.(view);
  function tick() {
    const a = agents?.[0].step(view) ?? 0,
      b = agents?.[1].step(view) ?? 0;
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
    if (options.makeRound) agents = undefined;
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
    while (!isFighting(view) && !matchFinished(view.state) && view.frame < matchFrameLimit) tick();
    if (matchFinished(view.state)) stop = 'match-complete';
  }
  return { inputPairs, finalFrame: view.frame, rounds, stop };
}
export const simulateMatch = runMatch;
