/**
 * 【battle/ 仿真防腐层】封装一场对局的推进、分支与恢复。
 * 环境提交双方输入，运行时调引擎并返回帧视图和战斗事件。
 */

import { NoopMetricSink, type MetricSink } from '../metrics/index.ts';
import type {
  BattleData,
  BattleState,
  InputWord,
  BattleStats,
  BattleEvent as EngineEvent,
} from '../types/soku.d.ts';
import { advanceFrame, replayStepper } from './core/advance-frame.mjs';
import {
  captureBattleEventState,
  extractBattleEvents,
  type BattleEvent,
  type BattleEventState,
} from './events.ts';
import {
  cloneBattleState,
  deserializeBattleState,
  serializeBattleState,
  type BattleSnapshot,
} from './state.ts';
import { createBattleView, type BattleView } from './view.ts';

/** 同一步推进后的视图和事件，产生原始记录时附带 engineEvents。 */
export interface StepResult {
  view: BattleView;
  events: readonly BattleEvent[];
  engineEvents?: readonly EngineEvent[];
}

/** 让对局循环通过统一接口推进仿真或从同一局面分叉。 */
export interface GameRuntime {
  /** 按 P1、P2 顺序提交同帧按键，返回推进后的结果。 */
  step(p1Input: InputWord, p2Input: InputWord): StepResult;
  /** 从当前帧分出可独立推进的战局。 */
  clone(): GameRuntime;
  /** 返回可跨帧保存的轻量观察结果。 */
  getView(): BattleView;
  /** Optional fast path for consumers needing full frame data. */
  /** 需要完整帧数据的规划器可通过此可选入口读取。 */
  getFrameState?(): BattleState;
  /** 保存足以继续推进的状态，供稍后回到当前帧。 */
  saveSnapshot(): BattleSnapshot;
  /** 用快照替换当前进度并返回恢复后的视图。 */
  loadSnapshot(snapshot: BattleSnapshot): BattleView;
}

function validateInput(word: InputWord, name: string) {
  if (!Number.isInteger(word) || word < 0 || word > 0xffff) {
    throw new RangeError(`${name} must be an unsigned 16-bit input word`);
  }
}

/** Takes ownership of the supplied state. Branches share only match data and the metric sink. */
/** 接管传入的可变状态，分支各自推进并复用对局数据和指标接收器。 */
export class LocalSimulatorRuntime implements GameRuntime {
  #state: BattleState;
  #advance: ReturnType<typeof replayStepper>;
  readonly #data: BattleData;
  readonly #metrics?: MetricSink;
  readonly #before: BattleEventState;
  readonly #raw: EngineEvent[] = [];

  readonly #stats?: BattleStats;
  readonly #retainFrames: boolean;
  /** 默认原地推进，retainFrames 开启时每步保留独立帧。 */
  constructor(
    state: BattleState,
    data: BattleData,
    metrics?: MetricSink,
    stats?: BattleStats,
    retainFrames = false,
  ) {
    this.#stats = stats;
    this.#retainFrames = retainFrames;
    this.#state = state;
    this.#data = data;
    this.#metrics = metrics instanceof NoopMetricSink ? undefined : metrics;
    this.#before = captureBattleEventState(state);
    this.#advance = this.#bind(state);
  }

  #bind(state: BattleState) {
    const stats: BattleStats = {
      event: (event) => {
        this.#raw.push(event);
        this.#stats?.event(event);
      },
    };
    if (this.#retainFrames)
      return (a: InputWord, b: InputWord) =>
        (this.#state = advanceFrame(this.#state, a, b, this.#data, { stats }));
    return replayStepper(state, this.#data, stats);
  }

  /** 校验双方 16 位按键，复用前帧缓冲区提取事件并按需统计耗时。 */
  step(p1Input: InputWord, p2Input: InputWord): StepResult {
    validateInput(p1Input, 'p1Input');
    validateInput(p2Input, 'p2Input');
    const start = this.#metrics ? performance.now() : 0;
    captureBattleEventState(this.#state, this.#before);
    this.#raw.length = 0;
    this.#advance(p1Input, p2Input);
    const events = extractBattleEvents(this.#before, this.#state, this.#raw);
    const view = this.getView();
    this.#metrics?.observe('battle.step_ms', performance.now() - start);
    return this.#raw.length ? { view, events, engineEvents: this.#raw.slice() } : { view, events };
  }

  /** 深复制战局并重新绑定推进器，分支可尝试不同输入。 */
  clone(): LocalSimulatorRuntime {
    return new LocalSimulatorRuntime(
      cloneBattleState(this.#state),
      this.#data,
      this.#metrics,
      this.#stats,
      this.#retainFrames,
    );
  }

  /** 从当前状态投影出稳定的双人视图。 */
  getView(): BattleView {
    return createBattleView(this.#state);
  }

  /** 仅供当前 tick 读取，下一步会原地修改。需保留的字段用稳定的 BattleView。 */
  borrowFrameState(): BattleState {
    return this.#state;
  }

  /** 默认复制完整状态，保留帧模式下直接返回当前帧，调用方应只读使用。 */
  getFrameState(): BattleState {
    return this.#retainFrames ? this.#state : cloneBattleState(this.#state);
  }

  /** 将当前战局连同随机数进度编码成字符串。 */
  saveSnapshot(): BattleSnapshot {
    return serializeBattleState(this.#state);
  }

  /** 解码后重新绑定推进器，下一步从恢复的状态继续。 */
  loadSnapshot(snapshot: BattleSnapshot): BattleView {
    const state = deserializeBattleState(snapshot);
    this.#advance = this.#bind(state);
    this.#state = state;
    return this.getView();
  }
}
