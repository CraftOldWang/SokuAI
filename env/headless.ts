/**
 * 【env/ 对局编排层】提供无需画面的双人逐帧对局入口。
 * 调用方提交两份按键，环境借助本地仿真保留近期观测和存档。
 */

import type { BattleState } from '../battle/types.ts';
// 链路 1｜无界面对战入口。reset 建立对局，step 接收双方各一个 16 位输入字，observe 可读取最近的观测。
import { loadMatchData, startMatch } from '../battle/engine.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { deserializeBattleState } from '../battle/state.ts';

function nonNegativeInteger(value: number, name: string) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative integer`);
  }
}

function project(
  { frame, inputIndex, matchState, players }: ReturnType<LocalSimulatorRuntime['getView']>,
  inputs: [number, number] | null = null,
) {
  return {
    frame,
    inputIndex,
    matchState,
    inputs,
    players: players.map(
      ({ characterId, positionX, positionY, direction, actionId, hp, hitstop }) => ({
        characterId,
        positionX,
        positionY,
        direction,
        actionId,
        hp,
        hitstop,
      }),
    ),
  };
}

/** 按双方角色加载资源，historyFrames 限制可回看的帧数，存档句柄仅在本环境有效。 */
export async function createHeadlessEnv({
  historyFrames = 120,
  character1 = 0,
  character2 = 5,
} = {}) {
  nonNegativeInteger(historyFrames, 'historyFrames');
  const data = await loadMatchData(character1, character2);
  const checkpoints = new WeakMap();
  let state: BattleState;
  let history: ReturnType<typeof project>[];
  let runtime: LocalSimulatorRuntime;

  function requireState() {
    if (!state) throw new Error('Call reset() before using the environment');
  }

  /** 回看指定帧数之前的观测副本，零为当前帧，超出历史返回 null。 */
  function observe(framesAgo = 0) {
    requireState();
    nonNegativeInteger(framesAgo, 'framesAgo');
    return structuredClone(history.at(-1 - framesAgo) ?? null);
  }

  /** 按种子和场地重新开局，用初始观测替换历史。 */
  function reset({ seed = 7, stageId = 14 } = {}) {
    nonNegativeInteger(seed, 'seed');
    nonNegativeInteger(stageId, 'stageId');
    state = startMatch(data, character1, seed, stageId, character2);
    runtime = new LocalSimulatorRuntime(state, data);
    history = [project(runtime.getView())];
    return observe();
  }

  /** 按 P1、P2 顺序推进一帧，省略的输入按松开全部按键处理。 */
  function step(p1Input = 0, p2Input = 0) {
    requireState();
    const { view } = runtime.step(p1Input, p2Input);
    history.push(project(view, [p1Input, p2Input]));
    if (history.length - 1 > historyFrames) history.shift();
    return observe();
  }

  // Opaque in-memory handle, reusable within this environment.
  /** 保存战局和可回看的历史，返回仅本环境可复用的句柄。 */
  function saveState() {
    requireState();
    const handle = Object.freeze({});
    checkpoints.set(handle, { snapshot: runtime.saveSnapshot(), history: history.slice() });
    return handle;
  }

  /** 恢复句柄对应的战局和历史，读档后须重建有内部状态的脚本对手。 */
  function loadState(handle: object) {
    const saved = checkpoints.get(handle);
    if (!saved) throw new TypeError('Expected a saveState() handle from this environment');
    state = deserializeBattleState(saved.snapshot);
    runtime = new LocalSimulatorRuntime(state, data);
    history = saved.history.slice();
    return observe();
  }

  /** 为妖梦席位创建逐帧取键函数，同帧复用结果，重置或读档后失效。 */
  async function createYoumuOpponent({
    seed = 7,
    difficulty = 'normal',
    side = 1,
    scripts,
  }: {
    seed?: number;
    difficulty?: import('../battle/types.ts').YoumuDifficulty;
    side?: 0 | 1;
    scripts?: URL;
  } = {}) {
    const targetChar = side === 0 ? character1 : side === 1 ? character2 : null;
    if (targetChar !== 5) {
      throw new RangeError('Choose a side playing Youmu (5)');
    }
    requireState();
    const boundRuntime = runtime;
    const { loadYoumuDriver } = await import('../agents/lua/youmu-ai.ts');
    const ai = await loadYoumuDriver(data, { seed, difficulty, side, scripts });
    // Lua 驱动也有内部状态。重置或读档后需重建驱动；同一状态重复取输入时复用上次结果。
    let lastFrame: number | undefined;
    let lastInput: number | undefined;
    return () => {
      if (boundRuntime !== runtime) {
        throw new Error('Create a new Lua opponent after reset() or loadState()');
      }
      if (state.frame !== lastFrame) {
        lastInput = ai.word(state);
        lastFrame = state.frame;
      }
      return lastInput;
    };
  }

  return { reset, step, observe, saveState, loadState, createYoumuOpponent };
}
