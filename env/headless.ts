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

  function observe(framesAgo = 0) {
    requireState();
    nonNegativeInteger(framesAgo, 'framesAgo');
    return structuredClone(history.at(-1 - framesAgo) ?? null);
  }

  function reset({ seed = 7, stageId = 14 } = {}) {
    nonNegativeInteger(seed, 'seed');
    nonNegativeInteger(stageId, 'stageId');
    state = startMatch(data, character1, seed, stageId, character2);
    runtime = new LocalSimulatorRuntime(state, data);
    history = [project(runtime.getView())];
    return observe();
  }

  function step(p1Input = 0, p2Input = 0) {
    requireState();
    const { view } = runtime.step(p1Input, p2Input);
    history.push(project(view, [p1Input, p2Input]));
    if (history.length - 1 > historyFrames) history.shift();
    return observe();
  }

  // Opaque in-memory handle, reusable within this environment.
  function saveState() {
    requireState();
    const handle = Object.freeze({});
    checkpoints.set(handle, { snapshot: runtime.saveSnapshot(), history: history.slice() });
    return handle;
  }

  function loadState(handle: object) {
    const saved = checkpoints.get(handle);
    if (!saved) throw new TypeError('Expected a saveState() handle from this environment');
    state = deserializeBattleState(saved.snapshot);
    runtime = new LocalSimulatorRuntime(state, data);
    history = saved.history.slice();
    return observe();
  }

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
