// 链路 1｜无界面对战入口。reset 建立对局，step 接收双方各一个 16 位输入字，observe 可读取最近的观测。
import { advance, copy, loadMatchData, startMatch } from './engine.mjs';
import { ub as characterKey } from './game-rules.mjs';
import { loadYoumuDriver } from './youmu-ai.mjs';

function nonNegativeInteger(value, name) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative integer`);
  }
}

function inputWord(value, name) {
  nonNegativeInteger(value, name);
  if (value > 0xffff) throw new RangeError(`${name} must fit in 16 bits`);
}

function project({ frame, inputIndex, matchState, players }, inputs = null) {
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
  if (!Number.isInteger(character1) || !characterKey(character1)) {
    throw new RangeError(`Unknown P1 character id: ${character1}`);
  }
  if (!Number.isInteger(character2) || !characterKey(character2)) {
    throw new RangeError(`Unknown P2 character id: ${character2}`);
  }
  const data = await loadMatchData(character1, character2);
  const checkpoints = new WeakMap();
  let state;
  let history;
  let timeline = 0;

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
    history = [project(state)];
    timeline++;
    return observe();
  }

  function step(p1Input = 0, p2Input = 0) {
    requireState();
    inputWord(p1Input, 'p1Input');
    inputWord(p2Input, 'p2Input');
    state = advance(state, p1Input, p2Input, data, {});
    history.push(project(state, [p1Input, p2Input]));
    if (history.length - 1 > historyFrames) history.shift();
    return observe();
  }

  // Opaque in-memory handle, reusable within this environment.
  function saveState() {
    requireState();
    const handle = Object.freeze({});
    checkpoints.set(handle, { state: copy(state), history: structuredClone(history) });
    return handle;
  }

  function loadState(handle) {
    const saved = checkpoints.get(handle);
    if (!saved) throw new TypeError('Expected a saveState() handle from this environment');
    state = copy(saved.state);
    history = structuredClone(saved.history);
    timeline++;
    return observe();
  }

  async function createYoumuOpponent({ seed = 7, difficulty = 'normal', side = 1, scripts } = {}) {
    const targetChar = side === 0 ? character1 : side === 1 ? character2 : null;
    if (targetChar !== 5) {
      throw new RangeError('Choose a side playing Youmu (5)');
    }
    const ai = await loadYoumuDriver(data, { seed, difficulty, side, scripts });
    requireState();
    // Lua 驱动也有内部状态。重置或读档后需重建驱动；同一状态重复取输入时复用上次结果。
    const boundTimeline = timeline;
    let lastState;
    let lastInput;
    return () => {
      if (boundTimeline !== timeline) {
        throw new Error('Create a new Lua opponent after reset() or loadState()');
      }
      if (state !== lastState) {
        lastInput = ai.word(state);
        lastState = state;
      }
      return lastInput;
    };
  }

  return { reset, step, observe, saveState, loadState, createYoumuOpponent };
}
