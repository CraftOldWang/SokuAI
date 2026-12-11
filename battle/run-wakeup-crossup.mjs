// 链路 1 起身换边示例：保存固定对局的状态和输入，从不同帧重放同一组物理方向键与 B。
// 用断言检查转身前后引擎识别的指令和实际动作。
import assert from 'node:assert/strict';
import { advance, copy, loadMatchData, startMatch } from './engine.mjs';
import { loadYoumuDriver } from './youmu-ai.mjs';

const data = await loadMatchData(5);
const [p1, p2] = await Promise.all([
  loadYoumuDriver(data, { side: 0, seed: 7, difficulty: 'normal' }),
  loadYoumuDriver(data, { side: 1, seed: 8, difficulty: 'normal' }),
]);
const checkpoints = new Map();
const recordedInputs = new Map();
let state = startMatch(data, 5, 7, 14);
while (state.frame < 688) {
  const words = [p1.word(state), p2.word(state)];
  if (state.frame >= 662) {
    checkpoints.set(state.frame, copy(state));
    recordedInputs.set(state.frame, words);
  }
  state = advance(state, ...words, data, {});
}

const flipFrame = 666;
const beforeFlip = checkpoints.get(flipFrame - 1).players[0];
const afterFlip = checkpoints.get(flipFrame).players[0];
assert.equal(beforeFlip.actionId, 197);
assert.equal(beforeFlip.direction, -1);
assert.equal(afterFlip.direction, 1);

const cases = [];
for (const [startFrame, expectedBit, expectedAction] of [
  [662, 2, 500], // B consumed before the flip.
  [664, 32, 540], // B consumed after the flip.
  [665, 32, null], // Recognized after the flip, while 2C is already active.
]) {
  let branch = copy(checkpoints.get(startFrame));
  assert.equal(branch.players[0].direction, -1);
  const words = [2, 2 | 4, 4 | 32]; // Physical down, down-left, left+B.
  let command;
  let flippedAt;
  const actions = new Set();
  let actionAtFlip;
  while (branch.frame < 688) {
    const word = words[branch.frame - startFrame] ?? 0;
    branch = advance(branch, word, recordedInputs.get(branch.frame)[1], data, {});
    const player = branch.players[0];
    if (player.direction === 1 && flippedAt === undefined) {
      flippedAt = branch.frame;
      actionAtFlip = player.actionId;
    }
    if (branch.frame === startFrame + words.length) {
      command = player.inputData.commandCombination & 34;
    }
    actions.add(player.actionId);
  }
  assert.equal(flippedAt, flipFrame);
  assert.equal(command, expectedBit);
  assert.deepEqual(
    [...actions].filter((id) => id >= 500 && id < 600),
    expectedAction === null ? [] : [expectedAction],
  );
  cases.push({
    startFrame,
    buttonObservedAt: startFrame + words.length,
    flippedAt,
    actionAtFlip,
    recognized: command === 2 ? '236B' : '214B',
    skillAction: expectedAction,
    actions: [...actions],
  });
}
console.log(
  JSON.stringify(
    {
      before: { frame: 665, facing: beforeFlip.direction, action: beforeFlip.actionId },
      after: { frame: 666, facing: afterFlip.direction, action: afterFlip.actionId },
      cases,
    },
    null,
    2,
  ),
);
