// 链路 1｜把 2C、623C 展开为逐帧输入字。executeMove 按起手朝向生成整串输入，返回各帧观测。
const DOWN = 1 << 1;
const LEFT = 1 << 2;
const RIGHT = 1 << 3;
const C = 1 << 6;

// Each entry is the complete controller state for one frame.
const moves = {
  '2C': () => [DOWN | C],
  '623C': (forward) => [forward, DOWN, DOWN | forward | C],
};

export function moveInputs(move, direction, previousInput = 0) {
  const name = move.toUpperCase();
  if (!Object.hasOwn(moves, name)) throw new RangeError(`Unsupported move: ${move}`);
  const words = moves[name](direction === 1 ? RIGHT : LEFT);
  // 若首帧需要 C 且上一帧仍按住 C，先松开一帧以产生新的按下沿。
  if ((words[0] & previousInput & C) !== 0) words.unshift(0);
  return words;
}

export function executeMove(env, side, move, opponentInput = () => 0) {
  if (side !== 0 && side !== 1) throw new RangeError('Expected side 0 (P1) or 1 (P2)');
  const before = env.observe();
  const trace = [];
  for (const word of moveInputs(move, before.players[side].direction, before.inputs?.[side])) {
    const other = opponentInput(env.observe());
    trace.push(side === 0 ? env.step(word, other) : env.step(other, word));
  }
  return trace;
}
