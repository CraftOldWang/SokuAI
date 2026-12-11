// 链路 3 旧版逐帧策略的 2C 跳跃控制器，与 train_2c_jump.py 的入招特征对应。
// 进入 2C 后抽取退出时机和跳跃方向，供运行时调整输入。
const JUMP_DIRECTION = { 208: 3, 209: 5, 210: 6 };

function selectExit(model, own, env, rng) {
  // Same five entry-frame coordinates as train_2c_jump.py.
  const context = [own[5], env[0], env[1], env[2], env[3]];
  const scores = model.examples.map(([entry]) => {
    let distance = 0;
    for (let i = 0; i < context.length; i++) {
      distance += ((entry[i] - context[i]) / model.scale[i]) ** 2;
    }
    return (-0.5 * distance) / model.bandwidth ** 2;
  });
  const largest = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - largest));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let draw = rng();
  for (let i = 0; i < weights.length; i++) {
    draw -= (0.95 * weights[i]) / total + 0.05 / weights.length;
    if (draw <= 0 || i === weights.length - 1) return model.examples[i];
  }
}

export function createTwoCController(model, rng) {
  let enteredAt;
  let facing;
  let plan;
  return (state, side, own, env, agent) => {
    const player = state.players[side];
    if (player.actionId !== 412) {
      enteredAt = undefined;
      return;
    }
    if (enteredAt === undefined || facing !== player.direction) {
      enteredAt ??= state.frame;
      facing = player.direction;
      plan = selectExit(model, own, env, rng);
    }
    const [, jump, duration] = plan;
    if (jump && state.frame - enteredAt >= duration - 1) {
      agent.dir9 = JUMP_DIRECTION[jump];
      agent.buttons6 = 8; // D + up, interpreted relative to the current facing.
    } else {
      // Keep horizontal movement/guard while waiting; omit competing buffered commands.
      agent.dir9 = [0, 1, 2, 0, 4, 1, 2, 7, 8][agent.dir9];
      agent.buttons6 = 0;
    }
  };
}
