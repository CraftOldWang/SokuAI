// 链路 1 示例入口：距离机器人对战 Lua 妖梦，可传入帧数上限。
// 输出剩余体力、各招式事件次数及首个样例。
import { createHeadlessEnv } from './environment.mjs';
import { createDistanceBot } from './distance-bot.mjs';

const limit = Number(process.argv[2] ?? 1800);
if (!Number.isSafeInteger(limit) || limit < 1)
  throw new RangeError('Expected a positive frame limit');
const env = await createHeadlessEnv({ character1: 5 });
let observation = env.reset();
const opponent = await env.createYoumuOpponent({ side: 1, seed: 8 });
const counts = {};
const examples = {};
const bot = createDistanceBot({
  onEvent(event) {
    const key = `${event.move} ${event.status}`;
    counts[key] = (counts[key] ?? 0) + 1;
    examples[key] ??= event;
  },
});
let frames = 0;
while (frames < limit && observation.players.every((player) => player.hp > 0)) {
  observation = env.step(bot(observation), opponent());
  frames++;
}
console.log(
  JSON.stringify(
    { frames, hp: observation.players.map((player) => player.hp), counts, examples },
    null,
    2,
  ),
);
