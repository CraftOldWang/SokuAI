// 链路 1 镜像对战示例：两侧各加载妖梦脚本，可分别传入脚本目录。
// 运行指定帧数后，输出双方非零输入帧数和最终观测。
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHeadlessEnv } from './environment.mjs';

const [frameArgument = '1200', p1Directory, p2Directory] = process.argv.slice(2);
const frameLimit = Number(frameArgument);
if (!Number.isSafeInteger(frameLimit) || frameLimit < 1) {
  throw new RangeError('Frame limit must be a positive integer');
}
const scriptDirectory = (directory) =>
  directory ? pathToFileURL(resolve(directory) + '/') : undefined;

const env = await createHeadlessEnv({ character1: 5 });
const initial = env.reset();
const [p1, p2] = await Promise.all([
  env.createYoumuOpponent({ side: 0, seed: 7, scripts: scriptDirectory(p1Directory) }),
  env.createYoumuOpponent({ side: 1, seed: 8, scripts: scriptDirectory(p2Directory) }),
]);
const activeFrames = [0, 0];
let observation = initial;
for (let frame = 0; frame < frameLimit; frame++) {
  const p1Input = p1();
  const p2Input = p2();
  if (p1Input !== 0) activeFrames[0]++;
  if (p2Input !== 0) activeFrames[1]++;
  observation = env.step(p1Input, p2Input);
}
assert(observation.players.every(({ characterId }) => characterId === 5));
console.log(
  JSON.stringify(
    {
      frames: observation.frame - initial.frame,
      activeFrames,
      players: observation.players,
    },
    null,
    2,
  ),
);
