// 链路 1｜loadYoumuDriver 将本地妖梦脚本交给 Lua 运行时，按阵营、种子和难度创建对战驱动。
import { readdir, readFile } from 'node:fs/promises';
import { createDriver, LuaFrameAgent, type ScriptBundle } from './driver.ts';
import { battleRoot } from '../../battle/engine.ts';
import type { BattleData, Side, YoumuOptions, YoumuDifficulty } from '../../battle/types.ts';

async function loadScripts(scripts = new URL('youmu/', battleRoot)): Promise<ScriptBundle> {
  const manifest = JSON.parse(await readFile(new URL('manifest.json', scripts), 'utf8'));
  // 入口配置来自 manifest，脚本正文按原文件名放入 files，供运行时解析依赖。
  const names = (await readdir(scripts, { withFileTypes: true }))
    .filter((file) => file.isFile() && /\.(ai|lua)$/.test(file.name))
    .map((file) => file.name);
  const files = Object.fromEntries(
    await Promise.all(
      names.map(async (name) => [
        name,
        await readFile(new URL(encodeURIComponent(name), scripts), 'utf8'),
      ]),
    ),
  );
  return { ...manifest, files };
}
export async function loadYoumuDriver(
  data: BattleData,
  { scripts, seed, difficulty, side }: YoumuOptions & { side: Side },
) {
  return createDriver(await loadScripts(scripts), { data, seed, difficulty, side });
}
export async function createYoumuAgent(difficulty: YoumuDifficulty = 'normal', scripts?: URL) {
  const bundle = await loadScripts(scripts);
  return new LuaFrameAgent('local-youmu-' + difficulty, ({ data, seed, side }) =>
    createDriver(bundle, { data, seed, side, difficulty }),
  );
}
