/**
 * 【agents/lua/ 脚本玩家层】管理可选的 God 脚本对手及其加载过程。
 * 环境用标识选择脚本包，再交给 Lua 驱动逐帧执行。
 */

// 链路 1｜按对手 ID 装载 God AI 脚本或本地妖梦驱动，供对战侧逐帧取输入。
import { readdir, readFile } from 'node:fs/promises';
import {
  createDriver,
  LuaFrameAgent,
  type LuaDriverOptions,
  type LuaDriver,
  type ScriptBundle,
} from './driver.ts';
import { loadYoumuDriver, createYoumuAgent } from './youmu-ai.ts';
import type { BattleData, BattleState, Side, YoumuDifficulty } from '../../battle/types.ts';
/** 把对手标识关联到脚本入口和参赛角色。 */
export type GodOpponent =
  | { id: string; charId: number; name: string; defaultDeck: 0 | 4; difficulty?: never }
  | {
      id: string;
      charId: 5;
      name?: never;
      defaultDeck: 0;
      difficulty: Exclude<YoumuDifficulty, 'easy'>;
    };

// 神 AI 使用独立的供应商脚本，本地妖梦由 youmu-ai 加载。
const root = new URL('../../vendor/god-ai/th123ai/script/', import.meta.url);
const names = await readdir(root);
const variants: Record<number, string> = { 2: 'dc', 6: 'enhanced', 10: 'old', 18: 'enhanced' };
export const opponents: GodOpponent[] = names
  .filter(
    (name) =>
      /^\d\d_.*\.ai$/i.test(name) &&
      !name.startsWith('01_marisa_main_') &&
      name !== '05_youmu_lab.ai',
  )
  .map((name): GodOpponent => {
    const charId = Number(name.slice(0, 2));
    const id = /^[\w.]+$/.test(name)
      ? name.slice(0, -3)
      : name.match(/^(\d\d_\w+?_main)/)![1] + '_' + variants[charId];
    return { id, charId, name, defaultDeck: id.endsWith('_enhanced') ? 4 : 0 };
  });
for (const difficulty of ['normal', 'hard', 'super', 'human'] as const) {
  opponents.push({ id: 'local-youmu-' + difficulty, charId: 5, difficulty, defaultDeck: 0 });
}

/** 按完整标识查找对手，未知标识会报错。 */
export function godOpponent(id: string) {
  const entry = opponents.find((o) => o.id === id || o.name === id);
  if (!entry) throw new Error('Unknown God AI opponent ' + id);
  return entry;
}

export const trainingOpponents = opponents.filter((entry) => entry.id !== '00_reimuEX1_main');

// Both uncaught JS errors and errors reported by the Lua VM disable this
// episode's driver. Keep stderr separate from the worker's binary stdout.
/** 捕获脚本或虚拟机错误，首次告警后本局改为按双方位置下后防御。 */
export function isolateLua(
  driver: Pick<LuaDriver, 'word'> & { errors?: readonly string[] },
  side: Side,
  name: string,
  warn: (message: string) => void = console.warn,
) {
  let warnings = 0;
  return {
    get warningCount() {
      return warnings;
    },
    /** 脚本第一次失败后，本局每帧按当前站位重新计算下后防御。 */
    word(state: BattleState) {
      if (!warnings) {
        try {
          /** 脚本第一次失败后，本局每帧按当前站位重新计算下后防御。 */
          const word = driver.word(state);
          if (driver.errors?.length) throw Error(driver.errors.at(-1));
          return word;
        } catch (error) {
          warnings++;
          warn(
            `Lua ${name}: warning ${warnings}, guarding for this episode: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      }
      const p = state.players[side],
        q = state.players[1 - side];
      // 首次脚本错误后，本局持续下后防御。后方向按双方位置判断，重叠时才参考朝向。
      const back =
        p.positionX === q.positionX
          ? p.direction === 1
            ? 4
            : 8
          : p.positionX > q.positionX
            ? 8
            : 4;
      return back | 2;
    },
  };
}

// These archive names were unpacked by interpreting Shift-JIS bytes as UTF-8.
const aliases: Record<string, number[]> = {
  '設定.ini': [0x90, 0xdd, 0x92, 0xe8],
  'コンボ.txt': [0x83, 0x52, 0x83, 0x93, 0x83, 0x7b],
  'キュピンステップ流.ai': [
    0x83, 0x4c, 0x83, 0x85, 0x83, 0x73, 0x83, 0x93, 0x83, 0x58, 0x83, 0x65, 0x83, 0x62, 0x83, 0x76,
    0x97, 0xac,
  ],
};
const bundles = new Map<string, Promise<ScriptBundle>>();
async function bundle(entry: GodOpponent & { name: string }) {
  const files: Record<string, string> = {};
  async function visit(name: string) {
    if (Object.hasOwn(files, name)) return;
    const stored = names.includes(name)
      ? name
      : aliases[name] && Buffer.from(aliases[name]).toString() + name.slice(name.lastIndexOf('.'));
    if (!stored) throw new Error('Missing God AI source ' + name);
    const source = new TextDecoder('shift_jis').decode(
      await readFile(new URL(encodeURIComponent(stored), root)),
    );
    files[name] = source;
    for (const match of source.matchAll(/^\s*require\s*\(\s*["']([^"']+)["']/gm))
      await visit(match[1]);
  }
  await visit(entry.name);
  return { format: 'th123ai-bundle/1', entry: entry.name, files };
}

/** 复用缓存的脚本包，结合对局数据和席位创建独立驱动。 */
export async function loadGodDriver(data: BattleData, id: string, options: LuaDriverOptions) {
  const entry = godOpponent(id);
  if (entry.difficulty) return loadYoumuDriver(data, { ...options, difficulty: entry.difficulty });
  return createDriver(await cachedBundle(entry), { ...options, data });
}
function cachedBundle(entry: GodOpponent & { name: string }) {
  if (!bundles.has(entry.id)) bundles.set(entry.id, bundle(entry));
  return bundles.get(entry.id)!;
}
/** 预加载指定对手，开局时再从环境注入数据、席位和种子。 */
export async function createGodAgent(
  id: string,
  options: Omit<LuaDriverOptions, 'side' | 'seed'> = {},
) {
  const entry = godOpponent(id);
  if (entry.difficulty) return createYoumuAgent(entry.difficulty);
  const scripts = await cachedBundle(entry);
  return new LuaFrameAgent(id, ({ data, side, seed }) =>
    createDriver(scripts, { ...options, data, side, seed }),
  );
}
