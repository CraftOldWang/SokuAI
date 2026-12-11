// 链路 1｜按对手 ID 装载 God AI 脚本或本地妖梦驱动，供对战侧逐帧取输入。
import { readdir, readFile } from 'node:fs/promises';
import { j as createDriver } from './lua-runtime.mjs';
import { loadYoumuDriver } from './youmu-ai.mjs';

const root = new URL('../vendor/god-ai/th123ai/script/', import.meta.url);
const names = await readdir(root);
const variants = { 2: 'dc', 6: 'enhanced', 10: 'old', 18: 'enhanced' };
export const opponents = names
  .filter(
    (name) =>
      /^\d\d_.*\.ai$/i.test(name) &&
      !name.startsWith('01_marisa_main_') &&
      name !== '05_youmu_lab.ai',
  )
  .map((name) => {
    const charId = Number(name.slice(0, 2));
    const id = /^[\w.]+$/.test(name)
      ? name.slice(0, -3)
      : name.match(/^(\d\d_\w+?_main)/)[1] + '_' + variants[charId];
    return { id, charId, name, defaultDeck: id.endsWith('_enhanced') ? 4 : 0 };
  });
for (const difficulty of ['normal', 'hard', 'super', 'human']) {
  opponents.push({ id: 'local-youmu-' + difficulty, charId: 5, difficulty, defaultDeck: 0 });
}

export function godOpponent(id) {
  const entry = opponents.find((o) => o.id === id || o.name === id);
  if (!entry) throw new Error('Unknown God AI opponent ' + id);
  return entry;
}

export const trainingOpponents = opponents.filter((entry) => entry.id !== '00_reimuEX1_main');

// Both uncaught JS errors and errors reported by the Lua VM disable this
// episode's driver. Keep stderr separate from the worker's binary stdout.
export function isolateLua(driver, side, name, warn = console.warn) {
  let warnings = 0;
  return {
    get warningCount() {
      return warnings;
    },
    word(state) {
      if (!warnings) {
        try {
          const word = driver.word(state);
          if (driver.errors?.length) throw Error(driver.errors.at(-1));
          return word;
        } catch (error) {
          warnings++;
          warn(`Lua ${name}: warning ${warnings}, guarding for this episode: ${error.message}`);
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
const aliases = {
  '設定.ini': [0x90, 0xdd, 0x92, 0xe8],
  'コンボ.txt': [0x83, 0x52, 0x83, 0x93, 0x83, 0x7b],
  'キュピンステップ流.ai': [
    0x83, 0x4c, 0x83, 0x85, 0x83, 0x73, 0x83, 0x93, 0x83, 0x58, 0x83, 0x65, 0x83, 0x62, 0x83, 0x76,
    0x97, 0xac,
  ],
};
const bundles = new Map();
async function bundle(entry) {
  const files = {};
  async function visit(name) {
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

export async function loadGodDriver(data, id, options) {
  const entry = godOpponent(id);
  if (entry.difficulty) return loadYoumuDriver(data, { ...options, difficulty: entry.difficulty });
  if (!bundles.has(entry.id)) bundles.set(entry.id, bundle(entry));
  return createDriver(await bundles.get(entry.id), { ...options, data });
}
