/**
 * 【battle/ 仿真防腐层】定义 God 对手可选的角色和预设卡组。
 * Lua 对手与场景工厂按角色编号和槽位从战斗数据选牌。
 */

import type { BattleData } from './types.ts';
import { readdir, readFile } from 'node:fs/promises';

export const characterIds = Array.from({ length: 20 }, (_, i) => i);
const root = new URL('../vendor/god-ai/', import.meta.url);
const profileName = (await readdir(root)).find((name) => /^AI.*\.pf$/i.test(name));
if (!profileName) throw Error('Missing God AI profile');
const bytes = await readFile(new URL(profileName, root));
const library = characterIds.map((id) =>
  Array.from({ length: 4 }, (_, slot) => {
    const offset = 106 + (id * 4 + slot) * 41;
    if (bytes[offset] !== 20) throw new Error('Invalid God AI profile record');
    return Array.from({ length: 20 }, (_, i) => bytes.readUInt16LE(offset + 1 + 2 * i));
  }),
);
for (const [id, cards] of [
  [6, [0, 10, 12, 13, 18]],
  [18, [0, 7, 12, 13, 18]],
] as const) {
  library[id].push(cards.flatMap((card) => Array<number>(4).fill(card)));
}

/** 按角色和槽位返回卡组副本，调用方可独立调整牌序。 */
export function godDeck(data: BattleData, id: number, slot = 0) {
  const cards = library[id]?.[slot];
  if (
    !cards ||
    !cards.every((card) => data.cardTable?.('common')?.has(card) || data.cardTable?.(id)?.has(card))
  ) {
    throw new Error('Invalid deck for character ' + id + ', slot ' + slot);
  }
  return cards.slice();
}
