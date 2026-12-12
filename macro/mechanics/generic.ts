import type { PlayerState } from '../../battle/types.ts';

export const downed = (id: number) => id === 97 || id === 98;
export const inRange = (x: number, low: number, high: number) => x >= low && x <= high;
export function character(p: PlayerState, charId?: number) {
  if (charId !== undefined && p.characterId !== charId)
    throw Error('Generic macro character mismatch');
  return p.characterId;
}
export function charge(p: PlayerState) {
  if (!p.mem[2036] || !inRange(p.actionId, 300, 599)) return 0;
  const held =
    p.prevWord & (p.actionId < 400 ? 16 : p.actionId < 410 ? 32 : p.actionId < 500 ? 64 : 96);
  return held && !(held & (held - 1)) ? held : 0;
}
export function variant(p: PlayerState, slot: number, stride: number) {
  for (const v of [2, 1]) if (inRange(p.mem[1700 + stride * v + slot], 1, 127)) return v;
  return 0;
}
