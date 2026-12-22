/** 战斗内存位置和射击位掩码，仅供查询实现和仿真夹具使用。 */
export { ba as PLAYER_WEATHER } from '../core/game-rules.mjs';
export const SPIRIT_REGEN_DELAY = 1186;
export const BORDER_ESCAPE_LOCK = 2062;
export const GRAZEABLE = 0x400000;
export const GRAZE_DISABLED = 0x800000;

// Live objects carry an empty array. Engine readers accept only complete images.
export function hasMemImage(mem?: Uint8Array): boolean {
  return mem?.byteLength === 0x930 || mem?.byteLength === 0x3b0;
}
