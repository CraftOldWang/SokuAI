import type { BattleData, BattleState, CharacterId, InputWord, Side, YoumuDifficulty } from '../types/soku.d.ts';
import type { LuaDriver, LuaDriverOptions } from './youmu-ai.mjs';

export type GodOpponent =
  | { id: string; charId: CharacterId; name: string; defaultDeck: 0 | 4; difficulty?: never }
  | { id: string; charId: 5; name?: never; defaultDeck: 0; difficulty: Exclude<YoumuDifficulty, 'easy'> };

export const opponents: GodOpponent[];
export const trainingOpponents: GodOpponent[];
/** 按对手 ID 或脚本文件名查找对手，未知 ID 会抛出异常。 */
export function godOpponent(id: string): GodOpponent;
/** 首次 Lua 错误后，按双方位置判断后方向并持续下后防御。 */
export function isolateLua(driver: { word(state: BattleState): InputWord; errors?: readonly string[] },
  side: Side, name: string, warn?: (message: string) => void):
  { readonly warningCount: number; word(state: BattleState): InputWord };

/** 加载 God AI 脚本或注册的本地妖梦驱动。 */
export function loadGodDriver(data: BattleData, id: string, options: LuaDriverOptions): Promise<LuaDriver>;
