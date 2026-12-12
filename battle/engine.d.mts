import type { BattleData, BattleState, CharacterId, MatchData } from '../types/soku.d.ts';
import type { MatchAssets } from './move-data.mjs';

interface AssetOptions {
  /** 资源根目录，接受相对于 engine.mjs 的路径或 URL 字符串。 */
  assetsRoot?: string;
  /** 直接解析全部帧，默认使用共享字节缓冲和惰性解码。 */
  legacy?: boolean;
}

export const battleRoot: URL;
export const assetsGameRoot: URL;

/** 加载指定角色及公共动作资源，返回可复用的数据提供器。 */
export function loadMatchData(character1?: CharacterId, character2?: CharacterId, options?: AssetOptions): Promise<MatchData>;
export function loadMatchData(characters: readonly CharacterId[], options?: AssetOptions): Promise<MatchData>;
export function loadMatchData(characters: readonly CharacterId[], character2: CharacterId | undefined, options: AssetOptions): Promise<MatchData>;

export function loadMatchAssets(character1?: CharacterId, character2?: CharacterId, options?: AssetOptions): Promise<MatchAssets>;
export function loadMatchAssets(characters: readonly CharacterId[], options?: AssetOptions): Promise<MatchAssets>;
export function loadMatchAssets(characters: readonly CharacterId[], character2: CharacterId | undefined, options: AssetOptions): Promise<MatchAssets>;

export { n as attachMatchData } from './move-data.mjs';

/** 初始化对局并用空输入跳过开场，返回进入战斗阶段的状态。 */
export function startMatch(data: BattleData, character1?: CharacterId, seed?: number, stageId?: number, character2?: CharacterId): BattleState;

export { advanceFrame as advance } from './advance-frame.mjs';
export { Na as copy } from './game-rules.mjs';
