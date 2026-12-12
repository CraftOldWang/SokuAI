import type { BattleContext } from './game-rules.mjs';

/** 收集玩家和派生物的碰撞盒，结算接触、血量和卡槽变化。 */
export function resolveHits(context: BattleContext): void;
