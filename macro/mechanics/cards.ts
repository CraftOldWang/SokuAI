/**
 * 【macro/ 宏动作层】区分可以安排换牌和本帧就能换牌的条件。
 * 特征和宏规划依据角色天气、手牌和当前输入判定换牌时机。
 */

import type { BattleState, PlayerState, Side } from '../../battle/types.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { readActorInt16, getTimeStopFrames } from '../../battle/queries/index.ts';

const fighting = MATCH_PHASE.FIGHTING;
const CARD_LOCK_OFFSET = 2102;
const VAPOR_SHUFFLED_OFFSET = 1228;
/** 优先读角色实际天气，缺少角色内存时使用场上天气。 */
export function cardWeather(state: BattleState, player: PlayerState) {
  return player.mem ? readActorInt16(player, 1324) : state.weather?.active;
}

/** 检查战斗阶段、手牌数量和换牌锁，天气洗牌期间要等牌序稳定。 */
export function canScheduleCardCycle(state: BattleState, side: Side) {
  const player = state.players[side];
  return (
    state.matchState === fighting &&
    player.hp > 0 &&
    player.actionId <= 599 &&
    (player.hand?.cards?.length ?? 0) >= 2 &&
    !player.mem?.[CARD_LOCK_OFFSET] &&
    (cardWeather(state, player) !== 11 || !!player.mem?.[VAPOR_SHUFFLED_OFFSET])
  );
}

/** 还须避开命中停顿、对方时停和仍按住换牌键的帧。 */
export function canCycleCardNow(state: BattleState, side: Side) {
  const player = state.players[side];
  return (
    canScheduleCardCycle(state, side) &&
    !player.hitstop &&
    !getTimeStopFrames(state.players[1 - side]) &&
    !player.inputManager?.changeCard
  );
}
