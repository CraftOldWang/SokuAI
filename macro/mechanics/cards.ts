import type { BattleState, PlayerState, Side } from '../../battle/types.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { readActorInt16, getTimeStopFrames } from '../../battle/queries/index.ts';

const fighting = MATCH_PHASE.FIGHTING;
const CARD_LOCK_OFFSET = 2102;
const VAPOR_SHUFFLED_OFFSET = 1228;
export function cardWeather(state: BattleState, player: PlayerState) {
  return player.mem ? readActorInt16(player, 1324) : state.weather?.active;
}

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

export function canCycleCardNow(state: BattleState, side: Side) {
  const player = state.players[side];
  return (
    canScheduleCardCycle(state, side) &&
    !player.hitstop &&
    !getTimeStopFrames(state.players[1 - side]) &&
    !player.inputManager?.changeCard
  );
}
