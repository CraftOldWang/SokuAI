import { ACTION_ID, WEATHER_ID } from '../constants/common.ts';
import type { BattleData, BattleState, PlayerState } from '../types.ts';
import {
  getPlayerWeather,
  getRemainingPoseFrames,
  isGuardAction,
  isOnGround,
  readActorInt16,
} from './index.ts';
import { getIndexedSequenceRemaining } from './move-timing.ts';
import { BORDER_ESCAPE_LOCK, SPIRIT_REGEN_DELAY } from './combat-fields.ts';

export * from './projectile-threats.ts';

const STAGE_MIN_X = 40;
const STAGE_MAX_X = 1240;

export function getSpiritRegenDelayFrames(player: PlayerState): number {
  return readActorInt16(player, SPIRIT_REGEN_DELAY);
}

export function isBorderEscapeLocked(player: PlayerState): boolean {
  return Boolean(player.mem?.[BORDER_ESCAPE_LOCK]);
}

export function canAttemptBorderEscape(
  context: { state: BattleState; data: BattleData },
  player: PlayerState,
): boolean {
  if (isBorderEscapeLocked(player)) return false;
  const action = player.actionId;
  return (
    (isOnGround(context, player)
      ? action >= ACTION_ID.GUARD_HIGH_LIGHT && action <= ACTION_ID.GUARD_LOW_HUGE
      : action === ACTION_ID.GUARD_AIR) &&
    (player.maxSpirit >= 200 || getPlayerWeather(player) === WEATHER_ID.SUNNY)
  );
}

export type GuardStance = 'high' | 'low' | 'air' | 'wrong-high' | 'wrong-low';

export function getGuardStance(actionId: number): GuardStance | null {
  if (actionId < ACTION_ID.GUARD_HIGH_LIGHT || actionId > ACTION_ID.WRONG_GUARD_LOW_HUGE)
    return null;
  if (actionId <= ACTION_ID.GUARD_HIGH_HUGE) return 'high';
  if (actionId <= ACTION_ID.GUARD_LOW_HUGE) return 'low';
  if (actionId === ACTION_ID.GUARD_AIR) return 'air';
  if (actionId <= ACTION_ID.WRONG_GUARD_HIGH_HUGE) return 'wrong-high';
  if (actionId >= ACTION_ID.WRONG_GUARD_LOW_LIGHT) return 'wrong-low';
  return null;
}

export function isCombatKnockdownOrWakeup(actionId: number): boolean {
  switch (actionId) {
    case 88:
    case 89:
    case 96:
    case 97:
    case 98:
    case 197:
    case 198:
    case 199:
      return true;
    default:
      return false;
  }
}

export function isUncontactedLockedSpecial(player: PlayerState): boolean {
  return (
    player.actionId >= 500 &&
    player.actionId < 700 &&
    !player.poseCancellable &&
    player.collisionType === 0
  );
}

export function getNearestWallDistance(player: PlayerState): number {
  return Math.min(player.positionX - STAGE_MIN_X, STAGE_MAX_X - player.positionX);
}

export function getGuardRemainingFrames(data: BattleData, player: PlayerState): number {
  if (!isGuardAction(player.actionId)) return 0;
  const indexed = getIndexedSequenceRemaining(data, player);
  return (indexed < 0 ? getRemainingPoseFrames(data, player) : indexed) + player.hitstop;
}

export function getTopCardAffordable(state: BattleState, player: PlayerState): boolean {
  const cards = player.hand?.cards;
  const card = cards?.[0];
  if (!card || !cards) return false;
  const weather = getPlayerWeather(player) ?? state.weather?.active;
  const cost =
    weather === WEATHER_ID.MOUNTAIN_VAPOR
      ? 1
      : weather === WEATHER_ID.CLOUDY
        ? Math.max(1, card.cost - 1)
        : card.cost;
  return cards.length >= cost;
}
