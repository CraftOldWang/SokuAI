import { ACTION_ID, CHARACTER_ID, WEATHER_ID } from '../constants/common.ts';
import type { ActionSequence, BattleData, BattleState, PlayerState, Side } from '../types.ts';
import {
  getNextMatchPhase,
  getPlayerWeather,
  getTimeStopFrames,
  isHitOrKnockdownAction,
  isOnGround,
  isTechAction,
  readActorInt16,
} from './index.ts';
import { isAirTechAvailable } from './tech.ts';

const FLIGHT_TIMER = 0x7d6;
const FLIGHT_RELEASE_TIMER = 11;
const TURN_WINDOW_SCALE = 24;

function sourcedSequences(data: BattleData | undefined, player: PlayerState) {
  const group = data?.actionSequences(player.characterId, player.actionId);
  return group?.kind === 'ok' && group.origin === 'sourced' ? group.sequences : undefined;
}

/** X() advances a non-looping sequence after the last pose. Even a zero-duration pose takes a tick. */
function ticksToNextSequence(
  sequence: ActionSequence | undefined,
  poseId: number,
  elapsed: number,
) {
  if (!sequence?.poses[poseId] || sequence.isLoop) return undefined;
  let ticks = Math.max(1, sequence.poses[poseId].duration - elapsed);
  for (let i = poseId + 1; i < sequence.poses.length; i++)
    ticks += Math.max(1, sequence.poses[i].duration);
  return ticks;
}

function ticksToDashTurn(data: BattleData | undefined, self: PlayerState) {
  const sequences = sourcedSequences(data, self);
  if (!sequences?.[2]) return undefined;
  const current = ticksToNextSequence(sequences[self.sequenceId], self.poseId, self.poseFrame);
  if (self.sequenceId === 1 || current === undefined) return current;
  const next = ticksToNextSequence(sequences[1], 0, 0);
  return next === undefined ? undefined : current + next;
}

function ticksToFlightTurn(data: BattleData | undefined, self: PlayerState, timer: number) {
  // zVn checks the release condition after advancing the animation, incrementing the timer
  // and spending spirit. If releasing D now, either limit can end the movement.
  const spiritPerTick = getPlayerWeather(self) === WEATHER_ID.SUNNY ? 6 : 12;
  const activeTicks = Math.max(
    1,
    Math.min(FLIGHT_RELEASE_TIMER - timer, Math.ceil(self.spirit / spiritPerTick)),
  );
  if (self.sequenceId !== 0) return activeTicks;
  const startup = ticksToNextSequence(
    sourcedSequences(data, self)?.[0],
    self.poseId,
    self.poseFrame,
  );
  return startup === undefined ? undefined : startup + activeTicks - 1;
}

function hasKnownReaction(data: BattleData | undefined, player: PlayerState) {
  if (!isHitOrKnockdownAction(player.actionId) && !isTechAction(player.actionId)) return false;
  const sequences = sourcedSequences(data, player);
  const sequence = sequences?.[player.sequenceId % sequences.length];
  return Boolean(sequence?.poses[player.framePoseId ?? player.poseId]?.duration);
}

export function isOpponentBehind(state: BattleState, side: Side): boolean {
  const self = state.players[side];
  return (state.players[1 - side].positionX - self.positionX) * self.direction < 0;
}

/** Read the opponent's current reaction and Youmu's turn windows without advancing the simulator. */
export function hitAndFacing(state: BattleState, side: Side, data?: BattleData) {
  const self = state.players[side],
    opp = state.players[1 - side];
  const opponentBehind = isOpponentBehind(state, side);
  const youmu = self.characterId === CHARACTER_ID.YOUMU;
  const flight =
    youmu && self.actionId === ACTION_ID.FLY && self.sequenceId >= 0 && self.sequenceId <= 4;
  const activeFlight = flight && self.sequenceId >= 1;
  const timer = flight ? readActorInt16(self, FLIGHT_TIMER) : 0;
  const airDashTurnPending =
    youmu &&
    (self.actionId === ACTION_ID.AIR_DASH_FORWARD ||
      self.actionId === ACTION_ID.AIR_DASH_BACKWARD) &&
    self.sequenceId >= 0 &&
    self.sequenceId < 2;
  let ticks: number | undefined;
  if (flight) ticks = ticksToFlightTurn(data, self, timer);
  if (
    airDashTurnPending &&
    !(data && isOnGround({ state, data }, self) && self.speedY < self.gravityY)
  )
    ticks = ticksToDashTurn(data, self);
  if (ticks !== undefined) {
    const timeStop = getTimeStopFrames(opp) & 0xffff;
    const hitstop = self.hitstop & 0xffff;
    // On the last stopped tick, time stop expires before xJ decrements hitstop.
    ticks += timeStop + hitstop - Number(timeStop > 0 && hitstop > 0);
  }
  const action = opp.actionId;
  return {
    wallBouncePending:
      action === ACTION_ID.HIT_CAN_WALL_SLAM || action === ACTION_ID.HITSTUN_AIR_HEAVY_ALT,
    wallBounceActive: action === ACTION_ID.HIT_WALL_SLAM || action === ACTION_ID.HIT_WALL_SLAM_ALT,
    groundBouncePending: action === ACTION_ID.HIT_WILL_GROUND_SLAM,
    groundBounceActive: action === ACTION_ID.HIT_GROUND_SLAM,
    knockdownActive: action === ACTION_ID.KNOCKDOWN_FALL || action === ACTION_ID.KNOCKDOWN_GROUND,
    airTechAvailable: data !== undefined && isAirTechAvailable({ state, data }, opp),
    isOpponentBehind: opponentBehind,
    flightTurnOnRelease: activeFlight && opponentBehind,
    flightReleaseReady: activeFlight && (timer >= FLIGHT_RELEASE_TIMER || self.spirit <= 0),
    airDashTurnPending,
    airTurnAvailableNextTick: ticks === 1 && getNextMatchPhase(state).runsCharacters,
    // Earliest release or automatic turn assuming the current move continues.
    framesUntilTurnWindow:
      ticks === undefined || !Number.isFinite(ticks) ? -1 : Math.min(ticks / TURN_WINDOW_SCALE, 1),
    reactionKnown: hasKnownReaction(data, opp),
  };
}
