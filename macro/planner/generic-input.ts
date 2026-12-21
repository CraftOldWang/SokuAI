import type { ActionSequence, PlayerState } from '../../battle/types.ts';
import { CHARACTER_ID, WEATHER_ID } from '../../battle/constants/common.ts';

/** Generic commands shared by the forecast, static planner and replay decoder. */
export const normalWords = [16, 20, 18, 26, 24, 17, 32, 34, 40, 64, 66, 72];
export const motions = [
  [2, 10, 8],
  [8, 2, 10],
  [2, 6, 4],
  [2, 0, 2],
];

// The command buffer stores horizontal directions in bits 0..1. A fresh
// button breaks a partial double tap. Keep one sample for the final direction.
export function bufferedAirDash(history: readonly number[], direction: number, wait = 0) {
  let matched = 0;
  for (let i = Math.max(0, history.length + wait - 14); i < history.length; i++) {
    const sample = history[i];
    if ((sample & 15) === (matched % 2 ? direction >> 2 : 0)) {
      if (++matched === 3) return true;
    } else if (sample & 240) matched = 0;
  }
  return matched === 2 && wait > 0;
}

// Bit 0 is standing guard, bit 1 crouching guard. Combat checks the pose
// after animation dispatch, except while the fighter is frozen.
export function guardHolds(
  p: Pick<
    PlayerState,
    | 'characterId'
    | 'currentFrame'
    | 'actionId'
    | 'sequenceId'
    | 'poseId'
    | 'framePoseId'
    | 'poseFrame'
    | 'poseDuration'
    | 'speedY'
  >,
  ring: readonly ActionSequence[] | undefined,
  ground: boolean,
  frozen: boolean,
  weather: number,
  history: readonly number[],
  back: number,
) {
  const id = p.actionId;

  const dash = id === 202 || id === 203;
  if (!dash && id < 300) return id <= 9 || (id >= 150 && id <= 166) || id >= 180 ? 3 : 0;
  if (weather === WEATHER_ID.TYPHOON || !ring?.length) return 0;
  const index = p.sequenceId % ring.length;
  const seq = ring[index];
  const advance = !frozen && p.poseFrame + 1 >= p.poseDuration;
  const end = advance && p.poseId + 1 >= seq.poses.length;
  if (dash) {
    if (!frozen && ground && p.speedY < 0) return 3;
    // A finished non-looping dash falls freely. Suika leaves the
    // middle loop on its timer, before another PAT pose advance.
    if (end && !seq.isLoop && index + 1 === ring.length) return 3;
    if (!frozen && p.characterId === CHARACTER_ID.SUIKA && index === 1 && p.currentFrame === 16)
      return ring[2]?.poses[0].flags.guardAvailable ? 3 : 0;
    const next = end
      ? ring[seq.isLoop ? index : index + 1]?.poses[0]
      : seq.poses[advance ? p.poseId + 1 : (p.framePoseId ?? p.poseId)];
    return next?.flags.guardAvailable ? 3 : 0;
  }
  if (!end || seq.isLoop) return 0;
  // Suwako's dash attack launches into j.A. Some normals end before
  // alternate charged variants or landing poses in the same PAT ring.
  // Reisen enters action 11 instead of free fall after j.A.
  if (p.characterId === CHARACTER_ID.REISEN && id === 306) return 0;
  if (p.characterId === CHARACTER_ID.SUWAKO && id === 305) return 0;
  if (index + 1 !== ring.length && earlyRecovery[p.characterId]?.[id] !== index) return 0;
  // A second horizontal tap can dispatch a dash instead of standing guard.
  return bufferedAirDash(history, back) ? 2 : 3;
}

// Non-terminal PAT sequences that return to idle/fall on their last tick.
const earlyRecovery: Record<number, Record<number, number>> = {
  0: { 302: 0, 304: 2, 400: 3, 401: 3, 402: 3, 410: 0 },
  1: { 302: 4, 304: 0, 307: 0, 308: 0 },
  2: { 302: 2, 304: 3, 307: 0, 400: 0, 401: 0, 410: 0, 411: 0, 412: 0 },
  3: { 302: 0, 307: 0, 309: 3, 322: 0, 400: 3, 401: 3, 410: 0, 411: 0, 412: 0 },
  4: { 301: 0, 302: 0, 304: 0, 308: 0, 400: 0, 401: 0, 402: 0, 411: 0 },
  5: { 302: 0, 304: 0, 305: 0, 307: 0 },
  6: { 302: 0, 308: 0, 309: 0, 400: 0, 401: 0, 410: 0, 411: 0 },
  7: { 302: 0, 304: 0, 400: 0, 401: 0, 410: 0, 411: 0 },
  8: { 302: 0, 307: 0, 400: 0, 401: 0, 410: 0, 411: 0 },
  9: { 301: 0, 302: 0, 303: 0, 304: 0, 307: 0, 400: 0, 401: 0, 402: 0, 410: 0, 411: 0 },
  10: { 302: 2, 304: 2, 307: 0, 400: 0, 401: 0, 402: 0, 410: 0, 411: 0 },
  11: { 302: 0, 304: 0, 309: 0, 400: 0, 401: 0, 410: 0, 411: 0, 412: 0 },
  12: { 302: 0, 304: 0, 307: 0, 400: 0, 401: 0, 410: 0, 411: 0, 412: 2 },
  13: { 302: 0, 304: 0, 400: 0, 401: 0, 402: 0, 410: 0, 411: 0 },
  14: { 301: 0, 302: 0, 304: 0, 401: 0 },
  15: { 302: 0, 304: 0, 410: 0 },
  16: { 302: 0, 410: 0, 411: 0 },
  17: { 302: 0, 304: 0, 400: 0, 410: 0, 411: 0 },
  18: { 301: 0, 302: 0, 304: 0, 307: 2, 308: 2, 400: 0, 401: 0, 402: 0, 410: 0, 411: 0, 412: 0 },
  19: { 301: 0, 302: 3, 307: 0, 400: 0, 402: 0, 410: 0 },
};
