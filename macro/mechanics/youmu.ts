import type { BattleData, PlayerState } from '../../battle/types.ts';
import { moveSequences } from '../../battle/queries/index.ts';

const A = 16,
  B = 32,
  C = 64,
  CHARGE_LATCH = 2036,
  TIME_STOP = 1192;
export const byte = (p: PlayerState, offset: number) => p.mem?.[offset] ?? 0;
export const short = (p: PlayerState, offset: number) =>
  ((byte(p, offset) | (byte(p, offset + 1) << 8)) << 16) >> 16;
export const moveWeather = (p: PlayerState) => short(p, 1324);
export function freeze(p: PlayerState, opp: PlayerState) {
  // The worker can retain only selected memory bytes for the previous frame.
  const spell = Math.max(0, short(opp, TIME_STOP));
  // The last spell-stop tick also decrements self hitstop in end-of-frame timers.
  return p.hitstop + spell - Number(p.hitstop > 0 && spell > 0);
}

export function skillVariant(p: PlayerState, slot: number) {
  return byte(p, 1708 + slot) >= 1 && byte(p, 1708 + slot) < 128
    ? 2
    : byte(p, 1704 + slot) >= 1 && byte(p, 1704 + slot) < 128
      ? 1
      : 0;
}

export function chargeButton(p: PlayerState) {
  if (!byte(p, CHARGE_LATCH)) return 0;
  const id = p.actionId;
  const button =
    id < 300 || id >= 600 ? 0 : id < 400 ? A : id <= 408 ? B : id < 500 ? C : p.prevWord & (B | C);
  return button && (button & (button - 1)) === 0 && p.prevWord & button ? button : 0;
}

// 2036 is shared by several move initializers, including shots whose update
// never branches on it. Only expose a held button before a charge branch.
export function meaningfulCharge(p: PlayerState) {
  const { actionId: id, sequenceId: sequence, poseId: pose } = p;
  if (id === 302 || id === 304)
    return sequence === 0 && pose < (id === 302 ? 4 : 5) ? chargeButton(p) : 0;
  if (id === 525 || id === 526) return sequence === 0 && pose < 7 ? chargeButton(p) : 0;
  if (id >= 550 && id <= 553) return sequence < 3 ? chargeButton(p) : 0;
  return 0;
}

export function sequenceRing(data: BattleData, action: number) {
  return moveSequences(data, 5, action);
}

export const chargeNormal = (id: number) => id === 302 || id === 304;
