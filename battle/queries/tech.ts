import type { PlayerState } from '../types.ts';
export const inAirTech = (p: PlayerState) => p.actionId === 180 || p.actionId === 181;
export const techCandidate = (p: PlayerState) =>
  p.positionY > 0 &&
  p.actionId >= 50 &&
  p.actionId < 143 &&
  p.hp > 0 &&
  p.realLimit < 100 &&
  p.untech <= 8;
