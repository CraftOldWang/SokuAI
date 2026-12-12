import type { FeatureBlock } from '../types.ts';
import type { BattleState, Side } from '../../battle/types.ts';

export function writeOpponent(state: BattleState, side: Side, out: Float32Array) {
  const self = state.players[side];
  const opp = state.players[1 - side];
  const dir = self.direction === -1 ? -1 : 1;
  const oppDir = opp.direction === -1 ? -1 : 1;

  out[0] = ((opp.positionX - self.positionX) * dir) / 1280;
  out[1] = (opp.positionY - self.positionY) / 600;
  out[2] = (opp.speedX * dir) / 20;
  out[3] = opp.speedY / 20;
  out[4] = opp.airborne ? 1 : 0;
  out[5] = oppDir * dir;
  out[6] = opp.hp / 10000;
  out[7] = opp.spirit / 1000;
  out[8] = opp.hitstop / 20;
  out[9] = opp.comboCount / 20;
  out[10] = opp.untech / 60;
  out[11] = opp.poseFrame / 30;
  out[12] = opp.currentFrame / 60;

  out[14] = (state.weather?.active ?? 21) / 21;
  out[15] = (state.weather?.displayed ?? 21) / 21;
  out[16] = (state.weather?.timer ?? 0) / 999;
}
export const oppCore: FeatureBlock = {
  id: 'environment',
  write({ state, side }, { dense }) {
    writeOpponent(state, side, dense);
    const opp = state.players[1 - side];
    dense[13] = opp.maxSpirit / 1000;
    // One-hot opponent identity follows the relative motion and weather fields.
    if (opp.characterId >= 0 && opp.characterId < 20) dense[17 + opp.characterId] = 1;
  },
};
