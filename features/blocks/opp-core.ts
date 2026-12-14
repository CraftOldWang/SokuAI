/**
 * 【features/ 观测编码层】从本方视角编码对手状态。
 * 观测写入器传入本方席位，模块据此定位另一名玩家并计算相对量。
 */

import type { FeatureBlock } from '../types.ts';
import type { BattleData, BattleState, Side } from '../../battle/types.ts';
import { isOnGround } from '../../battle/queries/index.ts';
import { boundFeature } from './range.ts';

/** side 指观察者，将对手相对位置、运动和战斗状态写入 out。 */
export function writeOpponent(
  state: BattleState,
  side: Side,
  out: Float32Array,
  data?: BattleData,
  range: 'recipe' | 'legacy' = 'recipe',
) {
  const self = state.players[side];
  const opp = state.players[1 - side];
  const dir = self.direction === -1 ? -1 : 1;
  const oppDir = opp.direction === -1 ? -1 : 1;

  out[0] = ((opp.positionX - self.positionX) * dir) / 1280;
  out[1] = (opp.positionY - self.positionY) / 600;
  out[2] = (opp.speedX * (range === 'legacy' ? 1 : oppDir) * dir) / 20;
  out[3] = opp.speedY / 20;
  out[4] = +(data ? !isOnGround({ state, data }, opp) : opp.positionY > 0);
  out[5] = oppDir * dir;
  out[6] = opp.hp / 10000;
  out[7] = opp.spirit / 1000;
  out[8] = opp.hitstop / 20;
  out[9] = opp.comboCount / 20;
  out[10] = range === 'legacy' ? opp.untech / 60 : boundFeature(opp.untech / 60, 0, 2);
  out[11] = opp.poseFrame / 30;
  out[12] = opp.currentFrame / 60;

  out[14] = (state.weather?.active ?? 21) / 21;
  out[15] = (state.weather?.displayed ?? 21) / 21;
  out[16] = (state.weather?.timer ?? 0) / 999;
}
export const oppCore: FeatureBlock = {
  id: 'environment',
  /** 写入对手相对状态、天气和角色独热编码。 */
  write({ state, side, data }, { dense }) {
    writeOpponent(state, side, dense, data);
    const opp = state.players[1 - side];
    dense[13] = opp.maxSpirit / 1000;
    // One-hot opponent identity follows the relative motion and weather fields.
    if (opp.characterId >= 0 && opp.characterId < 20) dense[17 + opp.characterId] = 1;
  },
};
