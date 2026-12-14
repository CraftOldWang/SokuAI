/**
 * 【features/ 观测编码层】编码本方基础状态和双方动作编号。
 * 从角色字段计算运动、资源与动画进度，交给观测布局拼接。
 */

import type { FeatureBlock } from '../types.ts';
import type { PlayerState } from '../../battle/types.ts';
import { isOnGround } from '../../battle/queries/index.ts';
import { boundFeature, finiteOr } from './range.ts';

const STAGE_MIN_X = 40;
const STAGE_MAX_X = 1240;
/** 把单个角色的连续状态写进调用方提供的浮点数组。 */
export function writeSelfFeatures(
  self: PlayerState,
  out: Float32Array,
  airborne: boolean,
  range: 'recipe' | 'legacy' = 'recipe',
) {
  const dir = self.direction === -1 ? -1 : 1;
  const distFrontWall = dir === 1 ? STAGE_MAX_X - self.positionX : self.positionX - STAGE_MIN_X;
  const distBackWall = dir === 1 ? self.positionX - STAGE_MIN_X : STAGE_MAX_X - self.positionX;

  out[0] = self.positionY / 600;
  out[1] = (self.speedX * dir) / 20;
  out[2] = self.speedY / 20;
  out[3] = +airborne;
  out[4] = distFrontWall / 1280;
  out[5] = distBackWall / 1280;
  out[6] = self.hp / 10000;
  out[7] = self.spirit / 1000;
  out[8] =
    range === 'legacy' ? (self.maxSpirit || 1000) / 1000 : boundFeature(self.maxSpirit / 1000) || 1;
  out[9] = self.hitstop / 20;
  out[10] = self.airDashCount / 3;
  out[11] = self.groundDashCount / 3;
  out[12] = self.comboCount / 20;
  out[13] = self.comboLimit / 100;
  out[14] = range === 'legacy' ? self.untech / 60 : boundFeature(self.untech / 60, 0, 2);
  out[15] = self.poseFrame / 30;
  out[16] = self.currentFrame / 60;
}

/** 按姿势下标和姿势内进度估算零到一的完成度，序列长度的单位是姿势。 */
export function sequenceProgress(player: PlayerState) {
  // The engine stores sequenceLength in poses and currentFrame in frames.
  if (!(player.sequenceLength > 0)) return 0;
  const poseProgress = player.poseDuration > 0 ? player.poseFrame / player.poseDuration : 0;
  return Math.max(0, Math.min(1, (player.poseId + poseProgress) / player.sequenceLength));
}

export const selfCore: FeatureBlock = {
  id: 'self',
  /** 编码本方资源与姿势进度，并追加连段和碰撞信息。 */
  write({ state, side, data }, { dense: out }) {
    const self = state.players[side];
    writeSelfFeatures(self, out, !isOnGround({ state, data }, self));
    out[17] = self.sequenceId / 10;
    out[18] = self.poseId / 30;
    out[19] = self.poseCancellable ? 1 : 0;
    out[20] = self.poseHighJumpCancellable ? 1 : 0;
    out[21] = self.collisionType === 1 || self.collisionType === 7 ? 1 : 0;
    out[22] = self.poseDuration > 0 ? Math.min(2, self.poseFrame / self.poseDuration) : 0;
    out[23] = sequenceProgress(self);
    out[24] = finiteOr(self.comboRate, 1);
    out[25] = (self.comboDamage ?? 0) / 5000;
    out[26] = (self.realLimit ?? 0) / 100;
    out[27] = self.damageLimited ? 1 : 0;
    out[28] = (self.collisionType ?? 0) / 10;
  },
};
export const actions: FeatureBlock = {
  id: 'actions',
  /** 按先己后敌写招式编号加一，零留给缺失或超出动作表的编号。 */
  write({ state, side }, { tokens }) {
    const token = (id: number) => (Number.isInteger(id) && id >= 0 && id < 1024 ? id + 1 : 0);
    tokens[0] = token(state.players[side].actionId);
    tokens[1] = token(state.players[1 - side].actionId);
  },
};
