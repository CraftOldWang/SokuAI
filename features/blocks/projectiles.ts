/**
 * 【features/ 观测编码层】将仍有碰撞次数的场上物件填入固定槽位。
 * 敌我分别预留槽位，按引擎顺序取样，并从观察者视角编码相对运动。
 */

import type { FeatureBlock } from '../types.ts';
import { collectLegacyProjectileSlots } from '../../battle/queries/index.ts';
import type { BattleObject } from '../../battle/types.ts';
import { boundFeature } from './range.ts';

const ENEMY_SLOTS = 12;
const slots: Readonly<BattleObject>[] = [];

/** 以场地尺度和常见移动速度归一化，敌方编号为一，己方为二。 */
export const projectiles: FeatureBlock = {
  id: 'projectiles',
  /** 前十二槽留给敌方，末四槽留给己方，空槽保持零。 */
  write({ state, side }, { dense, tokens, validityMask }) {
    const self = state.players[side];
    const facing = self.direction === -1 ? -1 : 1;
    for (const friendly of [false, true]) {
      const owner = friendly ? side : 1 - side;
      let slot = friendly ? ENEMY_SLOTS : 0;
      const end = friendly ? validityMask.length : ENEMY_SLOTS;
      for (const obj of collectLegacyProjectileSlots(
        state.objectManagers[owner],
        end - slot,
        slots,
      )) {
        const at = slot * 4;
        dense[at] = boundFeature(((obj.positionX - self.positionX) * facing) / 1280);
        dense[at + 1] = boundFeature((obj.positionY - self.positionY) / 600);
        dense[at + 2] = boundFeature((obj.speedX * obj.direction * facing - self.speedX) / 20);
        dense[at + 3] = boundFeature((obj.speedY - self.speedY) / 20);
        tokens[slot] = friendly ? 2 : 1;
        validityMask[slot++] = 1;
      }
      slots.length = 0;
    }
  },
};
