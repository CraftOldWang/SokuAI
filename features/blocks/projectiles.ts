/**
 * 【features/ 观测编码层】将仍有碰撞次数的场上物件填入固定槽位。
 * 按引擎顺序优先写敌方物件，模型用有效位过滤未填满的槽。
 */

import type { FeatureBlock } from '../types.ts';
import { listActiveObjects } from '../../battle/queries/index.ts';

// Stable engine order within each seat, opposing projectiles first. Coordinates
// are world coordinates and ownerSide is the absolute seat, including P1 = 0.
/** 坐标使用世界坐标，所属方存绝对席位，P1 为零。 */
export const projectiles: FeatureBlock = {
  id: 'projectiles',
  /** 按敌方优先顺序填充有效物件，槽位用尽后停止。 */
  write({ state, side }, { dense, tokens, validityMask }) {
    let slot = 0;
    for (let seat = 0; seat < 2; seat++) {
      const owner = seat === 0 ? 1 - side : side;
      for (const obj of listActiveObjects(state.objectManagers[owner])) {
        if (slot === validityMask.length) return;
        if (!obj || obj.actionId === 899 || obj.collisionLimit <= 0) continue;
        const at = slot * 4;
        dense[at] = obj.positionX;
        dense[at + 1] = obj.positionY;
        dense[at + 2] = obj.speedX * obj.direction;
        dense[at + 3] = obj.speedY;
        tokens[slot] = owner;
        validityMask[slot++] = 1;
      }
    }
  },
};
