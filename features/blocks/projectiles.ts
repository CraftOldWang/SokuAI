import type { FeatureBlock } from '../types.ts';
import { listActiveObjects } from '../../battle/queries/index.ts';

// Stable engine order within each seat, opposing projectiles first. Coordinates
// are world coordinates and ownerSide is the absolute seat, including P1 = 0.
export const projectiles: FeatureBlock = {
  id: 'projectiles',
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
