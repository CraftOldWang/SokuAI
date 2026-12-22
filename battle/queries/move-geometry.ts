import type { BattleObject, AttackBox, Box, MoveFrame, PlayerState } from '../types.ts';
import {
  B as readFloat32,
  pa as sineDegrees,
  qa as cosineDegrees,
  r as multiplyCollisionCoordinate,
} from '../core/game-rules.mjs';
import { hasMemImage } from './combat-fields.ts';

const ROTATION_Z = 300;
const PIVOT_X = 264;
const PIVOT_Y = 268;
const BOX_STRIDE = 4;
const MAX_BOXES = 5;

export const EDGE_SOURCE = {
  MISSING: 0,
  CURRENT_ATTACK: 1,
  NEXT_ATTACK: 2,
  CURRENT_HURT: 3,
} as const;

export interface MoveGeometryScratch {
  readonly attackBounds: Int32Array;
  readonly hurtBounds: Int32Array;
  gapX: number;
  gapY: number;
  source: number;
}

export function createMoveGeometryScratch(): MoveGeometryScratch {
  return {
    attackBounds: new Int32Array(MAX_BOXES * BOX_STRIDE),
    hurtBounds: new Int32Array(MAX_BOXES * BOX_STRIDE),
    gapX: 0,
    gapY: 0,
    source: EDGE_SOURCE.MISSING,
  };
}

function signed16(value: number): number {
  return (value << 16) >> 16;
}

/** Project the engine's opposing rectangle corners and two rotation vectors. */
export function projectMoveBoxes(
  player: PlayerState | BattleObject,
  boxes: readonly Box[],
  rotates: boolean,
  attack: boolean,
  bounds: Int32Array,
  angle = rotates && hasMemImage(player.mem) ? signed16(readFloat32(player, ROTATION_Z)) : 0,
  pivotX = rotates && hasMemImage(player.mem) ? signed16(readFloat32(player, PIVOT_X)) : 0,
  pivotY = rotates && hasMemImage(player.mem) ? signed16(-Math.trunc(readFloat32(player, PIVOT_Y))) : 0,
): number {
  const count = Math.min(boxes.length, MAX_BOXES);
  const facingRight = (player.direction & 255) === 1;
  const x = Math.ceil(player.positionX) | 0;
  const y = Math.ceil(player.positionY) | 0;
  const sin = rotates ? sineDegrees(angle) : 0;
  const cos = rotates ? cosineDegrees(angle) : 1;

  for (let i = 0; i < count; i++) {
    const box = boxes[i];
    let left = box.left | 0;
    let top = box.top | 0;
    let right = box.right | 0;
    let bottom = box.bottom | 0;
    const extra = attack && (box as AttackBox).hasExtra ? (box as AttackBox).extra : null;
    let edgeY1 = 0;
    let edgeY2 = 0;
    let rotated = false;
    if (extra) {
      rotated = true;
      edgeY1 = extra.top | 0;
      edgeY2 = extra.bottom | 0;
    } else if (rotates) {
      rotated = true;
      const width = (right - left) | 0;
      const height = (bottom - top) | 0;
      const widthSin = multiplyCollisionCoordinate(width, sin) | 0;
      const heightCos = multiplyCollisionCoordinate(height, cos) | 0;

      // The collision engine chooses opposite corners according to the angle quadrant.
      if (cos < 0) {
        const opposite = left;
        left = right;
        right = opposite;
      }
      if (sin >= 0) {
        const opposite = top;
        top = bottom;
        bottom = opposite;
      }
      if (sin < 0) {
        edgeY1 = cos < 0 ? heightCos : widthSin;
        edgeY2 = cos < 0 ? -widthSin : heightCos;
      } else {
        edgeY1 = cos < 0 ? -widthSin : -heightCos;
        edgeY2 = cos < 0 ? -heightCos : widthSin;
      }

      const ax = left - pivotX;
      const ay = top - pivotY;
      const bx = right - pivotX;
      const by = bottom - pivotY;
      left =
        ((multiplyCollisionCoordinate(ax | 0, cos) | 0) -
          (multiplyCollisionCoordinate(ay | 0, sin) | 0) +
          pivotX) |
        0;
      top =
        ((multiplyCollisionCoordinate(ax | 0, sin) | 0) +
          (multiplyCollisionCoordinate(ay | 0, cos) | 0) +
          pivotY) |
        0;
      right =
        ((multiplyCollisionCoordinate(bx | 0, cos) | 0) -
          (multiplyCollisionCoordinate(by | 0, sin) | 0) +
          pivotX) |
        0;
      bottom =
        ((multiplyCollisionCoordinate(bx | 0, sin) | 0) +
          (multiplyCollisionCoordinate(by | 0, cos) | 0) +
          pivotY) |
        0;
    }

    const offset = i * BOX_STRIDE;
    const worldLeft = (facingRight ? x + left : x - right) | 0;
    const worldRight = (facingRight ? x + right : x - left) | 0;
    const firstY = (y - (facingRight || !rotated ? top : bottom)) | 0;
    const lastY = (y - (facingRight || !rotated ? bottom : top)) | 0;
    const otherY1 = (facingRight ? firstY - edgeY1 : firstY + edgeY2) | 0;
    const otherY2 = (facingRight ? firstY - edgeY2 : firstY + edgeY1) | 0;
    bounds[offset] = Math.min(worldLeft, worldRight);
    bounds[offset + 1] = Math.max(worldLeft, worldRight);
    bounds[offset + 2] = Math.min(firstY, lastY, otherY1, otherY2);
    bounds[offset + 3] = Math.max(firstY, lastY, otherY1, otherY2);
  }
  return count;
}

function hurtBoxes(frame: MoveFrame): readonly Box[] {
  return frame.frameFlags.atkAsHit ? frame.attackBoxes : frame.hurtBoxes;
}

function signedGap(aMin: number, aMax: number, bMin: number, bMax: number): number {
  if (bMin > aMax) return bMin - aMax;
  if (bMax < aMin) return bMax - aMin;
  return 0;
}

/** Write the closest pair's signed gaps in forward-positive X and upward-positive Y. */
export function writeMoveEdgeGap(
  attacker: PlayerState,
  defender: PlayerState,
  current: MoveFrame | undefined,
  next: MoveFrame | undefined,
  target: MoveFrame | undefined,
  scratch: MoveGeometryScratch,
): void {
  scratch.source = EDGE_SOURCE.MISSING;
  scratch.gapX = 0;
  scratch.gapY = 0;
  if (!target) return;
  const defenseBoxes = hurtBoxes(target);
  if (!defenseBoxes.length) return;

  let attackCount: number;
  if (current?.attackBoxes.length) {
    scratch.source = EDGE_SOURCE.CURRENT_ATTACK;
    attackCount = projectMoveBoxes(
      attacker,
      current.attackBoxes,
      current.frameFlags.unk400000,
      true,
      scratch.attackBounds,
    );
  } else if (next?.attackBoxes.length) {
    scratch.source = EDGE_SOURCE.NEXT_ATTACK;
    attackCount = projectMoveBoxes(
      attacker,
      next.attackBoxes,
      next.frameFlags.unk400000,
      true,
      scratch.attackBounds,
    );
  } else if (current && hurtBoxes(current).length) {
    scratch.source = EDGE_SOURCE.CURRENT_HURT;
    attackCount = projectMoveBoxes(
      attacker,
      hurtBoxes(current),
      current.frameFlags.unk800000,
      false,
      scratch.attackBounds,
    );
  } else {
    return;
  }

  if (
    !Number.isFinite(attacker.positionX) ||
    !Number.isFinite(attacker.positionY) ||
    !Number.isFinite(defender.positionX) ||
    !Number.isFinite(defender.positionY)
  ) {
    scratch.gapX = Number.NaN;
    scratch.gapY = Number.NaN;
    return;
  }

  const hurtCount = projectMoveBoxes(
    defender,
    defenseBoxes,
    target.frameFlags.unk800000,
    false,
    scratch.hurtBounds,
  );
  const a = scratch.attackBounds;
  const h = scratch.hurtBounds;
  const sign = (attacker.direction & 255) === 1 ? 1 : -1;
  let best = Infinity;
  for (let i = 0; i < attackCount * BOX_STRIDE; i += BOX_STRIDE) {
    for (let j = 0; j < hurtCount * BOX_STRIDE; j += BOX_STRIDE) {
      const dx = signedGap(a[i], a[i + 1], h[j], h[j + 1]);
      const dy = signedGap(a[i + 2], a[i + 3], h[j + 2], h[j + 3]);
      const distance = dx * dx + dy * dy;
      if (distance >= best) continue;
      best = distance;
      scratch.gapX = dx === 0 ? 0 : dx * sign;
      scratch.gapY = dy;
    }
  }
}
