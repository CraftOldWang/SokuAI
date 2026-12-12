/**
 * 【battle/ 仿真防腐层】从静态姿势表估算出招后的不可操作时间。
 * 招式查询传入当前进度，按姿势表缓存可取消或防御前的尾段长度。
 */

import type { Box } from '../../types/soku.d.ts';

type RecoveryPose = {
  readonly hitBoxes: readonly Box[];
  readonly duration: number;
  readonly cancellable?: boolean;
  readonly highJumpCancellable?: boolean;
  readonly flags?: { readonly guardAvailable?: boolean };
};

// Action poses from the data provider are static and shared across frames.
const poseCache = new WeakMap<readonly RecoveryPose[], number[]>();

/** Remaining post-active frames until a cancel or guard becomes available. */
/** 从收招尾段扣除当前姿势已过帧数，尚未释放或缺少姿势时返回零。 */
export function recoveryLeft(
  poses: readonly RecoveryPose[] | undefined,
  index: number,
  elapsed: number,
  released: boolean,
): number {
  if (!released || !poses?.[index]) return 0;
  let tail = poseCache.get(poses);
  if (!tail) {
    tail = [];
    let laterHit = false;
    for (let i = poses.length - 1; i >= 0; i--) {
      const pose = poses[i];
      // An interval between active poses is part of the attack.
      laterHit ||= Boolean(pose.hitBoxes.length);
      tail[i] =
        laterHit || pose.cancellable || pose.highJumpCancellable || pose.flags?.guardAvailable
          ? 0
          : pose.duration + (tail[i + 1] ?? 0);
    }
    poseCache.set(poses, tail);
  }
  return Math.max(0, tail[index] - elapsed);
}
