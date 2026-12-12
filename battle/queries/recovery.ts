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
