const poseCache = new WeakMap();

// The post-active tail ends on the first cancellable pose or available guard.
// The caller witnesses attack activity or a projectile release before using it.
export function recoveryLeft(poses, index, elapsed, released) {
  if (!released || !poses?.[index]) return 0;
  let tail = poseCache.get(poses);
  if (!tail) {
    tail = [];
    let laterHit = false;
    for (let i = poses.length - 1; i >= 0; i--) {
      const pose = poses[i];
      laterHit ||= Boolean(pose.hitBoxes.length);
      tail[i] = laterHit || pose.cancellable || pose.highJumpCancellable || pose.flags?.guardAvailable
        ? 0 : pose.duration + (tail[i + 1] ?? 0);
    }
    poseCache.set(poses, tail);
  }
  return Math.max(0, tail[index] - elapsed);
}
