// 链路 4 · 惩罚窗口用的收招帧数。recoveryLeft 接受姿势序列、当前位置和已出招标志，返回首次能取消或防御前的剩余帧数。
const poseCache = new WeakMap();

// The post-active tail ends on the first cancellable pose or available guard.
// The caller witnesses attack activity or a projectile release before using it.
export function recoveryLeft(poses, index, elapsed, released) {
  if (!released || !poses?.[index]) return 0;
  let tail = poseCache.get(poses);
  if (!tail) {
    tail = [];
    let laterHit = false;
    // 从末端倒推：当前位置及以后还有攻击框时返回零，避免把多段攻击之间的空档计作收招。
    for (let i = poses.length - 1; i >= 0; i--) {
      const pose = poses[i];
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
