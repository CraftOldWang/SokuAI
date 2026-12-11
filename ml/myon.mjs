// 链路 3｜提取妖梦半灵本体和掩护弹状态；deliveryAllowed 用半灵忙碌时间判断预定指令能否送达。
import { copy } from '../battle/engine.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import { W as timeStop, y as short } from '../battle/game-rules.mjs';

// Initial 899 is spawned with customData[2] = 0. Its trails have 1 or 4 there.
export function persistentMyon(state, side) {
  if (state.players[side].characterId !== 5) return null;
  return (
    state.objectManagers[side].slots.find((o) => o?.actionId === 899 && o.customData?.[2] === 0) ??
    null
  );
}

// 899/5 spawns 801 with parameter 8. 899/2 shares the sprite but uses 15.
const coverShot = (o) =>
  o?.actionId === 801 &&
  o.sequenceId === 0 &&
  o.customData?.[3] === 8 &&
  o.collisionLimit > 0 &&
  o.collisionType === 0;

export function coverShots(state, side) {
  return state.objectManagers[side].slots.filter(coverShot);
}

export function hasCoverShot(state, side) {
  return state.objectManagers[side].slots.some(coverShot);
}

const forecastCache = new WeakMap();
export function myonBusyFrames(state, side, data) {
  const m = persistentMyon(state, side);
  if (!m || m.sequenceId === 0) return 0;
  const p = state.players[side],
    opp = state.players[1 - side];
  const end = { 2: 90, 5: 90, 9: 120, 10: 150 }[m.sequenceId];
  if (end && !short(p, timeStop) && !short(opp, timeStop) && ![602, 605].includes(p.actionId)) {
    return (
      m.hitstop + (p.actionId >= 50 && p.actionId < 150 ? 1 : Math.max(1, end + 1 - m.currentFrame))
    );
  }
  // The engine owns the bounds, hitstop, speed decay and spell transitions.
  // Forecast these under neutral future inputs once per immutable observation.
  let cache = forecastCache.get(state);
  if (!cache || cache.frame !== state.frame || cache.data !== data) {
    cache = { frame: state.frame, data, ticks: [] };
    forecastCache.set(state, cache);
  }
  if (cache.ticks[side] === undefined) {
    // The forecast owns its copy. Reuse it for the neutral walk so long
    // Myon actions don't clone the full live battle state on every tick.
    const branch = copy(state);
    const step = replayStepper(branch, data);
    let ticks = 0;
    do {
      step(0, 0);
      ticks++;
    } while (ticks < 600 && persistentMyon(branch, side)?.sequenceId > 0);
    cache.ticks[side] = ticks;
  }
  return cache.ticks[side];
}

// Player writes after advancing the move to this pose (or to sequence 1).
const releasePose = new Map([
  [410, -1],
  [411, 5],
  [412, 5],
  [414, -1],
  [415, 4],
  [416, -1],
  [560, 5],
  [561, 5],
  [565, -1],
  [566, -1],
  [570, -1],
  [571, -1],
  [572, -1],
  [573, -1],
]);
export function deliveryAllowed(ctx, target, tick) {
  const pose = releasePose.get(target);
  if (pose === undefined) return true;
  if (!persistentMyon(ctx.state, ctx.side)) return false;
  const busy = myonBusyFrames(ctx.state, ctx.side, ctx.data);
  if (!busy) return true;
  const poses = ctx.data.actionSequences(5, target).sequences[0].poses;
  const startup = poses
    .slice(0, pose < 0 ? poses.length : pose)
    .reduce((sum, q) => sum + q.duration, 0);
  // tick zero commits on the next live input. A write on the return tick is erased.
  return ctx.freeze + tick + 1 + startup > busy;
}

// 23 维按相对槽位写入：0–6 为本体存在、相对敌我位置和速度，7–14 为序列标志、动作帧与剩余忙碌时间。
// 15–16 读取 mem[2257] 和偏移 2258 的 i16 标志；17 是掩护弹数，18–21 是距对手最近的掩护弹相对位置与速度。
// 22 为调用方跟踪的可取消接触经过时间除以 30。
export const MYON_FEATURES = 23;
export function writeMyonFeatures(out, at, state, side, data, cancelContactAge) {
  const p = state.players[side],
    q = state.players[1 - side],
    m = persistentMyon(state, side);
  const relative = (obj, ref) => [
    ((obj.positionX - ref.positionX) * p.direction) / 1280,
    (obj.positionY - ref.positionY) / 600,
  ];
  const velocity = (obj) => [(obj.speedX * obj.direction * p.direction) / 20, obj.speedY / 20];
  if (m) {
    const s = m.sequenceId;
    out.set(
      [
        1,
        ...relative(m, q),
        ...relative(m, p),
        ...velocity(m),
        +(s === 0),
        +(s === 2),
        +(s === 3),
        +(s === 5),
        +[8, 9, 10].includes(s),
        +(s === 6),
        m.currentFrame / 90,
        myonBusyFrames(state, side, data) / 90,
      ],
      at,
    );
  }
  out[at + 15] = +!!p.mem[2257];
  out[at + 16] = +!!short(p, 2258);
  const shots = coverShots(state, side);
  out[at + 17] = shots.length / 4;
  if (shots.length) {
    const dist = (o) => Math.hypot(o.positionX - q.positionX, o.positionY - q.positionY);
    const nearest = shots.reduce((a, b) => (dist(a) <= dist(b) ? a : b));
    out.set([...relative(nearest, q), ...velocity(nearest)], at + 18);
  }
  out[at + 22] = cancelContactAge / 30;
}
