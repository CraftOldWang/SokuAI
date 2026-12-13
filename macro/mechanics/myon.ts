/**
 * 【macro/ 宏动作层】跟踪妖梦半灵本体、掩护弹和分身的活动状态。
 * 观测编码读取物件，规划器据此判断新指令能否及时送达半灵。
 */

import type {
  BattleState,
  BattleData,
  PlayerState,
  Side,
  BattleObject,
} from '../../battle/types.ts';
import { getTimeStopFrames, moveSequences, readActorInt16 } from '../../battle/queries/index.ts';
import { cloneBattleState as copy } from '../../battle/state.ts';
import { replayStepper } from '../../battle/forecast/index.ts';

type Context = { state: BattleState; side: Side; data: BattleData; freeze: number };
/** 读取本方分身剩余帧数，使用角色内存中的有符号短整数。 */
export const cloneTimer = (p: PlayerState) => readActorInt16(p, 2262);
/** 只有分身计时仍为正时才计作生效。 */
export const cloneActive = (p: PlayerState) => cloneTimer(p) > 0;
// Initial 899 is spawned with customData[2] = 0. Its trails have 1 or 4 there.
/** 按生成参数从同编号物件中区分半灵本体与残影。 */
export function persistentMyon(state: BattleState, side: Side) {
  if (state.players[side].characterId !== 5) return null;
  return (
    state.objectManagers[side].slots.find((o) => o?.actionId === 899 && o.customData?.[2] === 0) ??
    null
  );
}

// 899/5 spawns 801 with parameter 8. 899/2 shares the sprite but uses 15.
const coverShot = (o: BattleObject | null | undefined): o is BattleObject =>
  o?.actionId === 801 &&
  o.sequenceId === 0 &&
  o.customData?.[3] === 8 &&
  o.collisionLimit > 0 &&
  o.collisionType === 0;

/** 筛出本方半灵产生的掩护弹，排除外观相同的其他射击。 */
export function coverShots(state: BattleState, side: Side) {
  return state.objectManagers[side].slots.filter(coverShot);
}

/** Count cover shots and keep the nearest in slot order on ties. */
export function nearestCoverShot(state: BattleState, side: Side) {
  const target = state.players[1 - side];
  const { slots } = state.objectManagers[side];
  let count = 0;
  let nearest: BattleObject | undefined;
  let distance = 0;
  for (let i = 0; i < slots.length; i++) {
    const shot = slots[i];
    if (!coverShot(shot)) continue;
    count++;
    const next = Math.hypot(shot.positionX - target.positionX, shot.positionY - target.positionY);
    if (!nearest || !(distance <= next)) {
      nearest = shot;
      distance = next;
    }
  }
  return { count, nearest };
}

/** 只需判断掩护是否存在时，在首个匹配物件处停止。 */
export function hasCoverShot(state: BattleState, side: Side) {
  return state.objectManagers[side].slots.some(coverShot);
}

const forecastCache = new WeakMap<
  BattleState,
  { frame: number; data: BattleData; ticks: number[] }
>();
/** 先查半灵动作的结束时机，必要时用空输入推演并按席位缓存结果。 */
export function myonBusyFrames(
  state: BattleState,
  side: Side,
  data: BattleData,
  m = persistentMyon(state, side),
) {
  if (!m || m.sequenceId === 0) return 0;
  const p = state.players[side],
    opp = state.players[1 - side];
  const end = busyEnd[m.sequenceId];
  if (
    end &&
    !getTimeStopFrames(p) &&
    !getTimeStopFrames(opp) &&
    p.actionId !== 602 &&
    p.actionId !== 605
  ) {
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
    } while (ticks < 600 && (persistentMyon(branch, side)?.sequenceId ?? 0) > 0);
    cache.ticks[side] = ticks;
  }
  return cache.ticks[side];
}

const busyEnd: Partial<Record<number, number>> = { 2: 90, 5: 90, 9: 120, 10: 150 };

/** Values available to a replay or live adapter. Trails (899/1, 899/4) are excluded. */
export interface MyonFacts {
  sequence: number;
  frame: number;
  hitstop: number;
  hp: number;
  x: number;
  facing: number;
  angle: number;
  speed: number;
  timer: number;
  ownerStop: number;
}

export function myonFacts(p: PlayerState, m: BattleObject | null): MyonFacts | null {
  return (
    m && {
      sequence: m.sequenceId,
      frame: m.currentFrame,
      hitstop: m.hitstop,
      hp: m.hp,
      x: m.positionX,
      facing: m.direction,
      angle: m.customData[0],
      speed: m.customData[1],
      timer: cloneTimer(p),
      ownerStop: getTimeStopFrames(p),
    }
  );
}

interface MyonOwner {
  actionId: number;
  sequenceId: number;
  currentFrame: number;
  hitstop: number;
  timeStop: number;
}

/** Object time continues during owner hitstop. Ordinary objects pause for either spell stop. */
export function staticMyonBusy(m: MyonFacts | null, p: MyonOwner, data: BattleData) {
  if (!m?.sequence) return 0;
  const stop = Math.max(0, p.timeStop);
  const spell = p.actionId === 602 || p.actionId === 605;
  if (m.sequence === 7) {
    const cancelled = p.actionId >= 600 && p.actionId < 700 && (!spell || !p.sequenceId);
    return Math.min(600, Math.max(stop + 1, cancelled ? 1 : m.timer));
  }
  if (spell && p.sequenceId < 3) {
    // The short spell loops sequence 1 through frame 40. Both spells start
    // the clone timer on entry to sequence 3. The reference caps at 600.
    if (p.actionId === 605) return 600;
    const ring = moveSequences(data, 5, p.actionId);
    let ticks = 240 + p.hitstop + stop - p.currentFrame;
    for (let i = p.sequenceId; i < 3; i++)
      ticks += i === 1 ? 41 : (ring?.[i].poses.reduce((sum, pose) => sum + pose.duration, 0) ?? 0);
    return Math.min(600, ticks);
  }
  const wait = Math.max(m.ownerStop, stop) + m.hitstop;
  const hurt = p.actionId >= 50 && p.actionId < 150;
  const end = busyEnd[m.sequence];
  if (end) return wait + (hurt ? 1 : Math.max(1, end + 1 - m.frame));
  if (m.sequence !== 3 && m.sequence !== 8) return wait + 1;
  // 6C and 22B/C test the old position before moving. Stop at the
  // first out-of-bounds sample, or after the 14th travelling frame.
  let travel = hurt || m.hp < 0 || m.x < -100 || m.x > 1380 ? 0 : Math.max(0, 14 - m.frame);
  const vx = Math.fround(Math.cos((m.angle * Math.PI) / 180) * m.speed) * m.facing;
  if (vx && travel)
    travel = Math.min(travel, 1 + Math.floor((vx > 0 ? 1380 - m.x : m.x + 100) / Math.abs(vx)));
  // 22 loses four units of speed on each subsequent tick, including the last.
  return wait + travel + (m.sequence === 8 ? Math.max(1, Math.ceil(m.speed / 4)) : 1);
}

export function myonBusyFramesStatic(
  state: BattleState,
  side: Side,
  data: BattleData,
  m = persistentMyon(state, side),
) {
  if (!m?.sequenceId) return 0;
  const p = state.players[side];
  return staticMyonBusy(
    myonFacts(p, m),
    {
      actionId: p.actionId,
      sequenceId: p.sequenceId,
      currentFrame: p.currentFrame,
      hitstop: p.hitstop,
      timeStop: getTimeStopFrames(state.players[1 - side]),
    },
    data,
  );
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
const startups = new WeakMap<BattleData, Map<number, number>>();
function deliveryStartup(data: BattleData, target: number, pose: number) {
  let durations = startups.get(data);
  if (!durations) startups.set(data, (durations = new Map()));
  if (durations.has(target)) return durations.get(target)!;
  const poses = moveSequences(data, 5, target)?.[0]?.poses;
  let startup = -1;
  if (poses) {
    startup = 0;
    const end = pose < 0 ? poses.length : Math.min(pose, poses.length);
    for (let i = 0; i < end; i++) startup += poses[i].duration;
  }
  durations.set(target, startup);
  return startup;
}

export type MyonDelivery = { present: boolean; busy: number };

export function myonDelivery({ state, side, data }: Context): MyonDelivery {
  const myon = persistentMyon(state, side);
  return { present: myon !== null, busy: myonBusyFrames(state, side, data, myon) };
}

/** 比较指令写入时刻和半灵归还时刻，同帧写入会被清掉，须更晚到达。 */
export function deliveryAllowed(
  ctx: Context,
  target: number,
  tick: number,
  delivery?: MyonDelivery,
) {
  const pose = releasePose.get(target);
  if (pose === undefined) return true;
  return canDeliverMyon(ctx.data, ctx.freeze, target, tick, delivery ?? myonDelivery(ctx));
}

export function canDeliverMyon(
  data: BattleData,
  freeze: number,
  target: number,
  tick: number,
  { present, busy }: MyonDelivery,
) {
  const pose = releasePose.get(target);
  if (pose === undefined) return true;
  if (!present) return false;
  if (!busy) return true;
  const startup = deliveryStartup(data, target, pose);
  // tick zero commits on the next live input. A write on the return tick is erased.
  return startup >= 0 && freeze + tick + 1 + startup > busy;
}
