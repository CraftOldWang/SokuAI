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

/** 只需判断掩护是否存在时，在首个匹配物件处停止。 */
export function hasCoverShot(state: BattleState, side: Side) {
  return state.objectManagers[side].slots.some(coverShot);
}

const forecastCache = new WeakMap<
  BattleState,
  { frame: number; data: BattleData; ticks: number[] }
>();
/** 先查半灵动作的结束时机，必要时用空输入推演并按席位缓存结果。 */
export function myonBusyFrames(state: BattleState, side: Side, data: BattleData) {
  const m = persistentMyon(state, side);
  if (!m || m.sequenceId === 0) return 0;
  const p = state.players[side],
    opp = state.players[1 - side];
  const end = ({ 2: 90, 5: 90, 9: 120, 10: 150 } as Record<number, number>)[m.sequenceId];
  if (end && !getTimeStopFrames(p) && !getTimeStopFrames(opp) && ![602, 605].includes(p.actionId)) {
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
/** 比较指令写入时刻和半灵归还时刻，同帧写入会被清掉，须更晚到达。 */
export function deliveryAllowed(ctx: Context, target: number, tick: number) {
  const pose = releasePose.get(target);
  if (pose === undefined) return true;
  if (!persistentMyon(ctx.state, ctx.side)) return false;
  const busy = myonBusyFrames(ctx.state, ctx.side, ctx.data);
  if (!busy) return true;
  const poses = moveSequences(ctx.data, 5, target)?.[0]?.poses;
  if (!poses) return false;
  const startup = poses
    .slice(0, pose < 0 ? poses.length : pose)
    .reduce((sum, q) => sum + q.duration, 0);
  // tick zero commits on the next live input. A write on the return tick is erased.
  return ctx.freeze + tick + 1 + startup > busy;
}
