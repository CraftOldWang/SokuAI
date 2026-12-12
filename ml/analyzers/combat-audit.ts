/**
 * 【ml/analyzers/ 对局分析层】追踪妖梦出招及其后续分身、符卡和派生物件的效果。
 * 采样统计和奖励模块用前后帧及事件把命中或破防归回原招。
 */

import type {
  BattleData,
  BattleState,
  PlayerState,
  EngineEvent,
  Side,
} from '../../battle/types.ts';
import type { BattleObserver, ObserverFrame } from './observer.ts';
import type { BattleEvent } from '../../battle/events.ts';
import { didCycleHand } from '../../macro/planner/youmu.ts';
interface SpellCast {
  id: number;
  characterId: number;
  blocked: boolean;
  chip: boolean;
  effective: boolean;
  confirmed: boolean;
  trueHit: boolean;
  guardCrush: boolean;
  costScale?: number;
  damageContact?: boolean;
}

// 链路 4 · 妖梦战斗事件归因。cloneWindows 跟踪分身窗口，spellWindows 把直接攻击及派生弹体的命中、防御、削血和破防归回对应施法。
/** 在战斗审计中识别防御动作，供统计防御接触。 */
export const guard = (id: number) => id >= 150 && id <= 166;
/** 识别地面和空中破防，供分身窗口计算效果。 */
export const crush = (id: number) => id === 143 || id === 145;
/** 按审计使用的受击动作区间判断是否仍处于受击状态。 */
export const hitstun = (id: number) => id >= 50 && id <= 99;
/** 筛出符卡动作，供施法次数和派生攻击归因共用。 */
export const spellAction = (id: number) => id >= 600 && id < 690;
export const cloneDuration = Object.freeze({ 602: 240, 605: 600 });
// The engine's signed short at offset 2262, also read by its Lua runtime.
/** 从角色内存读取分身计时，供统计有效窗口。 */
export const cloneTimer = (p: Pick<PlayerState, 'mem'>) =>
  (((p.mem?.[2262] ?? 0) | ((p.mem?.[2263] ?? 0) << 8)) << 16) >> 16;
/** 同时核对角色和招式编号，将妖梦分身限定为 602 或 605。 */
export const cloneSpell = (id: number, char: number): id is 602 | 605 =>
  char === 5 && Object.hasOwn(cloneDuration, id);

/** 建立分身持续期跟踪器，逐帧按施法编号回报窗口内的统计增量。 */
export function cloneWindows(
  side: Side,
  report: (
    id: 602 | 605,
    metric: 'Casts' | 'ActiveFrames' | 'Damage' | 'GuardCrushes',
    amount: number,
  ) => void,
) {
  let cast: { id: 602 | 605; frames: number } | undefined;
  return (before: BattleState, after: BattleState, roundEnd: boolean, crushed: boolean) => {
    const p = after.players[side],
      old = before.players[side];
    if (p.characterId !== 5) return;
    const id = p.actionId;
    const timer = cloneTimer(p);
    const entered = id !== old.actionId;
    if (entered && spellAction(id)) {
      cast = cloneSpell(id, p.characterId) ? { id, frames: 0 } : undefined;
      if (cast) report(cast.id, 'Casts', 1);
    }
    if (cast && timer > 0 && cast.frames < cloneDuration[cast.id]) {
      cast.frames++;
      report(cast.id, 'ActiveFrames', 1);
      report(
        cast.id,
        'Damage',
        (before.players[1 - side].hp ?? 0) - (after.players[1 - side].hp ?? 0),
      );
      if (crushed) report(cast.id, 'GuardCrushes', 1);
    } else if (cast?.frames || (!timer && id !== cast?.id)) cast = undefined;
    if (roundEnd) cast = undefined;
  };
}

// A spell can finish its animation before its objects finish attacking.
// Keep the cast alive while its own objects or their descendants are live.
function confirmedAtStart(
  p: PlayerState,
  foe: PlayerState,
  data: BattleData | undefined,
  released: boolean,
) {
  if (hitstun(foe.actionId) || crush(foe.actionId)) return true;
  if (
    !data?.actionSequences ||
    !(foe.actionId >= 300 && foe.actionId < 690) ||
    Math.abs(p.positionX - foe.positionX) > 350 ||
    Math.abs(p.positionY - foe.positionY) > 160
  )
    return false;
  const group = data.actionSequences(foe.characterId, foe.actionId);
  if (!('sequences' in group)) return false;
  const poses = group.sequences[foe.sequenceId]?.poses;
  const pose = poses?.[foe.poseId];
  if (
    !pose ||
    pose.cancellable ||
    pose.highJumpCancellable ||
    pose.flags?.guardAvailable ||
    poses.slice(foe.poseId).some((frame) => frame.hitBoxes.length)
  )
    return false;
  return (
    released ||
    poses.slice(0, foe.poseId).some((frame) => frame.hitBoxes.length) ||
    (foe.characterId === 6 &&
      (foe.actionId === 564 || (foe.actionId === 560 && foe.sequenceId === 5)))
  );
}

/** 施法动画结束后继续跟踪仍在场的派生物件，直到可以结算该次施法。 */
export function spellWindows(
  side: Side,
  accepts: (id: number, characterId: number) => boolean,
  onStart: (cast: SpellCast, old: PlayerState, player: PlayerState) => void,
  onEnd: (cast: SpellCast, unresolved: boolean) => void,
  data?: BattleData,
) {
  const casts = new Set<SpellCast>(),
    objects = new Map<number, SpellCast>(),
    events: EngineEvent[] = [];
  let active: SpellCast | undefined,
    released = false;
  /** 结束采样时结清仍未关闭的施法记录。 */
  function finish(cast: SpellCast, unresolved = false) {
    casts.delete(cast);
    onEnd(cast, unresolved);
  }
  return {
    /** 把引擎记录匹配到仍在跟踪的施法和派生物件。 */
    event(e: EngineEvent) {
      if (
        ['spawn', 'chip', 'comboHit', 'blockedContact', 'projectileBlocked', 'guardCrush'].includes(
          e.kind,
        )
      )
        events.push(e);
    },
    /** 跟随动作和场上物件更新施法窗口，结束时结算效果。 */
    frame(before: BattleState, after: BattleState, terminal = false) {
      const p = after.players[side],
        old = before.players[side];
      const foe = after.players[1 - side];
      const previous = active;
      if (active?.id !== p.actionId) active = undefined;
      if (p.actionId !== old.actionId && accepts(p.actionId, p.characterId)) {
        active = {
          id: p.actionId,
          characterId: p.characterId,
          blocked: false,
          chip: false,
          effective: false,
          confirmed: confirmedAtStart(old, before.players[1 - side], data, released),
          trueHit: false,
          guardCrush: false,
        };
        casts.add(active);
        onStart(active, old, p);
      }
      if (terminal || before.players[1 - side].actionId !== foe.actionId) released = false;
      if (
        !terminal &&
        events.some(
          (e) => e.side !== side && e.kind === 'spawn' && !e.spawner && e.actionId === foe.actionId,
        )
      )
        released = true;
      let crushed = false,
        directBlock = false;
      const blocked = new Set<SpellCast>();
      for (const e of events) {
        if (e.kind === 'spawn' && e.side === side) {
          const cast = e.spawner
            ? objects.get(e.spawner.handle)
            : [active, previous].find((cast) => cast?.id === e.actionId);
          if (cast) objects.set(e.object.handle, cast);
          continue;
        }
        const owned = e.object?.manager === side ? objects.get(e.object.handle) : undefined;
        const direct = !e.object
          ? [active, previous].find((cast) => cast && e.actionId === cast.id)
          : undefined;
        const cast = owned ?? direct;
        if (e.side === side && e.kind === 'comboHit' && cast) {
          if (e.amount > 0) cast.damageContact = true;
          if (hitstun(foe.actionId)) cast.trueHit = cast.effective = true;
        }
        if (e.side === side && e.kind === 'chip' && cast && e.amount > 0)
          cast.chip = cast.blocked = true;
        if (e.side !== side && (e.kind === 'blockedContact' || e.kind === 'projectileBlocked')) {
          if (cast) blocked.add(cast);
          directBlock ||= e.actionId == null;
        }
        if (e.side !== side && e.kind === 'guardCrush') crushed = true;
      }
      if (directBlock && (active || previous)) blocked.add((active || previous)!);
      for (const cast of blocked) {
        cast.blocked = true;
        cast.guardCrush ||= crushed && (crush(foe.actionId) || foe.actionId == null);
        cast.effective ||= cast.guardCrush;
      }
      events.length = 0;
      // 施法动作结束后，派生物仍可能命中。等最后一个关联对象消失再结算；终止帧强制收尾时标记尚未结束的窗口。
      const live = new Set(),
        handles = new Set();
      if (objects.size)
        for (const object of after.objectManagers?.[side]?.slots ?? []) {
          if (object && objects.has(object.handle)) {
            handles.add(object.handle);
            live.add(objects.get(object.handle));
          }
        }
      for (const handle of objects.keys())
        if (terminal || !handles.has(handle)) objects.delete(handle);
      for (const cast of casts)
        if (terminal || (cast !== active && !live.has(cast))) {
          finish(cast, cast === active || live.has(cast));
        }
      if (terminal) active = undefined;
    },
    /** 结束采样时结清仍未关闭的施法记录。 */
    finish() {
      for (const cast of casts) finish(cast);
      active = undefined;
      objects.clear();
      events.length = 0;
    },
  };
}
/** 为每次独立审计创建普攻、蓄力和符卡等计数表。 */
export const newAudit = () => ({
  normals: { 302: 0, 303: 0, 304: 0, 311: 0, 330: 0 } as Record<number, number>,
  charged: { 302: 0, 304: 0 } as Record<number, number>,
  j6A: 0,
  lowRisingJ6A: 0,
  handCycles: 0,
  spellStarts: {} as Record<number, number>,
});

/** 对比相邻角色状态统计起招和蓄力，识别同招帧数回绕后的再次启动。 */
export function auditStep(
  audit: ReturnType<typeof newAudit>,
  old: PlayerState,
  player: PlayerState,
) {
  const { actionId: id, sequenceId: seq } = player;
  // 同一动作回到序列零且动作帧回绕也算再次启动，持续姿势只计一次。
  if (id !== old.actionId || (player.currentFrame < old.currentFrame && seq === 0)) {
    if (Object.hasOwn(audit.normals, id)) audit.normals[id]++;
    if (id === 307) {
      audit.j6A++;
      if (player.positionY <= 40 && player.speedY > 0) audit.lowRisingJ6A++;
    }
    if (id >= 600 && id < 690) audit.spellStarts[id] = (audit.spellStarts[id] ?? 0) + 1;
  }
  if (
    Object.hasOwn(audit.charged, id) &&
    old.actionId === id &&
    old.sequenceId === 0 &&
    seq === 1
  ) {
    audit.charged[id]++;
  }
  if (didCycleHand(old, player)) audit.handCycles++;
}

/** 按席位统计普攻、蓄力和符卡的发动次数。 */
export class CombatAudit implements BattleObserver<ReturnType<typeof newAudit>> {
  readonly side: Side;
  private audit = newAudit();
  /** 指定要跟踪动作变化的玩家，默认 P1。 */
  constructor(side: Side = 0) {
    this.side = side;
  }
  /** 重新创建各招式的计数表。 */
  reset() {
    this.audit = newAudit();
  }
  /** 深复制嵌套的招式计数，供外部保存和比较。 */
  summary() {
    return structuredClone(this.audit);
  }
  /** 有完整帧时比较动作进度，只有事件时用动作与序列切换还原发动次数。 */
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    if (frame) {
      auditStep(
        this.audit,
        frame.before.state.players[this.side],
        frame.after.state.players[this.side],
      );
      return;
    }
    for (const e of events) {
      if (!('side' in e) || e.side !== this.side) continue;
      if (e.kind === 'action_changed') {
        const id = e.nextActionId;
        if (Object.hasOwn(this.audit.normals, id)) this.audit.normals[id]++;
        if (id === 307) this.audit.j6A++;
        if (spellAction(id)) this.audit.spellStarts[id] = (this.audit.spellStarts[id] ?? 0) + 1;
      }
      if (
        e.kind === 'sequence_changed' &&
        e.prevSequenceId === 0 &&
        e.nextSequenceId === 1 &&
        Object.hasOwn(this.audit.charged, e.actionId)
      )
        this.audit.charged[e.actionId]++;
    }
  }
}
