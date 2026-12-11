// 链路 4 · 妖梦战斗事件归因。cloneWindows 跟踪分身窗口，spellWindows 把直接攻击及派生弹体的命中、防御、削血和破防归回对应施法。
export const guard = (id) => id >= 150 && id <= 166;
export const crush = (id) => id === 143 || id === 145;
export const hitstun = (id) => id >= 50 && id <= 99;
export const spellAction = (id) => id >= 600 && id < 690;
export const cloneDuration = Object.freeze({ 602: 240, 605: 600 });
// The engine's signed short at offset 2262, also read by its Lua runtime.
export const cloneTimer = (p) => (((p.mem?.[2262] ?? 0) | ((p.mem?.[2263] ?? 0) << 8)) << 16) >> 16;
export const cloneSpell = (id, char) => char === 5 && Object.hasOwn(cloneDuration, id);

export function cloneWindows(side, report) {
  let cast;
  return (before, after, roundEnd, crushed) => {
    const p = after.players[side],
      old = before.players[side];
    if (p.characterId !== 5) return;
    const id = p.actionId;
    const timer = cloneTimer(p);
    const entered = id !== old.actionId;
    if (entered && spellAction(id)) {
      cast = cloneSpell(id, p.characterId) ? { id, frames: 0 } : undefined;
      if (cast) report(id, 'Casts', 1);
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
function confirmedAtStart(p, foe, data, released) {
  if (hitstun(foe.actionId) || crush(foe.actionId)) return true;
  if (
    !data?.actionSequences ||
    !(foe.actionId >= 300 && foe.actionId < 690) ||
    Math.abs(p.positionX - foe.positionX) > 350 ||
    Math.abs(p.positionY - foe.positionY) > 160
  )
    return false;
  const poses = data.actionSequences(foe.characterId, foe.actionId).sequences[foe.sequenceId]
    ?.poses;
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

export function spellWindows(side, accepts, onStart, onEnd, data) {
  const casts = new Set(),
    objects = new Map(),
    events = [];
  let active,
    released = false;
  function finish(cast, unresolved = false) {
    casts.delete(cast);
    onEnd(cast, unresolved);
  }
  return {
    event(e) {
      if (
        ['spawn', 'chip', 'comboHit', 'blockedContact', 'projectileBlocked', 'guardCrush'].includes(
          e.kind,
        )
      )
        events.push(e);
    },
    frame(before, after, terminal) {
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
      const blocked = new Set();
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
      if (directBlock && (active || previous)) blocked.add(active || previous);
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
    finish() {
      for (const cast of casts) finish(cast);
      active = undefined;
      objects.clear();
      events.length = 0;
    },
  };
}
