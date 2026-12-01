export const guard = id => id >= 150 && id <= 166;
export const crush = id => id === 143 || id === 145;
export const hitstun = id => id >= 50 && id <= 99;
export const spellAction = id => id >= 600 && id < 690;
export const cloneDuration = Object.freeze({602:240, 605:600});
// The engine's signed short at offset 2262, also read by its Lua runtime.
export const cloneTimer = p => (((p.mem?.[2262] ?? 0) | (p.mem?.[2263] ?? 0) << 8) << 16) >> 16;
export const cloneSpell = (id, char) => char === 5 && Object.hasOwn(cloneDuration, id);

export function cloneWindows(side, report) {
  let cast;
  return (before, after, roundEnd, crushed) => {
    const p = after.players[side], old = before.players[side];
    if (p.characterId !== 5) return;
    const id = p.actionId;
    const timer = cloneTimer(p);
    const entered = id !== old.actionId;
    if (entered && spellAction(id)) {
      cast = cloneSpell(id, p.characterId) ? {id, frames:0} : undefined;
      if (cast) report(id, 'Casts', 1);
    }
    if (cast && timer > 0 && cast.frames < cloneDuration[cast.id]) {
      cast.frames++;
      report(cast.id, 'ActiveFrames', 1);
      report(cast.id, 'Damage', (before.players[1-side].hp ?? 0) - (after.players[1-side].hp ?? 0));
      if (crushed) report(cast.id, 'GuardCrushes', 1);
    } else if (cast?.frames || !timer && id !== cast?.id) cast = undefined;
    if (roundEnd) cast = undefined;
  };
}

// A spell can finish its animation before its objects finish attacking.
// Keep the cast alive while its own objects or their descendants are live.
export function spellWindows(side, accepts, onStart, onEnd) {
  const casts = new Set(), objects = new Map(), events = [];
  let active;
  function finish(cast) {
    casts.delete(cast);
    onEnd(cast);
  }
  return {
    event(e) {
      if (['spawn','chip','comboHit','blockedContact','projectileBlocked','guardCrush'].includes(e.kind)) events.push(e);
    },
    frame(before, after, terminal) {
      const p = after.players[side], old = before.players[side];
      const foe = after.players[1-side];
      const previous = active;
      if (active?.id !== p.actionId) active = undefined;
      if (p.actionId !== old.actionId && accepts(p.actionId, p.characterId)) {
        active = {id:p.actionId, blocked:false, chip:false, effective:false};
        casts.add(active);
        onStart(active, old, p);
      }
      let crushed = false, directBlock = false;
      const blocked = new Set();
      for (const e of events) {
        if (e.kind === 'spawn' && e.side === side) {
          const cast = e.spawner ? objects.get(e.spawner.handle) : [active,previous].find(cast=>cast?.id === e.actionId);
          if (cast) objects.set(e.object.handle, cast);
          continue;
        }
        const owned = e.object?.manager === side ? objects.get(e.object.handle) : undefined;
        const direct = !e.object ? [active,previous].find(cast=>cast && e.actionId === cast.id) : undefined;
        const cast = owned ?? direct;
        if (e.side === side && e.kind === 'comboHit' && cast && hitstun(foe.actionId)) cast.effective = true;
        if (e.side === side && e.kind === 'chip' && cast && e.amount > 0) cast.chip = cast.blocked = true;
        if (e.side !== side && (e.kind === 'blockedContact' || e.kind === 'projectileBlocked')) {
          if (cast) blocked.add(cast);
          directBlock ||= e.actionId == null;
        }
        if (e.side !== side && e.kind === 'guardCrush') crushed = true;
      }
      if (directBlock && (active || previous)) blocked.add(active || previous);
      for (const cast of blocked) {
        cast.blocked = true;
        cast.effective ||= crushed && (crush(foe.actionId) || foe.actionId == null);
      }
      events.length = 0;
      const live = new Set(), handles = new Set();
      if (objects.size) for (const object of after.objectManagers?.[side]?.slots ?? []) {
        if (object && objects.has(object.handle)) {
          handles.add(object.handle);
          live.add(objects.get(object.handle));
        }
      }
      for (const handle of objects.keys()) if (terminal || !handles.has(handle)) objects.delete(handle);
      for (const cast of casts) if (terminal || cast !== active && !live.has(cast)) finish(cast);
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
