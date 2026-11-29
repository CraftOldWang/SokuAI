import { rewardIndex } from './behavior-telemetry.mjs';

const isSpell = id => id >= 600 && id < 690;

// Engine block costs belong to the victim. Hit and counterHit belong to
// the attacker; hit.actionId is the victim's action before hitstun.
export function pressureReward(side, coefficients = {}, data, observer) {
  const limits = {guardCrush:3, spiritDamage:1000, counterHit:5, escapeCatch:3, graze:25, wastedSpell:6};
  if (coefficients.block) limits.block = 30;
  if (coefficients.counterTaken) limits.counterTaken = 5;
  const totals = Object.fromEntries(Object.keys(limits).map(key => [key,0]));
  const grazed = new Set();
  let reward = 0, pendingBlock = false, spell, opponentBlocked = false, opponentCrushed = false;
  function add(key, amount, scale = 1) {
    const n = Math.min(Math.max(amount,0),Math.max(0,limits[key]-totals[key]));
    // Report all observed events, even after their reward budget is exhausted.
    totals[key] += amount;
    const delta = n * (coefficients[key] ?? 0) * scale;
    reward += delta;
    if (observer?.active && delta) observer.reward(rewardIndex[key], delta);
  }
  function finishSpell() {
    if (spell && !spell.effective) add('wastedSpell',1,-spell.costScale * (spell.blocked ? .65 : 1));
    spell = undefined;
  }
  return {totals, event(e) {
    // The engine immediately follows a projectile blockedContact with
    // projectileBlocked. Defer scoring until that pair can be resolved.
    if (pendingBlock && !(e.side === side && e.kind === 'projectileBlocked')) add('block',1);
    pendingBlock = false;
    if (e.side !== side) {
      if (e.kind === 'blockedContact') opponentBlocked = true;
      if (e.kind === 'guardCrush') {
        opponentCrushed = true;
        add('guardCrush',1);
      }
      if (e.kind === 'spiritBlocked') add('spiritDamage',e.amount);
      if (e.kind === 'counterHit' && limits.counterTaken) add('counterTaken',1,-1);
    } else if (e.kind === 'blockedContact' && limits.block) {
      pendingBlock = true;
    } else if (e.kind === 'projectileGrazed' && e.object && e.object.manager === 1-side) {
      const key = e.object.handle;
      if (!grazed.has(key)) {
        grazed.add(key);
        add('graze',1);
      }
    } else if (e.kind === 'counterHit') add('counterHit',1);
    else if (e.kind === 'hit') {
      if (e.actionId >= 208 && e.actionId <= 212 || e.actionId >= 220 && e.actionId <= 226) add('escapeCatch',1);
    }
  }, frame(before, after, roundEnd) {
    const previous = before.players[side], current = after.players[side];
    const entering = !isSpell(previous.actionId) && isSpell(current.actionId);
    if (entering) {
      const cardId = current.actionId - 400;
      const selected = previous.hand?.cards[0];
      const cost = selected?.id === cardId ? selected.cost : data?.cardTable(current.characterId)?.get(cardId)?.cost;
      spell = {blocked:false, effective:false, costScale:cost >= 1 && cost <= 5 ? cost / 5 : 1};
    }
    if (spell) {
      spell.blocked ||= opponentBlocked;
      spell.effective ||= opponentCrushed || after.players[1-side].hp < before.players[1-side].hp;
      if (roundEnd || !isSpell(current.actionId)) finishSpell();
    }
    opponentCrushed = opponentBlocked = false;
    if (roundEnd) grazed.clear(); // Object handles can restart next round.
  }, take() {
    if (pendingBlock) add('block',1);
    pendingBlock = false;
    const delta = reward;
    reward = 0;
    return delta;
  }};
}
