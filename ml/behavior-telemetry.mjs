import { MACRO_OUTCOME } from './macro-vocabulary.mjs';
import { hasCoverShot, persistentMyon } from './myon.mjs';

// Keep the wire field order in sync with behavior_telemetry.py.
export const rewardKeys = [
  'damageDealt', 'damageTaken', 'winBonus', 'selfGuardCrush', 'lowSpiritFlight',
  'limit100', 'comboDrop', 'techCatch', 'punish', 'guardCrush', 'spiritDamage',
  'counterHit', 'escapeCatch', 'graze', 'wastedSpell', 'block', 'counterTaken',
];
export const rewardIndex = Object.fromEntries(rewardKeys.map((key, i) => [key, i]));
export const counterKeys = [
  'totalMacros', 'completed', 'interrupted', 'invalidCancel', 'charged3ATotal',
  'uncoveredCharged3A', 'spell603_604Total', 'spell603_604ChipOnly', 'b236Count',
  'c236Count', 'b236GapCount', 'c236GapCount', 'airJ6cGapCount', 'selfGuardCrushCount',
  'fightingFrames', 'lowSpiritFlightFrames',
];
const C = Object.fromEntries(counterKeys.map((key, i) => [key, i]));
const buckets = ['other', 'lua', 'anchor', 'selfplay', 'human-bc', 'defense-sparring',
  'always-tech', 'tech_reactive', 'iron_turtle', 'remilia_22b', 'easy', 'normal', 'hard', 'super', 'human'];

export function opponentCode(char, pool, difficulty) {
  const bucket = buckets.indexOf(pool === 'lua' && buckets.includes(difficulty) ? difficulty : pool);
  return 20 * Math.max(0, bucket) + char;
}

export function behaviorTotals() {
  return new Float64Array(counterKeys.length + 2 * rewardKeys.length);
}

const guard = id => id >= 150 && id <= 166;
const stun = id => id >= 50 && id <= 99 || id === 143 || id === 145;
const spell = id => id === 603 || id === 604;
const special = id => id === 510 || id === 511;

export class BehaviorObserver {
  constructor(totals, side, youmu) {
    this.totals = totals;
    this.side = side;
    this.youmu = youmu;
    this.rewards = new Float64Array(rewardKeys.length);
    this.active = false;
    this.discount = 0;
    this.spellId = 0;
    this.spellChip = this.spellHit = this.uncoveredStart = false;
    this.blockedAction = this.link = this.linkAge = 0;
    this.gap = this.contact = this.executionInterrupted = false;
    this.contactAction = 0;
    this.contactStun = this.oppCrush = this.spellImpact = false;
    this.airDelivered = false;
    this.airProjectiles = new Float64Array(32);
    this.airProjectileCount = 0;
  }

  begin() {
    this.active = true;
    this.rewards.fill(0);
    this.executionInterrupted = false;
  }

  reward(index, amount) {
    this.rewards[index] += this.discount * amount;
  }

  airProjectile(object) {
    if (object?.manager !== this.side) return false;
    for (let i = 0; i < this.airProjectileCount; i++) {
      if (this.airProjectiles[i] === object.handle) return true;
    }
    return false;
  }

  event(e, state) {
    if (!this.active) return;
    if (e.kind === 'guardCrush') {
      if (e.side === this.side) this.totals[C.selfGuardCrushCount]++;
      else this.oppCrush = true;
    }
    if (!this.youmu) return;
    if (e.side !== this.side && e.kind === 'blockedContact') {
      this.contact = true;
      this.contactAction = e.actionId;
      if (e.actionId !== 415 && !special(e.actionId)) this.blockedAction = e.actionId;
    } else if (e.side === this.side && e.kind === 'comboHit' && e.amount > 0) {
      this.contact = true;
      this.contactAction = this.link === 415 && this.airProjectile(e.object) ? 415 : e.actionId;
      this.contactStun = true;
      this.spellImpact ||= e.actionId === this.spellId;
    } else if (e.side === this.side && e.kind === 'chip' && e.amount > 0 && spell(e.actionId)) {
      if (this.spellId !== e.actionId) this.startSpell(e.actionId);
      this.spellChip = true;
      this.spellHit ||= stun(e.victimActionId);
    } else if (this.link === 307 || this.link === 415) {
      if (e.side === this.side && e.kind === 'spiritSpent' && e.actionId === 415) {
        this.airDelivered = true;
      } else if (this.link === 415 && this.airDelivered) {
        if (e.side !== this.side && e.kind === 'projectileBlocked' && this.airProjectile(e.object)) {
          this.contact = true;
          this.contactAction = 415;
        } else if (e.side === this.side && e.kind === 'spawn' && e.spawner &&
            this.airProjectileCount < this.airProjectiles.length) {
          const myon = persistentMyon(state, this.side);
          if (myon?.sequenceId === 3 && myon.handle === e.spawner.handle || this.airProjectile(e.spawner)) {
            this.airProjectiles[this.airProjectileCount++] = e.object.handle;
          }
        }
      }
    }
  }

  startSpell(id) {
    this.endSpell();
    this.spellId = id;
    this.totals[C.spell603_604Total]++;
  }

  endSpell() {
    if (this.spellChip && !this.spellHit) this.totals[C.spell603_604ChipOnly]++;
    this.spellId = 0;
    this.spellChip = this.spellHit = false;
  }

  frame(before, after, roundEnd, executor) {
    const p = after.players[this.side], q = after.players[1 - this.side];
    const old = before.players[this.side], foe = before.players[1 - this.side];
    const id = p.actionId, previous = old.actionId;
    this.totals[C.fightingFrames]++;
    if (previous === 214 && old.spirit < 200) this.totals[C.lowSpiritFlightFrames]++;
    if (!this.executionInterrupted && (roundEnd || id >= 50 && id <= 166 &&
        (id !== previous || guard(id) && p.hitstop > old.hitstop))) {
      this.executionInterrupted = executor?.outcomeCode() === MACRO_OUTCOME.pending;
    }
    if (!this.youmu) return;

    const entering = id !== previous || p.currentFrame < old.currentFrame && p.sequenceId === 0;
    if (id === 304) {
      if (entering) {
        const close = Math.abs(p.positionX - q.positionX) <= 180;
        this.uncoveredStart = (close || guard(foe.actionId) || stun(foe.actionId)) &&
          !hasCoverShot(after, this.side);
      } else if (old.sequenceId === 0 && p.sequenceId === 1) {
        this.totals[C.charged3ATotal]++;
        if (this.uncoveredStart) this.totals[C.uncoveredCharged3A]++;
      }
    }
    if (spell(id) && this.spellId !== id) this.startSpell(id);
    if (this.spellId) {
      this.spellHit ||= (this.spellImpact || this.oppCrush && this.contactAction === this.spellId) && stun(q.actionId);
      if (roundEnd || !spell(id)) this.endSpell();
    }

    if (this.link && ++this.linkAge > 45) this.link = 0;
    if (entering) {
      if (special(id)) {
        this.totals[id === 510 ? C.b236Count : C.c236Count]++;
        this.link = this.blockedAction === previous ? id : 0;
        this.linkAge = 0;
        this.gap = this.link !== 0 && !guard(foe.actionId);
      } else if (id === 415 && this.link === 307) {
        this.link = 415;
      } else if (id >= 300 && this.link === 307 && id !== 307) this.link = 0;
      if (id !== this.blockedAction) this.blockedAction = 0;
    }
    if (this.link && this.link !== 307 && this.contact && this.contactAction === this.link) {
      if (this.gap) this.totals[this.link === 510 ? C.b236GapCount :
        this.link === 511 ? C.c236GapCount : C.airJ6cGapCount]++;
      this.link = 0;
    } else if (this.link && guard(foe.actionId) && !guard(q.actionId) && !this.contact) {
      this.gap = true;
    }
    if (this.contact && this.contactAction === 307 && !this.contactStun) {
      this.link = 307;
      this.linkAge = 0;
      this.gap = false;
      this.airDelivered = false;
      this.airProjectileCount = 0;
    }
    this.contact = this.contactStun = this.oppCrush = this.spellImpact = false;
    if (roundEnd) this.link = this.blockedAction = 0;
  }

  finish(outcome, terminal) {
    if (terminal) this.endSpell();
    this.active = false;
    if (outcome !== MACRO_OUTCOME.forced) {
      this.totals[C.totalMacros]++;
      this.totals[outcome === MACRO_OUTCOME.interrupted || this.executionInterrupted ? C.interrupted :
        outcome === MACRO_OUTCOME.completed ? C.completed : C.invalidCancel]++;
    }
    for (let i = 0; i < this.rewards.length; i++) {
      const amount = this.rewards[i];
      this.totals[counterKeys.length + i] += amount;
      this.totals[counterKeys.length + this.rewards.length + i] += Math.abs(amount);
    }
  }
}
