import { chargeNormal } from '../macro/mechanics/youmu.ts';
// 链路 4 · worker 侧行为遥测。BehaviorObserver 将逐帧事件、宏执行结果和分项奖励汇入固定顺序的计数数组，供 Python 按更新汇总。
import { MACRO_OUTCOME } from './macro-vocabulary.mjs';
import { hasCoverShot, persistentMyon } from './myon.mjs';
import { cloneWindows, spellWindows } from './youmu-combat-audit.mjs';

// Keep the wire field order in sync with behavior_telemetry.py.
export const rewardKeys = [
  'damageDealt',
  'damageTaken',
  'winBonus',
  'selfGuardCrush',
  'lowSpiritFlight',
  'limit100',
  'comboDrop',
  'techCatch',
  'punish',
  'guardCrush',
  'spiritDamage',
  'counterHit',
  'escapeCatch',
  'graze',
  'wastedSpell',
  'block',
  'counterTaken',
  'uncoveredCharge',
  'gapless236b',
  'gapped236',
  'chargedGuardCrush',
  'ordinaryGuardCrush',
  'limit100SpiritWaste',
  'remiliaReboundPunish',
  'remiliaReboundMiss',
  'rawAttackSpell',
  'rawChargeAttempt',
];
export const rewardIndex = Object.fromEntries(rewardKeys.map((key, i) => [key, i]));
export const counterKeys = [
  'totalMacros',
  'completed',
  'interrupted',
  'invalidCancel',
  'charged3ATotal',
  'uncoveredCharged3A',
  'spell603_604Total',
  'spell603_604ChipOnly',
  'b236Count',
  'c236Count',
  'b236GapCount',
  'c236GapCount',
  'airJ6cGapCount',
  'selfGuardCrushCount',
  'fightingFrames',
  'lowSpiritFlightFrames',
  'clone602Casts',
  'clone602ActiveFrames',
  'clone602Damage',
  'clone602GuardCrushes',
  'clone605Casts',
  'clone605ActiveFrames',
  'clone605Damage',
  'clone605GuardCrushes',
  'airJ6cContacts',
  'charged6ATotal',
  'uncoveredCharged6A',
  'chargedGuardCrush',
  'ordinaryGuardCrush',
  'limit100SpiritWaste',
  'remiliaReboundPunish',
  'remiliaReboundMiss',
  'spell603_604Whiffs',
  'spell603_604Confirmed',
  'spell603_604TrueHit',
  'spell603_604GuardCrush',
];
const C = Object.fromEntries(counterKeys.map((key, i) => [key, i]));
const buckets = [
  'other',
  'lua',
  'anchor',
  'selfplay',
  'human-bc',
  'defense-sparring',
  'always-tech',
  'tech_reactive',
  'iron_turtle',
  'remilia_22b',
  'easy',
  'normal',
  'hard',
  'super',
  'human',
];

export function opponentCode(char, pool, difficulty) {
  const bucket = buckets.indexOf(
    pool === 'lua' && buckets.includes(difficulty) ? difficulty : pool,
  );
  return 20 * Math.max(0, bucket) + char;
}

export function behaviorTotals() {
  return new Float64Array(counterKeys.length + 2 * rewardKeys.length);
}

const guard = (id) => id >= 150 && id <= 166;
const stun = (id) => (id >= 50 && id <= 99) || id === 143 || id === 145;
const spell = (id) => id === 603 || id === 604;
const special = (id) => id === 510 || id === 511;

export { chargeNormal };

// The crush event names only the victim. The engine emits the causing
// blockedContact immediately after resolving that collision, including its object.
export function pressureOutcomes(side, report) {
  const crushes = [];
  const inRecovery = (p) => p.actionId === 564 || (p.actionId === 560 && p.sequenceId === 5);
  const passive = (id) => [0, 1, 2, 3, 5, 201, 203].includes(id);
  const attemptsPunish = (id) => id >= 300 || [4, 7, 200, 202, 208].includes(id);
  let pending,
    spiritDrained = false,
    spent = false,
    victim,
    damage = false,
    traded = false,
    rebound;
  return {
    event(e) {
      if (e.side !== side) {
        if (e.kind === 'spiritBlocked') spiritDrained = e.amount > 0;
        else if (e.kind === 'comboHit' && e.amount > 0) traded = true;
        else if (e.kind === 'guardCrush') {
          pending = { contact: e, spiritDrained };
          crushes.push(pending);
        } else if (e.kind === 'blockedContact') {
          spiritDrained = false;
          if (pending) pending.contact = e;
          pending = undefined;
        }
      } else if (
        e.kind === 'spiritSpent' &&
        e.amount > 0 &&
        e.actionId >= 400 &&
        e.actionId < 600
      ) {
        spent = true;
      } else if (e.kind === 'hit') victim = e.actionId;
      else if (e.kind === 'comboHit' && e.amount > 0) damage = true;
    },
    frame(before, after, terminal) {
      const old = before.players[side],
        p = after.players[side];
      const foe = before.players[1 - side],
        q = after.players[1 - side];
      for (const { contact, spiritDrained } of crushes) {
        const charged =
          p.characterId === 5 &&
          !spiritDrained &&
          !contact.object &&
          [old, p].some(
            (player) =>
              chargeNormal(player.actionId) &&
              player.sequenceId === 1 &&
              (contact.actionId == null || contact.actionId === player.actionId),
          );
        report(charged ? 'chargedGuardCrush' : 'ordinaryGuardCrush');
      }
      if (
        p.characterId === 5 &&
        spent &&
        foe.realLimit >= 100 &&
        foe.actionId >= 50 &&
        foe.actionId <= 99
      ) {
        report('limit100SpiritWaste');
      }
      // 560 sequence 5 is landing recovery. A wall, block or timeout leads to 564.
      if (p.characterId === 5 && q.characterId === 6 && (inRecovery(foe) || inRecovery(q))) {
        rebound ??= { reachable: false, attempted: false, punished: false };
        const near =
          Math.abs(old.positionX - foe.positionX) <= 350 &&
          Math.abs(old.positionY - foe.positionY) <= 150;
        if (inRecovery(foe)) {
          rebound.reachable ||= near && !old.hitstop && passive(old.actionId);
          if (near && !rebound.punished && damage && !traded && victim === foe.actionId) {
            report('remiliaReboundPunish');
            rebound.punished = true;
          }
          // Forced falling and landing after air guard still leave a later grounded opening.
          rebound.attempted ||=
            traded || attemptsPunish(old.actionId) || attemptsPunish(p.actionId);
          if (
            !inRecovery(q) &&
            rebound.reachable &&
            !rebound.attempted &&
            !rebound.punished &&
            passive(p.actionId)
          ) {
            report('remiliaReboundMiss');
          }
        }
      }
      if (terminal || !inRecovery(q)) rebound = undefined;
      crushes.length = 0;
      pending = victim = undefined;
      spiritDrained = spent = damage = traded = false;
    },
  };
}

export class BehaviorObserver {
  constructor(totals, side, youmu, data) {
    this.totals = totals;
    this.side = side;
    this.youmu = youmu;
    this.rewards = new Float64Array(rewardKeys.length);
    this.active = false;
    this.discount = 0;
    this.uncoveredStart = false;
    this.outcomes = pressureOutcomes(side, (key) => this.totals[C[key]]++);
    this.cloneFrame = cloneWindows(
      side,
      (id, field, amount) => (this.totals[C[`clone${id}${field}`]] += amount),
    );
    this.spells = spellWindows(
      side,
      spell,
      (cast) => {
        this.totals[C.spell603_604Total]++;
        this.totals[C.spell603_604Confirmed] += Number(cast.confirmed);
      },
      (cast) => {
        this.totals[C.spell603_604TrueHit] += Number(cast.trueHit);
        this.totals[C.spell603_604GuardCrush] += Number(cast.guardCrush);
        if (!cast.blocked && !cast.effective) this.totals[C.spell603_604Whiffs]++;
        if (cast.chip && !cast.effective) this.totals[C.spell603_604ChipOnly]++;
      },
      data,
    );
    this.blockedAction = this.link = this.linkAge = 0;
    this.gap = this.contact = this.executionInterrupted = false;
    this.contactAction = 0;
    this.contactStun = this.oppCrush = false;
    this.airDelivered = false;
    this.airContactGap = null;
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

  airProjectile(object, state) {
    if (object?.manager !== this.side) return false;
    for (let i = 0; i < this.airProjectileCount; i++) {
      if (this.airProjectiles[i] === object.handle) return true;
    }
    // The j.6C command reuses the persistent 899 instead of spawning it.
    const myon = state && persistentMyon(state, this.side);
    return myon?.sequenceId === 3 && myon.handle === object.handle;
  }

  event(e, state) {
    if (!this.active) return;
    if (e.kind === 'guardCrush') {
      if (e.side === this.side) this.totals[C.selfGuardCrushCount]++;
      else this.oppCrush = true;
    }
    if (!this.youmu) return;
    this.outcomes.event(e);
    this.spells.event(e);
    // A defender can exit guard and block again within the same frame.
    if (
      e.side !== this.side &&
      e.kind === 'guardExited' &&
      (this.link === 307 || this.link === 415)
    ) {
      this.gap = true;
    }
    const airContact =
      this.link === 415 &&
      this.airDelivered &&
      (e.kind === 'blockedContact' || e.kind === 'projectileBlocked' || e.kind === 'comboHit') &&
      this.airProjectile(e.object, state);
    if (e.side !== this.side && e.kind === 'blockedContact') {
      this.contact = true;
      this.contactAction = airContact ? 415 : e.actionId;
      if (this.contactAction !== 415 && !special(e.actionId)) this.blockedAction = e.actionId;
    } else if (e.side === this.side && e.kind === 'comboHit' && e.amount > 0) {
      this.contact = true;
      this.contactAction = airContact ? 415 : e.actionId;
      this.contactStun = true;
    } else if (this.link === 307 || this.link === 415) {
      if (e.side === this.side && e.kind === 'spiritSpent' && e.actionId === 415) {
        this.airDelivered = true;
      } else if (this.link === 415 && this.airDelivered) {
        if (e.side !== this.side && e.kind === 'projectileBlocked' && airContact) {
          this.contact = true;
          this.contactAction = 415;
        } else if (
          e.side === this.side &&
          e.kind === 'spawn' &&
          e.spawner &&
          this.airProjectileCount < this.airProjectiles.length
        ) {
          if (this.airProjectile(e.spawner, state)) {
            this.airProjectiles[this.airProjectileCount++] = e.object.handle;
          }
        }
      }
    }
    if (this.contact && this.contactAction === 415 && this.link === 415)
      this.airContactGap ??= this.gap;
  }

  frame(before, after, roundEnd, executor) {
    const p = after.players[this.side],
      q = after.players[1 - this.side];
    const old = before.players[this.side],
      foe = before.players[1 - this.side];
    const id = p.actionId,
      previous = old.actionId;
    this.totals[C.fightingFrames]++;
    if (previous === 214 && old.spirit < 200) this.totals[C.lowSpiritFlightFrames]++;
    if (
      !this.executionInterrupted &&
      (roundEnd ||
        (id >= 50 && id <= 166 && (id !== previous || (guard(id) && p.hitstop > old.hitstop))))
    ) {
      this.executionInterrupted = executor?.outcomeCode() === MACRO_OUTCOME.pending;
    }
    if (!this.youmu) return;

    const entering = id !== previous || (p.currentFrame < old.currentFrame && p.sequenceId === 0);
    this.outcomes.frame(before, after, roundEnd);
    if (chargeNormal(id)) {
      if (entering) {
        const close = Math.abs(p.positionX - q.positionX) <= 180;
        this.uncoveredStart =
          (close || guard(foe.actionId) || stun(foe.actionId)) && !hasCoverShot(after, this.side);
      }
      if ((entering || old.sequenceId === 0) && p.sequenceId === 1) {
        this.totals[id === 304 ? C.charged3ATotal : C.charged6ATotal]++;
        if (this.uncoveredStart)
          this.totals[id === 304 ? C.uncoveredCharged3A : C.uncoveredCharged6A]++;
      }
    }
    this.cloneFrame(before, after, roundEnd, this.oppCrush);
    this.spells.frame(before, after, roundEnd);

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
    if (this.link === 415 && this.airContactGap !== null) {
      this.totals[C.airJ6cContacts]++;
      if (this.airContactGap) this.totals[C.airJ6cGapCount]++;
      this.link = 0;
    } else if (special(this.link) && this.contact && this.contactAction === this.link) {
      if (this.gap) this.totals[this.link === 510 ? C.b236GapCount : C.c236GapCount]++;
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
    this.contact = this.contactStun = this.oppCrush = false;
    this.airContactGap = null;
    if (roundEnd) this.link = this.blockedAction = 0;
  }

  // 各奖励通道先按宏内折扣累加，再与整步奖励对账；输出同时保留有符号增量和每步分项的绝对值。
  finish(outcome, terminal, rawStepReward) {
    if (terminal) this.spells.finish();
    if (
      rawStepReward !== undefined &&
      !(Math.abs(this.rewards.reduce((sum, amount) => sum + amount, 0) - rawStepReward) < 1e-9)
    ) {
      throw Error(
        `Behavior reward shares differ from raw step reward ${rawStepReward}: ${this.rewards}`,
      );
    }
    this.active = false;
    if (outcome !== MACRO_OUTCOME.forced) {
      this.totals[C.totalMacros]++;
      this.totals[
        outcome === MACRO_OUTCOME.interrupted || this.executionInterrupted
          ? C.interrupted
          : outcome === MACRO_OUTCOME.completed
            ? C.completed
            : C.invalidCancel
      ]++;
    }
    for (let i = 0; i < this.rewards.length; i++) {
      const amount = this.rewards[i];
      this.totals[counterKeys.length + i] += amount;
      this.totals[counterKeys.length + this.rewards.length + i] += Math.abs(amount);
    }
  }
}
