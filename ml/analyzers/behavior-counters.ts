/**
 * 【ml/analyzers/ 对局分析层】将逐帧行为、宏结果和奖励分项汇总为固定顺序的计数。
 * 采样端写入统计数组，训练报表按契约下标读取各列。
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
import { pressureOutcomes } from './pressure-punish.ts';
import { chargeNormal } from '../../macro/mechanics/youmu.ts';
// 链路 4 · worker 侧行为遥测。BehaviorObserver 将逐帧事件、宏执行结果和分项奖励汇入固定顺序的计数数组，供 Python 按更新汇总。
import { MACRO_OUTCOME } from '../../macro/vocabulary.ts';
import { hasCoverShot, persistentMyon } from '../../macro/mechanics/myon.ts';
import { cloneWindows, spellWindows } from './combat-audit.ts';

import { rewardKeys, rewardIndex } from '../../contracts/rewards.ts';
export { rewardKeys, rewardIndex };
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

/** 用对手池和难度确定分组，每组预留二十个角色编号。 */
export function opponentCode(char: number, pool: string, difficulty = '') {
  const bucket = buckets.indexOf(
    pool === 'lua' && buckets.includes(difficulty) ? difficulty : pool,
  );
  return 20 * Math.max(0, bucket) + char;
}

/** 为行为计数及奖励分项的有符号值和绝对值分配连续数组。 */
export function behaviorTotals() {
  return new Float64Array(counterKeys.length + 2 * rewardKeys.length);
}

const guard = (id: number) => id >= 150 && id <= 166;
const stun = (id: number) => (id >= 50 && id <= 99) || id === 143 || id === 145;
const spell = (id: number) => id === 603 || id === 604;
const special = (id: number) => id === 510 || id === 511;

export { chargeNormal };

/** 在一个宏的执行期间追踪压制、分身和符卡事件，并累计折现奖励。 */
export class BehaviorObserver {
  airContactGap: boolean | null;
  totals: Float64Array;
  side: Side;
  youmu: boolean;
  rewards: Float64Array;
  active: boolean;
  discount: number;
  uncoveredStart: boolean;
  outcomes: ReturnType<typeof pressureOutcomes>;
  cloneFrame: ReturnType<typeof cloneWindows>;
  spells: ReturnType<typeof spellWindows>;
  blockedAction: number;
  link: number;
  linkAge: number;
  gap: boolean;
  contact: boolean;
  executionInterrupted: boolean;
  contactAction: number;
  contactStun: boolean;
  oppCrush: boolean;
  airDelivered: boolean;
  airProjectiles: Float64Array;
  airProjectileCount: number;

  /** 绑定调用方的累计数组和观察席位，按角色启用妖梦专属统计。 */
  constructor(totals: Float64Array, side: Side, youmu: boolean, data?: BattleData) {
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

  /** 开始新宏并清空本步奖励及中断标记，保留整局统计。 */
  begin() {
    this.active = true;
    this.rewards.fill(0);
    this.executionInterrupted = false;
  }

  /** 按当前帧折现系数把增量加到指定奖励列。 */
  reward(index: number, amount: number) {
    this.rewards[index] += this.discount * amount;
  }

  /** 按物件句柄识别本方空中射击，兼顾复用半灵本体的 j.6C。 */
  airProjectile(object: EngineEvent['object'], state?: BattleState) {
    if (object?.manager !== this.side) return false;
    for (let i = 0; i < this.airProjectileCount; i++) {
      if (this.airProjectiles[i] === object.handle) return true;
    }
    // The j.6C command reuses the persistent 899 instead of spawning it.
    const myon = state && persistentMyon(state, this.side);
    return myon?.sequenceId === 3 && myon.handle === object.handle;
  }

  /** 仅在统计开启时处理引擎事件，用可选战局定位物件来源。 */
  event(e: EngineEvent, state?: BattleState) {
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
      this.contactAction = airContact ? 415 : (e.actionId ?? 0);
      if (this.contactAction !== 415 && !special(e.actionId ?? 0))
        this.blockedAction = e.actionId ?? 0;
    } else if (e.side === this.side && e.kind === 'comboHit' && e.amount > 0) {
      this.contact = true;
      this.contactAction = airContact ? 415 : (e.actionId ?? 0);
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

  /** 比较相邻帧并更新连携间隙、蓄力和命中状态，回合结束时清理衔接记录。 */
  frame(
    before: BattleState,
    after: BattleState,
    roundEnd: boolean,
    executor?: { outcomeCode(): number },
  ) {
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
  /** 结算宏结果和分项，传入原始步奖励时要求分项和与其相差不超过 1e-9。 */
  finish(outcome: number, terminal: boolean, rawStepReward?: number) {
    if (terminal) this.spells.finish();
    if (
      rawStepReward !== undefined &&
      !(Math.abs(this.rewards.reduce((sum, amount) => sum + amount, 0) - rawStepReward) <= 1e-9)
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

const counts = () => ({
  hits: 0,
  damage: 0,
  counters: 0,
  blocks: 0,
  wrongBlocks: 0,
  techs: 0,
  actions: 0,
});
/** 仅用标准战斗事件统计一方的命中、防御、受身和动作变化。 */
export class BehaviorCounters implements BattleObserver<ReturnType<typeof counts>> {
  readonly side: Side;
  private totals = counts();
  /** 选择观察席位，默认统计 P1。 */
  constructor(side: Side = 0) {
    this.side = side;
  }
  /** 清空该席位此前累计的各项次数与伤害。 */
  reset() {
    this.totals = counts();
  }
  /** 返回计数副本，后续观察不会改写已取出的结果。 */
  summary() {
    return { ...this.totals };
  }
  /** 按事件中的攻击方、防守方或动作所属方归入本方计数。 */
  observe(events: readonly BattleEvent[]) {
    for (const e of events) {
      if (e.kind === 'hit_landed' && e.attacker === this.side) {
        this.totals.hits++;
        this.totals.damage += e.damage;
        this.totals.counters += Number(e.isCounter);
      }
      if (e.kind === 'guard_occurred' && e.defender === this.side) {
        this.totals.blocks++;
        this.totals.wrongBlocks += Number(e.isWrongBlock);
      }
      if (e.kind === 'tech_started' && e.side === this.side) this.totals.techs++;
      if (e.kind === 'action_changed' && e.side === this.side) this.totals.actions++;
    }
  }
}
