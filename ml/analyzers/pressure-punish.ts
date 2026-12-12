/**
 * 【ml/analyzers/ 对局分析层】识别压制中逃脱被抓以及危险招式被反击的机会。
 * 事件观察器结合动作窗口，把结果交给行为计数和战斗奖励。
 */

import type { BattleState, PlayerState, EngineEvent, Side } from '../../battle/types.ts';
import type { BattleObserver, ObserverFrame } from './observer.ts';
import type { BattleEvent } from '../../battle/events.ts';
import { chargeNormal } from '../../macro/mechanics/youmu.ts';
// The crush event names only the victim. The engine emits the causing
// blockedContact immediately after resolving that collision, including its object.
/** 跟踪本方压制，用紧随破防的防御接触记录定位攻击来源并上报结果。 */
export function pressureOutcomes(side: Side, report: (key: string) => void) {
  type Crush = { contact: EngineEvent; spiritDrained: boolean };
  const crushes: Crush[] = [];
  const inRecovery = (p: PlayerState) =>
    p.actionId === 564 || (p.actionId === 560 && p.sequenceId === 5);
  const passive = (id: number) => [0, 1, 2, 3, 5, 201, 203].includes(id);
  const attemptsPunish = (id: number) => id >= 300 || [4, 7, 200, 202, 208].includes(id);
  let pending: Crush | undefined,
    spiritDrained = false,
    spent = false,
    victim: number | undefined,
    damage = false,
    traded = false,
    rebound: { reachable: boolean; attempted: boolean; punished: boolean } | undefined;
  return {
    /** 按到达顺序关联破防标记与造成破防的防御接触。 */
    event(e: EngineEvent) {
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
        e.actionId != null &&
        e.actionId >= 400 &&
        e.actionId < 600
      ) {
        spent = true;
      } else if (e.kind === 'hit') victim = e.actionId;
      else if (e.kind === 'comboHit' && e.amount > 0) damage = true;
    },
    /** 对比双方前后动作，更新压制结果和反击窗口。 */
    frame(before: BattleState, after: BattleState, terminal: boolean) {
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

const pressureStats = () => ({
  blocks: 0,
  escapes: 0,
  escapeCatches: 0,
  unsafe623C: 0,
  punished623C: 0,
});
const escape = (id: number) => (id >= 208 && id <= 212) || (id >= 220 && id <= 226);
/** 跟踪对手防御后的逃脱及妖梦 623C 被防后的反击窗口。 */
export class PressurePunish implements BattleObserver<ReturnType<typeof pressureStats>> {
  readonly side: Side;
  private counts = pressureStats();
  private pressure = 0;
  private escaping = false;
  private unsafe = false;
  private action = -1;
  /** 选择施压方，另一席位作为逃脱或被反击的一方。 */
  constructor(side: Side = 0) {
    this.side = side;
  }
  /** 清空计数和跨帧保留的压制、逃脱及收招状态。 */
  reset() {
    this.counts = pressureStats();
    this.clear();
  }
  private clear() {
    this.pressure = 0;
    this.escaping = this.unsafe = false;
    this.action = -1;
  }
  /** 返回压制机会和实际抓逃、反击次数的副本。 */
  summary() {
    return { ...this.counts };
  }
  /** 对手防御后开启 45 帧窗口，处理完接触再关闭失效的反击机会。 */
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    const foe = 1 - this.side;
    if (frame) this.action = frame.before.state.players[foe].actionId;
    // Action changes precede the hit receipt, so expire recovery only after processing contacts.
    for (const e of events) {
      if (e.kind === 'action_changed' && e.side === foe) {
        this.action = e.nextActionId;
        if (this.pressure && escape(this.action) && !this.escaping) {
          this.escaping = true;
          this.counts.escapes++;
        }
      } else if (e.kind === 'guard_occurred') {
        if (e.defender === foe) {
          this.counts.blocks++;
          this.pressure = 45;
          this.escaping = false;
        } else if (
          this.action === 521 &&
          !this.unsafe &&
          (!frame || frame.after.state.players[foe].characterId === 5)
        ) {
          this.unsafe = true;
          this.counts.unsafe623C++;
        }
      } else if (e.kind === 'hit_landed' && e.damage > 0) {
        if (e.attacker === this.side) {
          this.counts.escapeCatches += Number(this.escaping);
          this.counts.punished623C += Number(this.unsafe);
        }
        this.escaping = this.unsafe = false;
        this.pressure = 0;
      } else if (e.kind === 'round_ended') this.clear();
    }
    if (this.action !== 521) this.unsafe = false;
    if (this.pressure > 0) this.pressure--;
    if (this.pressure === 0) this.escaping = false;
  }
}
