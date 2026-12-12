/**
 * 【ml/train/rewards/ 奖励层】为旧版训练计算压制和防守事件的附加奖励。
 * 工作端逐帧传入事件，模块按配置系数累计并向行为观察器分摊。
 */

import type { BattleState, BattleData, EngineEvent, Side } from '../../../battle/types.ts';
import type { BehaviorObserver } from '../../analyzers/behavior-counters.ts';
// 链路 4 · legacy 压制奖励。workerShaping 按可配置系数把破防、擦弹、逃脱被抓等事件折算为单步增量。
// rival_normal_v3_3 和 clean_v2 走 normal-match.ts 的命名账本。
import { chargeNormal, pressureOutcomes, rewardIndex } from '../../analyzers/index.ts';
import {
  cloneSpell,
  crush,
  guard,
  hitstun,
  spellAction,
  spellWindows,
} from '../../analyzers/combat-audit.ts';
import { hasCoverShot } from '../../../macro/mechanics/myon.ts';

// Engine block costs belong to the victim. Hit and counterHit belong to
// the attacker; hit.actionId is the victim's action before hitstun.
/** 为指定席位跟踪破防、擦弹和抓逃等结果，用 take 取走本次累计增量。 */
export function workerShaping(
  side: Side,
  coefficients: Record<string, number> = {},
  data?: BattleData,
  observer?: BehaviorObserver,
) {
  const limits: Record<string, number> = {
    guardCrush: 3,
    spiritDamage: 1000,
    counterHit: 5,
    escapeCatch: 3,
    graze: 25,
    wastedSpell: 6,
    chargedGuardCrush: Infinity,
    ordinaryGuardCrush: Infinity,
    limit100SpiritWaste: Infinity,
    remiliaReboundPunish: Infinity,
    remiliaReboundMiss: Infinity,
  };
  if (coefficients.block) limits.block = 30;
  if (coefficients.counterTaken) limits.counterTaken = 5;
  for (const key of [
    'uncoveredCharge',
    'gapless236b',
    'gapped236',
    'rawChargeAttempt',
    'rawAttackSpell',
  ])
    if (coefficients[key]) limits[key] = Infinity;
  const totals = Object.fromEntries(Object.keys(limits).map((key) => [key, 0]));
  const splitCrush = coefficients.chargedGuardCrush != null;
  const outcomes = pressureOutcomes(side, (key) => {
    if (key === 'chargedGuardCrush' || key === 'ordinaryGuardCrush') {
      totals[key]++;
      if (splitCrush)
        add(
          'guardCrush',
          1,
          1,
          key,
          key === 'chargedGuardCrush' ? coefficients[key] : coefficients.guardCrush,
        );
    } else {
      add(key, 1, key === 'remiliaReboundPunish' ? 1 : -1);
    }
  });
  const grazed = new Set();
  let reward = 0,
    pendingBlock = false;
  const spells = spellWindows(
    side,
    (id, char) => spellAction(id) && !cloneSpell(id, char),
    (cast, old, p) => {
      const cardId = cast.id - 400;
      const selected = old.hand?.cards[0];
      const cost =
        selected?.id === cardId
          ? selected.cost
          : data?.cardTable?.(p.characterId)?.get(cardId)?.cost;
      cast.costScale = cost != null && cost >= 1 && cost <= 5 ? cost / 5 : 1;
    },
    (cast) => {
      const raw =
        coefficients.rawAttackSpell &&
        cast.characterId === 5 &&
        [603, 604].includes(cast.id) &&
        !cast.confirmed;
      if (raw) add('rawAttackSpell', 1, cast.trueHit ? -0.25 : -1);
      if (!cast.effective)
        add('wastedSpell', 1, -(cast.costScale ?? 1) * (cast.blocked && !raw ? 0.65 : 1));
    },
    data,
  );
  const links =
    coefficients.rawChargeAttempt ||
    coefficients.uncoveredCharge ||
    coefficients.gapless236b ||
    coefficients.gapped236
      ? pressureLinks(side, add, coefficients)
      : null;
  function add(
    key: string,
    amount: number,
    scale = 1,
    share = key,
    coefficient = coefficients[key],
  ) {
    const n = Math.min(Math.max(amount, 0), Math.max(0, limits[key] - totals[key]));
    // Report all observed events, even after their reward budget is exhausted.
    totals[key] += amount;
    const delta = n * (coefficient ?? 0) * scale;
    reward += delta;
    if (observer?.active && delta) observer.reward(rewardIndex[share], delta);
  }
  return {
    totals,
    /** 按事件所属席位记录攻防反馈，供后续分项结算。 */
    event(e: EngineEvent) {
      outcomes.event(e);
      spells.event(e);
      links?.event(e);
      // The engine immediately follows a projectile blockedContact with
      // projectileBlocked. Defer scoring until that pair can be resolved.
      if (pendingBlock && !(e.side === side && e.kind === 'projectileBlocked')) add('block', 1);
      pendingBlock = false;
      if (e.side !== side) {
        if (e.kind === 'guardCrush' && !splitCrush) {
          add('guardCrush', 1);
        }
        if (e.kind === 'spiritBlocked') add('spiritDamage', e.amount);
        if (e.kind === 'counterHit' && limits.counterTaken) add('counterTaken', 1, -1);
      } else if (e.kind === 'blockedContact' && limits.block) {
        pendingBlock = true;
      } else if (e.kind === 'projectileGrazed' && e.object && e.object.manager === 1 - side) {
        // 同一弹体按 handle 只计一次擦弹；take 另将当前步收集到的防御接触合并结算。
        const key = e.object.handle;
        if (!grazed.has(key)) {
          grazed.add(key);
          add('graze', 1);
        }
      } else if (e.kind === 'counterHit') add('counterHit', 1);
      else if (e.kind === 'hit') {
        if (
          e.actionId != null &&
          ((e.actionId >= 208 && e.actionId <= 212) || (e.actionId >= 220 && e.actionId <= 226))
        )
          add('escapeCatch', 1);
      }
    },
    /** 对比相邻状态更新压制和连携结果，结束时收尾。 */
    frame(before: BattleState, after: BattleState, roundEnd: boolean, terminal = roundEnd) {
      outcomes.frame(before, after, terminal);
      spells.frame(before, after, terminal);
      links?.frame(before, after, terminal);
      if (terminal) grazed.clear();
    },
    /** 在采样结束时结清仍在跟踪的符卡窗口。 */
    finishEpisode() {
      if (coefficients.rawAttackSpell) spells.finish();
    },
    /** 结算待处理的防御项并取走本步累计的奖励增量。 */
    take() {
      if (pendingBlock) add('block', 1);
      pendingBlock = false;
      const delta = reward;
      reward = 0;
      return delta;
    },
  };
}

function pressureLinks(
  side: Side,
  add: (key: string, amount: number, scale?: number) => void,
  coefficients: Record<string, number>,
) {
  const events: EngineEvent[] = [];
  let charge:
      | {
          id: number;
          covered: boolean;
          charged: boolean;
          success: boolean;
          blocked?: boolean;
          attemptScored?: boolean;
        }
      | undefined,
    link: { id: number; gap: boolean; frame: number; handles: Set<number> } | undefined,
    priorBlock: { frame: number; gap: boolean } | undefined;
  const special = (id: number) => id === 510 || id === 511;
  return {
    /** 按事件所属席位记录攻防反馈，供后续分项结算。 */
    event(e: EngineEvent) {
      events.push(e);
    },
    /** 对比相邻状态更新压制和连携结果，结束时收尾。 */
    frame(before: BattleState, after: BattleState, terminal: boolean) {
      const p = after.players[side],
        q = after.players[1 - side];
      const old = before.players[side],
        foe = before.players[1 - side];
      const id = p.actionId,
        previous = old.actionId;
      if (p.characterId !== 5) {
        events.length = 0;
        return;
      }
      const covered = () => after.objectManagers?.[side] && hasCoverShot(after, side);
      if (
        (coefficients.rawChargeAttempt || coefficients.uncoveredCharge) &&
        chargeNormal(id) &&
        (id !== previous || !charge)
      ) {
        charge = { id, covered: covered(), charged: false, success: false };
      }
      if (charge) {
        charge.charged ||=
          (id === charge.id && p.sequenceId === 1) ||
          (previous === charge.id && old.sequenceId === 1);
        if (charge.charged && !charge.attemptScored) {
          charge.attemptScored = true;
          if (coefficients.rawChargeAttempt && !charge.covered && !covered())
            add('rawChargeAttempt', 1, -1);
        }
        charge.covered ||= covered();
        charge.success ||= events.some(
          (e) =>
            e.actionId === charge!.id &&
            ((e.kind === 'comboHit' && e.side === side && hitstun(q.actionId)) ||
              (e.kind === 'blockedContact' && e.side !== side && crush(q.actionId))),
        );
        charge.blocked ||= events.some(
          (e) => e.actionId === charge!.id && e.kind === 'blockedContact' && e.side !== side,
        );
        if (id !== charge.id || terminal) {
          if (
            coefficients.uncoveredCharge &&
            charge.charged &&
            !charge.covered &&
            !charge.success &&
            !charge.blocked &&
            id !== charge.id
          ) {
            add('uncoveredCharge', 1, -1);
          }
          charge = undefined;
        }
      }
      if (priorBlock && !guard(foe.actionId)) priorBlock.gap = true;
      if (special(id) && id !== previous) {
        link =
          priorBlock && after.frame - priorBlock.frame <= 45
            ? { id, gap: priorBlock.gap, frame: after.frame, handles: new Set() }
            : undefined;
        priorBlock = undefined;
      }
      for (const e of events) {
        if (
          e.kind === 'blockedContact' &&
          e.side !== side &&
          e.actionId != null &&
          e.actionId >= 300 &&
          e.actionId < 400
        ) {
          priorBlock = { frame: after.frame, gap: false };
        }
        if (!link) continue;
        if (
          e.kind === 'spawn' &&
          e.side === side &&
          (e.spawner ? link.handles.has(e.spawner.handle) : id === link.id)
        ) {
          link.handles.add(e.object.handle);
        }
        const ownContact = e.object
          ? e.object.manager === side && link.handles.has(e.object.handle)
          : e.actionId === link.id;
        const blocked =
          ownContact && e.side !== side && ['blockedContact', 'projectileBlocked'].includes(e.kind);
        const grazed = ownContact && e.side !== side && e.kind === 'projectileGrazed';
        const punished = e.side !== side && e.kind === 'comboHit' && hitstun(p.actionId);
        if (blocked && !link.gap && link.id === 510 && coefficients.gapless236b)
          add('gapless236b', 1);
        if ((grazed || punished) && link.gap && coefficients.gapped236) add('gapped236', 1, -1);
        if (
          blocked ||
          grazed ||
          punished ||
          (ownContact && e.side === side && e.kind === 'comboHit')
        )
          link = undefined;
      }
      if (link && guard(foe.actionId) && !guard(q.actionId)) link.gap = true;
      if (terminal || (link && after.frame - link.frame > 45)) link = undefined;
      if (terminal) priorBlock = undefined;
      events.length = 0;
    },
  };
}
