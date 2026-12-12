/**
 * 【ml/train/rewards/ 奖励层】按常规对局奖励配置逐帧记账。
 * 工作端交入引擎事件与战局，按系数和上限计算增量并保留整局明细。
 */

import type {
  BattleState,
  BattleData,
  PlayerState,
  EngineEvent,
  Side,
} from '../../../battle/types.ts';
import type { BehaviorObserver } from '../../analyzers/behavior-counters.ts';
// 链路 4 · 命名奖励账本。rival_normal_v3_3 和 clean_v2 共用 normal-reward-table.json 的系数与上限；clean_v2 要求学习方为妖梦。
// 每帧从引擎事件和双方状态记账，take 取走本次增量，ledger 保留整局明细。
import { rewardIndex } from '../../analyzers/behavior-counters.ts';
import { recoveryLeft } from '../../../battle/queries/recovery.ts';
import { guard, hitstun, spellWindows } from '../../analyzers/combat-audit.ts';
import spec from '../../normal-reward-table.json' with { type: 'json' };

const ledgerSpec: Record<
  string,
  { coefficient: number; capPerSide: number | null; profile?: string }
> = spec;
export const rewardProfiles = Object.freeze(['legacy', 'rival_normal_v3_3', 'clean_v2']);
// Coefficients are from the point of view of the actor dealing the event.
// HP and match outcomes are naturally limited by the match.
export const normalRewardTable = Object.freeze(
  Object.fromEntries(
    Object.entries(ledgerSpec).map(([key, spec]) => [
      key,
      Object.freeze([spec.coefficient, spec.capPerSide ?? Infinity]),
    ]),
  ),
);

const attacking = (id: number) => id >= 300 && id < 690;
const damageState = (id: number) => id >= 50 && id < 150;
const downed = (id: number) => [88, 89, 96, 97, 98, 197, 198, 199].includes(id);
const signed = (n: number) => (n << 16) >> 16;
const wireName = (term: string, own: boolean) => {
  if (term === 'damage') return own ? 'damageDealt' : 'damageTaken';
  if (term === 'match') return 'winBonus';
  if (term === 'counterHit' && !own) return 'counterTaken';
  if (term === 'guardCrush' && !own) return 'selfGuardCrush';
  if (term === 'rawSpellWhiff') return 'rawAttackSpell';
  return term;
};

/** 为指定席位创建常规奖励账本，clean_v2 要求本方为妖梦，take 只取走待结算增量。 */
export function normalMatchReward(
  profile: string,
  side: Side,
  data: BattleData | undefined,
  initial: BattleState,
  snapshot?: { tag?: string; category?: string } | null,
  observer?: BehaviorObserver,
) {
  if (profile === 'legacy' || !rewardProfiles.includes(profile))
    throw Error('Expected a named normal reward profile');
  if (profile === 'clean_v2' && initial.players[side].characterId !== 5)
    throw Error('clean_v2 requires Youmu as learner');
  const ledger = Object.fromEntries(
    Object.keys(normalRewardTable).map((key) => [
      key,
      [0, 1].map(() => ({ raw: 0, credited: 0, signed: 0 })),
    ]),
  );
  const totals = Object.fromEntries(Object.keys(normalRewardTable).map((k) => [k, 0]));
  let reward = 0,
    matchClosed = false;
  function add(term: string, actor: number, amount = 1) {
    if (ledgerSpec[term].profile && ledgerSpec[term].profile !== profile) return;
    const own = side === actor,
      record = ledger[term][own ? 0 : 1];
    const [coefficient, cap] = normalRewardTable[term];
    // 双方分别消耗各自的额度。raw 记原始量，credited 记限额内的量，signed 记换算到学习方视角的奖励。
    const units = Math.min(amount, cap - record.credited);
    const delta = (own ? 1 : -1) * units * coefficient;
    record.raw += amount;
    record.credited += units;
    record.signed += delta;
    if (own) totals[term] += amount;
    if (!delta) return;
    reward += delta;
    if (observer?.active) observer.reward(rewardIndex[wireName(term, own)], delta);
  }
  const moves: (ReturnType<typeof beginMove> | null)[] = [null, null],
    combos: ({
      limit: boolean;
      attempted: boolean;
      knockedDown: boolean;
      crossed?: boolean;
    } | null)[] = [null, null],
    victimOfHit: (number | null | undefined)[] = [null, null];
  const startedCombo = (i: number) => ({
    limit: signed(initial.players[1 - i].realLimit) >= 100,
    attempted: false,
    knockedDown: false,
  });
  for (const i of [0, 1])
    if (initial.players[i].comboCount > 0 && hitstun(initial.players[1 - i].actionId)) {
      combos[i] = startedCombo(i);
    }
  let spells: ReturnType<typeof spellWindows> | undefined;
  if (profile === 'clean_v2') {
    spells = spellWindows(
      side,
      (id, char) => char === 5 && (id === 603 || id === 604),
      (cast) => {
        cast.confirmed ||= Boolean(moves[1 - side]?.blockedDP);
      },
      (cast, unresolved) => {
        if (
          !unresolved &&
          !cast.confirmed &&
          !cast.damageContact &&
          !cast.blocked &&
          !cast.chip &&
          !cast.guardCrush
        ) {
          add('rawSpellWhiff', side);
        }
      },
      data,
    );
  }
  function beginMove(i: number, p: PlayerState, q: PlayerState, restored = false) {
    const dp = p.characterId === 5 && p.actionId === 521;
    const m = {
      id: p.actionId,
      elapsed: p.currentFrame,
      released: false,
      window: false,
      paid: false,
      comboDP: dp && hitstun(q.actionId),
      blockedDP: dp && restored && snapshot?.tag === 'blocked_623c',
    };
    moves[i] = m;
    return m;
  }
  function witnessTail(i: number, p: PlayerState, q: PlayerState) {
    let m = moves[i];
    if (!attacking(p.actionId)) {
      moves[i] = null;
      return;
    }
    if (!m || m.id !== p.actionId || (p.currentFrame < m.elapsed && p.sequenceId === 0))
      m = beginMove(i, p, q);
    m.elapsed = p.currentFrame;
    if (m.paid) return;
    const group = data?.actionSequences(p.characterId, p.actionId);
    const poses = group && 'sequences' in group ? group.sequences[p.sequenceId]?.poses : undefined;
    const pose = poses?.[p.poseId];
    if (!pose) return;
    m.released ||=
      Boolean(pose.hitBoxes.length) ||
      (p.characterId === 6 && (p.actionId === 564 || (p.actionId === 560 && p.sequenceId === 5)));
    // An observed positive-damage hit is the feasibility witness. Once the
    // opportunity is open, it remains eligible down to the last recovery tick.
    const left = recoveryLeft(poses, p.poseId, p.poseFrame, m.released);
    if (!left) m.window = false;
    else if (
      left >= 15 &&
      !q.hitstop &&
      !damageState(q.actionId) &&
      !guard(q.actionId) &&
      !p.hitstop
    )
      m.window = true;
  }
  if (snapshot)
    for (const i of [0, 1]) {
      const p = initial.players[i],
        q = initial.players[1 - i];
      if (!attacking(p.actionId)) continue;
      const m = beginMove(i, p, q, true);
      const group = data?.actionSequences(p.characterId, p.actionId);
      const poses =
        group && 'sequences' in group ? group.sequences[p.sequenceId]?.poses : undefined;
      m.released =
        Boolean(poses?.slice(0, p.poseId).some((pose) => pose.hitBoxes.length)) ||
        (snapshot.category === 'punish' && i !== side);
    }
  function closeCombo(i: number, victim: PlayerState, censored: boolean) {
    const combo = combos[i];
    if (combo?.attempted && !combo.limit && !combo.knockedDown && !censored && victim.hp > 0)
      add('comboDrop', i);
    combos[i] = null;
  }
  return {
    ledger,
    totals,
    /** 在引擎推进前检查收招窗口，并清空上一帧命中目标。 */
    before(state: BattleState) {
      for (const i of [0, 1]) witnessTail(i, state.players[i], state.players[1 - i]);
      victimOfHit.fill(null);
    },
    /** 将本帧原始战斗事件归入对应角色和奖励分项。 */
    event(e: EngineEvent, state: BattleState) {
      spells?.event(e);
      const i = e.side,
        other = 1 - i;
      const p = state.players[i],
        q = state.players[other];
      switch (e.kind) {
        case 'counterHit':
          add('counterHit', i);
          break;
        case 'guardCrush':
          add('guardCrush', other);
          break;
        case 'spiritBlocked':
          if (e.amount > 0) add('spiritDamage', other, e.amount);
          break;
        case 'spawn':
          if (!e.spawner && moves[i]?.id === e.actionId) moves[i].released = true;
          break;
        case 'blockedContact': {
          const m = moves[other];
          if (
            !e.object &&
            q.characterId === 5 &&
            q.actionId === 521 &&
            e.actionId === 521 &&
            m?.id === 521 &&
            !m.comboDP
          )
            m.blockedDP = true;
          break;
        }
        case 'hit':
          victimOfHit[i] = e.actionId;
          break;
        case 'comboReset':
          closeCombo(i, q, false);
          break;
        case 'comboHit': {
          if (!(e.amount > 0)) break;
          const target = moves[other];
          if (
            target &&
            !target.paid &&
            target.id === victimOfHit[i] &&
            (target.window || target.blockedDP)
          ) {
            add('punish', i);
            target.paid = true;
          }
          victimOfHit[i] = null;
          if (moves[i]?.id === 521 && p.characterId === 5 && !moves[i].blockedDP)
            moves[i].comboDP = true;
          const combo = (combos[i] ??= { limit: false, attempted: false, knockedDown: false });
          combo.attempted = false;
          combo.crossed ||= signed(q.realLimit) >= 100;
          break;
        }
      }
    },
    /** 对比前后状态更新出招与连段记录，在回合边界结算。 */
    frame(before: BattleState, after: BattleState, roundEnd: boolean, terminal = roundEnd) {
      for (const i of [0, 1]) {
        const p = after.players[i],
          old = before.players[i],
          q = after.players[1 - i],
          foe = before.players[1 - i];
        const hpLost = old.hp - p.hp;
        // HP recovery in fighting frames is signed as an inverse damage event.
        if (hpLost) add('damage', 1 - i, hpLost);
        const combo = combos[i];
        if (!combo) continue;
        const entered =
          p.actionId !== old.actionId || (p.currentFrame < old.currentFrame && p.sequenceId === 0);
        if (
          entered &&
          attacking(p.actionId) &&
          hitstun(foe.actionId) &&
          hitstun(q.actionId) &&
          p.currentFrame <= 1 &&
          p.comboCount === old.comboCount
        )
          combo.attempted = true;
        combo.knockedDown ||= downed(q.actionId) || downed(foe.actionId);
        if (
          !combo.limit &&
          (combo.crossed || signed(q.realLimit) >= 100) &&
          damageState(q.actionId)
        ) {
          combo.limit = true;
          add('limit100', i);
        }
        if (terminal || !damageState(q.actionId)) closeCombo(i, q, terminal);
      }
      const own = before.players[side],
        enemy = before.players[1 - side];
      if (
        profile === 'clean_v2' &&
        own.actionId === 214 &&
        signed(own.spirit) <= 200 &&
        !damageState(enemy.actionId)
      ) {
        add('lowSpiritFlight', side);
      }
      spells?.frame(before, after, terminal);
      if (roundEnd) {
        moves.fill(null);
        combos.fill(null);
      }
    },
    // 只有完整对战结束、双方得分不同且从常规开局开始时才计胜负项；快照或截断仍保留逐帧奖励。
    /** 只为从常规开局完成且分出胜负的比赛结算一次胜负项。 */
    finishMatch(complete: boolean, score: readonly number[]) {
      if (!matchClosed && complete && !snapshot && score[0] !== score[1])
        add('match', Number(score[1] > score[0]));
      matchClosed = true;
    },
    /** 返回自上次提取以来的奖励并清零待取值，整局明细继续保留。 */
    take() {
      const amount = reward;
      reward = 0;
      return amount;
    },
  };
}
