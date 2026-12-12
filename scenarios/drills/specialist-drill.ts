/**
 * 【scenarios/ 场景层】判定抓受身、挥空反击和蕾米莉亚反弹后的反击。
 * 工作端输入引擎事件及前后帧，练习器按机会窗口统计结果和奖励。
 */

import type { BattleState, Side } from '../../battle/types.ts';
// 链路 4 · 专项快照练习。提供受身和蕾米莉亚 22B 陪练输入，结合引擎事件与前后帧判定抓受身、挥空反击和反弹后的反击。
import { rewardIndex } from '../../contracts/rewards.ts';

import { remiliaCategories } from './index.ts';
export { remiliaCategories, replaySpecialistProfiles, specialistProfiles } from './index.ts';
import { inAirTech, techCandidate } from '../../battle/queries/tech.ts';
export { inAirTech, techCandidate };

export { remilia22bOpponent, responses, techDefense } from '../../battle/queries/tech.ts';
// One bonus per actual tech, or per original whiff. Trading, blocking or
// leaving the original recovery closes the clean punish opportunity.
/** 按练习类别建立跟踪器，每次实际受身或原始挥空机会最多奖励一次。 */
export function specialistDrill(
  initial: BattleState,
  side: Side,
  category: string,
  { techCatchBonus = 0, punishBonus = 0 },
  observer?: { active: boolean; reward(index: number, value: number): void },
) {
  if (![techCatchBonus, punishBonus].every((n) => Number.isFinite(n) && n >= 0))
    throw Error('Invalid specialist bonus');
  const start = initial.frame,
    original = initial.players[1 - side].actionId;
  const rebound = remiliaCategories.includes(category);
  let tech = -Infinity,
    punishOpen = category === 'whiff_punish' || category === remiliaCategories[1];
  let hit = false,
    taken = false,
    blocked = false,
    blocked22b = false,
    victim: number | undefined;
  const stats = {
    specialistEpisode: true,
    specialistCategory: category,
    techCatches: 0,
    cleanPunishes: 0,
  };
  return {
    stats,
    /** 记录本帧命中、被打和防御情况，供练习结算使用。 */
    event(e: import('../../battle/types.ts').EngineEvent) {
      if (e.kind === 'comboHit' && e.amount > 0) {
        if (e.side === side) hit = true;
        else taken = true;
      }
      if (e.kind === 'hit' && e.side === side) victim = e.actionId;
      if (e.kind === 'spiritBlocked' || e.kind === 'wrongblock') blocked = true;
      if (e.kind === 'blockedContact' && e.side === side && e.actionId === 560) blocked22b = true;
    },
    /** 对比前后状态结算本次机会并返回奖励，随后清空帧内事件。 */
    tick(before: BattleState, after: BattleState) {
      const p = before.players[1 - side],
        q = after.players[1 - side];
      let reward = 0;
      // 空中受身发生后，接下来的 45 帧内首次命中才计抓受身；蕾米莉亚的反弹反击另按动作 564 核对受击目标。
      if (category === 'tech_catch' && techCandidate(p) && inAirTech(q)) tech = after.frame;
      if (hit && after.frame > tech && after.frame - tech <= 45) {
        stats.techCatches++;
        tech = -Infinity;
        reward += techCatchBonus;
        if (observer?.active) observer.reward(rewardIndex.techCatch, techCatchBonus);
      }
      if (
        rebound &&
        category === remiliaCategories[0] &&
        p.actionId === 560 &&
        q.actionId === 564
      ) {
        punishOpen = blocked22b && !taken;
      }
      const target = rebound ? 564 : original;
      if (
        punishOpen &&
        !taken &&
        hit &&
        victim === target &&
        (rebound || (!blocked && after.frame - start <= 35))
      ) {
        stats.cleanPunishes++;
        reward += punishBonus;
        if (observer?.active) observer.reward(rewardIndex.punish, punishBonus);
      }
      if (
        taken ||
        (!rebound && blocked) ||
        hit ||
        q.actionId !== target ||
        (!rebound && p.actionId === target && q.currentFrame < p.currentFrame)
      )
        punishOpen = false;
      if (q.actionId !== 560) blocked22b = false;
      hit = taken = blocked = false;
      victim = undefined;
      return reward;
    },
  };
}
