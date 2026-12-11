// 链路 4 · 连段快照练习。提供受身陪练输入，按帧跟踪命中数、伤害、Limit 100 和掉连，为 worker 返回练习结束标志与奖励增量。
import { rewardIndex } from './behavior-telemetry.mjs';

const inHitstun = (p) => p.actionId >= 50 && p.actionId < 150;
const inCrush = (p) => p.actionId === 143 || p.actionId === 145;

export function alwaysTechWord(state, side) {
  const p = state.players[side],
    q = state.players[1 - side];
  const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX) ? 8 : 4;
  // Back guards the starter. In hitstun (including downed actions 97/98)
  // keep back held and supply a fresh recovery button on each tick.
  return inHitstun(p) && !inCrush(p) ? back | (p.prevWord & 16 ? 32 : 16) : back;
}

export function createComboDrill(
  state,
  side,
  { limit100Bonus = 0, comboDropPenalty = 0 },
  observer,
) {
  if (![limit100Bonus, comboDropPenalty].every((n) => Number.isFinite(n) && n >= 0))
    throw Error('Invalid combo rewards');
  const defender = state.players[1 - side];
  const crushStart = inCrush(defender);
  let previousHp = defender.hp;
  let conversionDamage = 0;
  let started = inHitstun(defender);
  let reachedLimit = !crushStart && defender.realLimit >= 100;
  const stats = {
    comboEpisode: true,
    comboLimit100: false,
    comboDropped: false,
    comboDamage: started && !crushStart ? state.players[side].comboDamage : 0,
    comboMaxHits: started && !crushStart ? state.players[side].comboCount : 0,
  };
  return {
    stats,
    done: false,
    tick(next, roundEnd) {
      const attacker = next.players[side],
        victim = next.players[1 - side];
      const stunned = inHitstun(victim);
      started ||= stunned;
      // 从破防快照起步时，先单独累计破防后的实际掉血，再判断是否形成连段，避免沿用快照中的历史伤害。
      if (crushStart && ((stunned && !inCrush(victim)) || (roundEnd && victim.hp <= 0))) {
        conversionDamage += Math.max(0, previousHp - victim.hp);
      }
      previousHp = victim.hp;
      if (started && (!crushStart || conversionDamage > 0)) {
        stats.comboDamage = Math.max(
          stats.comboDamage,
          crushStart ? conversionDamage : attacker.comboDamage,
        );
        stats.comboMaxHits = Math.max(stats.comboMaxHits, attacker.comboCount);
      }
      reachedLimit ||= (!crushStart || conversionDamage > 0) && victim.realLimit >= 100;
      const credit = reachedLimit && !stats.comboLimit100;
      stats.comboLimit100 = reachedLimit;
      // Air tech, directional ground tech, neutral wakeup and ordinary
      // hitstun recovery all leave the engine's 50..149 damage actions.
      this.done = (started || reachedLimit) && !stunned;
      stats.comboDropped =
        this.done && !reachedLimit && !roundEnd && (!crushStart || stats.comboDamage === 0);
      if (observer?.active) {
        if (credit) observer.reward(rewardIndex.limit100, limit100Bonus);
        if (stats.comboDropped) observer.reward(rewardIndex.comboDrop, -comboDropPenalty);
      }
      return (credit ? limit100Bonus : 0) - (stats.comboDropped ? comboDropPenalty : 0);
    },
  };
}
