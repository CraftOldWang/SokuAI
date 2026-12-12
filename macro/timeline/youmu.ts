/**
 * 【macro/ 宏动作层】让妖梦规划复用通用指令的预测结果。
 * 对同一帧和席位缓存世界方向按键与实际等待时长，供执行时重放。
 */

import type { BattleState, BattleData, Side } from '../../battle/types.ts';
import { createLazyPlanSession } from '../planner/generic.ts';

// 链路 4 · 妖梦借用通用规划器的入口。按对局状态、帧、数据和阵营复用预测；每个宏缓存完整的等待与输入序列，或缓存无解结果。

// The generic planner runs these shared engine commands against a guard-held
// forecast. Keep its world-space input words and wall-clock waits together.
type Session = ReturnType<typeof createLazyPlanSession>;
type CachedPlan = ReturnType<Session['completeMacro']> | null;
type SideCache = { session: Session; plans: Map<number, CachedPlan> };
const cache = new WeakMap<BattleState, { frame: number; data: BattleData; sides: SideCache[] }>();
/** 按宏编号查本帧共享计划，找不到可行方案时也缓存结果。 */
export function youmuReplayPlan(state: BattleState, side: Side, data: BattleData, macro: number) {
  let entry = cache.get(state);
  if (!entry || entry.frame !== state.frame || entry.data !== data) {
    entry = { frame: state.frame, data, sides: [] };
    cache.set(state, entry);
  }
  const local = (entry.sides[side] ??= {
    session: createLazyPlanSession(state, side, { data, charId: 5 }),
    plans: new Map(),
  });
  if (!local.plans.has(macro)) {
    const { session } = local;
    local.plans.set(macro, session.planSingleMacro(macro) ? session.completeMacro(macro) : null);
  }
  return local.plans.get(macro);
}
