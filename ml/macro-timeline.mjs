// 链路 4 · 妖梦借用通用规划器的入口。按对局状态、帧、数据和阵营复用预测；每个宏缓存完整的等待与输入序列，或缓存无解结果。
import { createLazyPlanSession } from './generic-macros.mjs';

// The generic planner runs these shared engine commands against a guard-held
// forecast. Keep its world-space input words and wall-clock waits together.
const cache = new WeakMap();
export function youmuReplayPlan(state, side, data, macro) {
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
