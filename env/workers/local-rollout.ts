/**
 * 【env/ 对局编排层】在本地连续采集指定次数的宏决策。
 * 策略读取当前决策，环境执行后把结果接到下一次选择。
 */

import type { Decision, DecisionEnv, MacroAction, DecisionTransition } from '../macro-env.ts';
/** 将决策前观测、实际选择和动作后的转移绑定成一个样本。 */
export interface RolloutStep {
  decision: Decision;
  action: MacroAction;
  transition: DecisionTransition;
}
/** count 按决策次数计，返回样本和可供续采的下一决策。 */
export function collectLocalRollout(
  env: DecisionEnv,
  initial: Decision,
  policy: (d: Decision) => MacroAction,
  count: number,
) {
  if (!Number.isSafeInteger(count) || count < 0) throw RangeError('Invalid rollout length');
  const steps: RolloutStep[] = [];
  let decision = initial;
  for (let i = 0; i < count; i++) {
    const action = policy(decision);
    const transition = env.step(action);
    steps.push({ decision, action, transition });
    decision = transition.next;
  }
  return { steps, next: decision };
}
