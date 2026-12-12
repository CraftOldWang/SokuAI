import type { Decision, DecisionEnv, MacroAction, DecisionTransition } from '../macro-env.ts';
export interface RolloutStep {
  decision: Decision;
  action: MacroAction;
  transition: DecisionTransition;
}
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
