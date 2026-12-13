/**
 * 【macro/ 宏动作层】给策略和执行器提供两套宏规划入口。
 * 汇集通用和妖梦的合法动作判断，使用各自的角色机制与预测数据。
 */

export {
  createLazyPlanSession,
  plansFor,
  genericMoveTable,
  resolveGenericTopCard,
  extractMacroMasks as extractGenericMacroMasks,
  hasMacroDecision as hasGenericMacroDecision,
  isKnownForcedTick,
  labelGenericEvent,
  cardEvent,
  type GenericOptions,
} from './generic.ts';
export {
  extractMacroMasks as extractYoumuMacroMasks,
  hasMacroDecision as hasYoumuMacroDecision,
  createYoumuDecisionPlans,
  createCancelClock,
  didCycleHand,
  type YoumuOptions,
} from './youmu.ts';
export { planYoumuStatic, planYoumuStaticFromState } from './static/youmu.ts';
export { extractBattleFacts, type PlannerFacts } from './static/facts.ts';
