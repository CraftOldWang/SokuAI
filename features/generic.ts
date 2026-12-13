/**
 * 【features/ 观测编码层】给跨角色宏模型组装额外观测。
 * 通用规划和推理入口用共用特征块编码角色差异及手牌。
 */

import type { BattleState, Side } from '../battle/types.ts';
export * from '../macro/vocabulary.ts';
export {
  genericMoveTable,
  cardEvent,
  isKnownForcedTick,
  createLazyPlanSession,
  plansFor,
  extractMacroMasks,
  resolveGenericTopCard,
  labelGenericEvent,
  hasMacroDecision,
} from '../macro/planner/generic.ts';
export { createGenericMacroExecutor as createMacroExecutor } from '../macro/executor/generic.ts';
export { labelGenericDecision } from '../macro/replay/generic.ts';
import { MACRO_EXTRA_DIM } from '../macro/vocabulary.ts';
import { GENERIC_MACRO_V3_SCHEMA, MACRO_V4_CARD_DIM, writeMacroV4CardFeatures } from './frame.ts';
import { writeMacroContext } from './blocks/macro-context.ts';
import { boundDense } from './blocks/range.ts';
/** 按指定角色写宏上下文，通用第三版追加手牌特征，可传 out 复用空间。 */
export function extractGenericMacroExtraFeatures(
  state: BattleState,
  side: Side,
  {
    data,
    charId,
    macroSchema,
  }: { data: import('../battle/types.ts').BattleData; charId?: number; macroSchema?: string },
  out = new Float32Array(
    MACRO_EXTRA_DIM + (macroSchema === GENERIC_MACRO_V3_SCHEMA ? MACRO_V4_CARD_DIM : 0),
  ),
) {
  writeMacroContext(out, state, side, data, true, true, charId);
  if (macroSchema === GENERIC_MACRO_V3_SCHEMA)
    writeMacroV4CardFeatures(out, MACRO_EXTRA_DIM, state, side);
  return boundDense(out);
}
export { extractGenericMacroExtraFeatures as extractMacroExtraFeatures };
