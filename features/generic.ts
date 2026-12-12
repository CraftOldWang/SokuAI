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
  return out;
}
export { extractGenericMacroExtraFeatures as extractMacroExtraFeatures };
