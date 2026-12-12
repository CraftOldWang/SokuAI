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
import { labelGenericDecision as label } from '../macro/replay/generic.ts';
import { legacyLabel } from './macro-replay-labeler.mjs';
export function labelGenericDecision(...args) {
  return legacyLabel(label(...args));
}
import { MACRO_EXTRA_DIM } from '../macro/vocabulary.ts';
import {
  GENERIC_MACRO_V3_SCHEMA,
  MACRO_V4_CARD_DIM,
  writeMacroV4CardFeatures,
} from './features.mjs';
import { writeMacroContext } from '../features/blocks/macro-context.ts';
export function extractGenericMacroExtraFeatures(
  state,
  side,
  { data, charId, macroSchema } = {},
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
