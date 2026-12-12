import type { BattleState, Side } from '../battle/types.ts';
export * from '../macro/vocabulary.ts';
export {
  extractMacroMasks,
  hasMacroDecision,
  createCancelClock,
  didCycleHand,
} from '../macro/planner/youmu.ts';
export { createYoumuMacroExecutor as createMacroExecutor } from '../macro/executor/index.ts';
import { defaultData } from '../macro/planner/youmu.ts';
import { MACRO_EXTRA_DIM } from '../macro/vocabulary.ts';
import { writeMacroContext } from './blocks/macro-context.ts';
import { writeCloneFeatures, MYON_FEATURES, writeMyonFeatures } from './blocks/myon.ts';
import { MACRO_V4_CARD_DIM, writeMacroV4CardFeatures } from './blocks/cards.ts';
export function extractMacroExtraFeatures(
  state: BattleState,
  side: Side,
  {
    v5 = false,
    v4 = v5,
    v3 = v4,
    actionable = v3,
    data = defaultData,
    cancelContactAge = 0,
  }: {
    v5?: boolean;
    v4?: boolean;
    v3?: boolean;
    actionable?: boolean;
    data?: import('../battle/types.ts').BattleData;
    cancelContactAge?: number;
  } = {},
  out?: Float32Array,
) {
  const p = state.players[side];
  const legacyDim = MACRO_EXTRA_DIM + (v3 ? MYON_FEATURES : 0);
  const result = out ?? new Float32Array(legacyDim + (v4 ? MACRO_V4_CARD_DIM : 0) + (v5 ? 4 : 0));

  if (out && v3) out.fill(0, MACRO_EXTRA_DIM, legacyDim);
  writeMacroContext(result, state, side, data, false, actionable);
  if (v3) writeMyonFeatures(result, MACRO_EXTRA_DIM, state, side, data, cancelContactAge);
  if (v4) writeMacroV4CardFeatures(result, legacyDim, state, side);
  if (v5) writeCloneFeatures(result, legacyDim + MACRO_V4_CARD_DIM, p);
  return result;
}
