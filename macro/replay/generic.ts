import type { BattleState, BattleData, PlayerState, Side } from '../../battle/types.ts';
import { createGenericMacroExecutor } from '../executor/generic.ts';
import { labelGenericEvent, extractMacroMasks, hasMacroDecision } from '../planner/generic.ts';
import { tapeFor, inverse, type ReplayInputs } from './labeler.ts';

export function labelGenericDecision(
  state: BattleState,
  replay: ReplayInputs,
  side: Side,
  data: BattleData,
) {
  const options = {
    data,
    charId: state.players[side].characterId,
    executor: createGenericMacroExecutor,
    labelEvent: (old: PlayerState, p: PlayerState) =>
      labelGenericEvent(old, p, { data, charId: state.players[side].characterId }),
  };
  const masks = extractMacroMasks(state, side, options);
  const tape = tapeFor(state, replay, data, side, true, options);
  if (
    !hasMacroDecision(state, side, masks) &&
    !(masks.macroMask[52] && tape.get(1)?.event?.macro === 52)
  )
    return null;
  return inverse(tape, side, data, masks, true);
}
