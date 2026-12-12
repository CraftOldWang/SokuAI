/**
 * 【macro/ 宏动作层】将通用角色的回放片段还原为宏决策。
 * 读取当前合法掩码，调用共用标注器核对实际出招。
 */

import type { BattleState, BattleData, PlayerState, Side } from '../../battle/types.ts';
import { createGenericMacroExecutor } from '../executor/generic.ts';
import { labelGenericEvent, extractMacroMasks, hasMacroDecision } from '../planner/generic.ts';
import { tapeFor, inverse, type ReplayInputs } from './labeler.ts';

/** 从给定席位和当前帧开始匹配，返回回放位置、宏、延迟和覆盖时长。 */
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
