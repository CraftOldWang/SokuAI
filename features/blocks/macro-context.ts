/**
 * 【features/ 观测编码层】编码决定宏动作能否衔接的局面信息。
 * 从技能、空冲和取消窗口提取数值，供通用和妖梦布局复用。
 */

import type {
  BattleState,
  BattleData,
  PlayerState,
  Side,
  ActionSequence,
} from '../../battle/types.ts';
import type { FeatureBlock } from '../types.ts';
import { boundFeature } from './range.ts';
import {
  getSkillLevel,
  getWakeupChoice,
  moveSequences,
  skillSlots,
} from '../../battle/queries/index.ts';
import { charge, character, variant, downed } from '../../macro/mechanics/generic.ts';
import {
  chargeButton,
  meaningfulCharge,
  moveWeather,
  freeze,
} from '../../macro/mechanics/youmu.ts';

// Legacy training used only the specified one-sided limits.
function legacyRange(value: number, min = -Infinity, max = Infinity) {
  return Math.max(min, Math.min(max, value));
}

function flagAge(
  scale: typeof boundFeature,
  ring: ActionSequence[] | undefined,
  p: PlayerState,
  flag: 'cancellable' | 'highJumpCancellable',
) {
  const poses = ring?.[p.sequenceId % ring.length]?.poses;
  if (!poses?.[p.poseId]?.[flag]) return 0;
  let age = p.poseFrame + 1;
  for (let i = p.poseId - 1; i >= 0 && poses[i][flag]; i--) age += poses[i].duration;
  return scale(age / 60, undefined, 1);
}

/** 按角色技能表步长写入变体和等级，并记录空冲余量、蓄力与取消时机。 */
export function writeMacroContext(
  result: Float32Array,
  state: BattleState,
  side: Side,
  data: BattleData | undefined,
  generic: boolean,
  actionable = true,
  charId?: number,
  range: 'recipe' | 'legacy' = 'recipe',
) {
  const p = state.players[side],
    id = character(p, charId);
  const scale = range === 'legacy' ? legacyRange : boundFeature;
  const stride = generic ? skillSlots(id) : 4;
  for (let slot = 0; slot < 4; slot++) {
    const v = variant(p, slot, stride);
    result[slot] = v / 2;
    result[slot + 4] = Math.min(4, getSkillLevel(p, stride * v + slot)) / 4;
  }
  const airLimit = moveWeather(p) === 10 ? 3 : 2;
  result[8] = scale((airLimit - p.airDashCount) / 3, 0);
  result[9] = p.actionId === 214 ? scale((p.sequenceId + 1) / 7, undefined, 1) : 0;
  result[10] = +!!(generic ? charge(p) : actionable ? meaningfulCharge(p) : chargeButton(p));
  const ring =
    p.actionId >= 300 && data ? moveSequences(data, generic ? id : 5, p.actionId) : undefined;
  result[11] = flagAge(scale, ring, p, 'cancellable');
  result[12] = flagAge(scale, ring, p, 'highJumpCancellable');
  result[13] = scale(freeze(p, state.players[1 - side]) / 60, undefined, 1);
  result[14] = scale((p.inputData?.bufferTimer ?? 0) / 10, undefined, 1);
  const choice = downed(p.actionId) ? getWakeupChoice(p) / 2 : 0;
  result[15] = range === 'legacy' ? choice : boundFeature(choice, 0, 1);
}
export const macroContext: FeatureBlock = {
  id: 'macro-context',
  /** 从本方技能和动作阶段填入当前宏所需的附加信息。 */
  write({ state, side, data, macroMode }, { dense }) {
    const generic = macroMode ? macroMode === 'generic' : state.players[side].characterId !== 5;
    writeMacroContext(dense, state, side, data, generic);
  },
};
