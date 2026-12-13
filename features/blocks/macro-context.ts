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

function flagAge(
  ring: ActionSequence[] | undefined,
  p: PlayerState,
  flag: 'cancellable' | 'highJumpCancellable',
) {
  const poses = ring?.[p.sequenceId % ring.length]?.poses;
  if (!poses?.[p.poseId]?.[flag]) return 0;
  let age = p.poseFrame + 1;
  for (let i = p.poseId - 1; i >= 0 && poses[i][flag]; i--) age += poses[i].duration;
  return boundFeature(age / 60, undefined, 1);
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
) {
  const p = state.players[side],
    id = character(p, charId);
  const stride = generic ? skillSlots(id) : 4;
  for (let slot = 0; slot < 4; slot++) {
    const v = variant(p, slot, stride);
    result[slot] = v / 2;
    result[slot + 4] = Math.min(4, getSkillLevel(p, stride * v + slot)) / 4;
  }
  const airLimit = moveWeather(p) === 10 ? 3 : 2;
  result[8] = boundFeature((airLimit - p.airDashCount) / 3, 0);
  result[9] = p.actionId === 214 ? boundFeature((p.sequenceId + 1) / 7, undefined, 1) : 0;
  result[10] = +!!(generic ? charge(p) : actionable ? meaningfulCharge(p) : chargeButton(p));
  const ring =
    p.actionId >= 300 && data ? moveSequences(data, generic ? id : 5, p.actionId) : undefined;
  result[11] = flagAge(ring, p, 'cancellable');
  result[12] = flagAge(ring, p, 'highJumpCancellable');
  result[13] = boundFeature(freeze(p, state.players[1 - side]) / 60, undefined, 1);
  result[14] = boundFeature((p.inputData?.bufferTimer ?? 0) / 10, undefined, 1);
  result[15] = downed(p.actionId) ? boundFeature(getWakeupChoice(p) / 2, 0, 1) : 0;
}
export const macroContext: FeatureBlock = {
  id: 'macro-context',
  /** 从本方技能和动作阶段填入当前宏所需的附加信息。 */
  write({ state, side, data }, { dense }) {
    writeMacroContext(dense, state, side, data, state.players[side].characterId !== 5);
  },
};
