/**
 * 【macro/ 宏动作层】解释跨角色共用的技能变体、蓄力和动作区间。
 * 通用规划器和特征块按角色槽数读取玩家状态。
 */

import { getTimeStopFrames } from '../../battle/queries/index.ts';
import type { BattleState, PlayerState, Side } from '../../battle/types.ts';
import { CARD_ONLY_CADENCE } from '../vocabulary.ts';

/** 识别可进入地面恢复选择的两个倒地动作。 */
export const downed = (id: number) => id === 97 || id === 98;
/** 检查动作编号是否落在包含两个端点的区间内。 */
export const inRange = (x: number, low: number, high: number) => x >= low && x <= high;
/** 返回战局中的角色号，若指定预期角色则同时检查是否一致。 */
export function character(p: PlayerState, charId?: number) {
  if (charId !== undefined && p.characterId !== charId)
    throw Error('Generic macro character mismatch');
  return p.characterId;
}
/** 只在蓄力标志与上帧唯一对应的按键吻合时返回该按键位。 */
export function charge(p: PlayerState) {
  if (!p.mem[2036] || !inRange(p.actionId, 300, 599)) return 0;
  const held =
    p.prevWord & (p.actionId < 400 ? 16 : p.actionId < 410 ? 32 : p.actionId < 500 ? 64 : 96);
  return held && !(held & (held - 1)) ? held : 0;
}

/** 无法取消且两帧内不会离开当前姿势的攻击。 */
export function lockedAttack(p: PlayerState) {
  return (
    inRange(p.actionId, 300, 599) &&
    !(p.poseCancellable || p.poseHighJumpCancellable || p.poseFrame + 2 >= p.poseDuration)
  );
}

/** 只剩换牌可选时，限制请求策略的频率。 */
export function cardOnlyDecision(state: BattleState, side: Side, p: PlayerState) {
  return (
    !p.hitstop &&
    getTimeStopFrames(state.players[1 - side]) <= 0 &&
    p.currentFrame % CARD_ONLY_CADENCE === 0
  );
}

/** 检查无需构建静态计划的强制帧。 */
export function isStaticForcedTick(state: BattleState, side: Side, charId?: number) {
  const p = state.players[side];
  character(p, charId);
  return (
    p.hp <= 0 ||
    (lockedAttack(p) &&
      !charge(p) &&
      (p.hand.cards.length <= 1 || !cardOnlyDecision(state, side, p)))
  );
}

/** 按每组技能槽数 stride 查已学变体，优先高编号，原版记为零。 */
export function variant(p: PlayerState, slot: number, stride: number) {
  for (const v of [2, 1]) if (inRange(p.mem[1700 + stride * v + slot], 1, 127)) return v;
  return 0;
}
