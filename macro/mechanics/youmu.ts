/**
 * 【macro/ 宏动作层】将妖梦专有计时、技能和蓄力字段转成出招条件。
 * 宏规划与特征提取复用同一套角色状态解释。
 */

import type { BattleData, PlayerState } from '../../battle/types.ts';
import { moveSequences } from '../../battle/queries/index.ts';

const A = 16,
  B = 32,
  C = 64,
  CHARGE_LATCH = 2036,
  TIME_STOP = 1192;
/** 按字节偏移读取角色标志，缺少对应字段时返回零。 */
export const byte = (p: PlayerState, offset: number) => p.mem?.[offset] ?? 0;
/** 按字节偏移读取有符号短整数，供动作计时判断。 */
export const short = (p: PlayerState, offset: number) =>
  ((byte(p, offset) | (byte(p, offset + 1) << 8)) << 16) >> 16;
/** 读取当前角色实际适用的天气编号。 */
export const moveWeather = (p: PlayerState) => short(p, 1324);
/** 合并自身命中停顿与对方时停，扣掉两者同时递减的重叠帧。 */
export function freeze(p: PlayerState, opp: PlayerState) {
  // The worker can retain only selected memory bytes for the previous frame.
  const spell = Math.max(0, short(opp, TIME_STOP));
  // The last spell-stop tick also decrements self hitstop in end-of-frame timers.
  return p.hitstop + spell - Number(p.hitstop > 0 && spell > 0);
}

/** 按技能槽判断当前装备的妖梦技能版本。 */
export function skillVariant(p: PlayerState, slot: number) {
  return byte(p, 1708 + slot) >= 1 && byte(p, 1708 + slot) < 128
    ? 2
    : byte(p, 1704 + slot) >= 1 && byte(p, 1704 + slot) < 128
      ? 1
      : 0;
}

/** 从蓄力标志和上帧按键还原单个持续按住的按钮。 */
export function chargeButton(p: PlayerState) {
  if (!byte(p, CHARGE_LATCH)) return 0;
  const id = p.actionId;
  const button =
    id < 300 || id >= 600 ? 0 : id < 400 ? A : id <= 408 ? B : id < 500 ? C : p.prevWord & (B | C);
  return button && (button & (button - 1)) === 0 && p.prevWord & button ? button : 0;
}

// 2036 is shared by several move initializers, including shots whose update
// never branches on it. Only expose a held button before a charge branch.
/** 仅在后续动作会实际读取蓄力分支时暴露按键，排除共用标志的干扰。 */
export function meaningfulCharge(p: PlayerState) {
  const { actionId: id, sequenceId: sequence, poseId: pose } = p;
  if (id === 302 || id === 304)
    return sequence === 0 && pose < (id === 302 ? 4 : 5) ? chargeButton(p) : 0;
  if (id === 525 || id === 526) return sequence === 0 && pose < 7 ? chargeButton(p) : 0;
  if (id >= 550 && id <= 553) return sequence < 3 ? chargeButton(p) : 0;
  return 0;
}

/** 取妖梦指定 actionId 下的动画序列组，供预判姿势变化。 */
export function sequenceRing(data: BattleData, action: number) {
  return moveSequences(data, 5, action);
}

/** 识别需要跟踪蓄力分支的妖梦普攻编号。 */
export const chargeNormal = (id: number) => id === 302 || id === 304;
