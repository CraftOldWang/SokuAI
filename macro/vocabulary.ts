/**
 * 【macro/ 宏动作层】将动作契约中的下标、结果码和节拍转成共享常量。
 * 规划、采样和执行共用同一套宏顺序和延迟桶映射。
 */

import { loadActionContract } from '../contracts/index.ts';
import type { DelayBucket } from '../contracts/index.ts';

const actions = loadActionContract();
const outcomes = { forced: 0, completed: 1, interrupted: 2, invalid: 3, pending: 4 } as const;
if (
  actions.macroNames.length !== 55 ||
  new Set(actions.macroNames).size !== 55 ||
  actions.delayBuckets.join(',') !== '0,1,2,4,8,14' ||
  Object.entries(outcomes).some(([key, value]) => actions.outcomeCodes[key] !== value)
) {
  throw Error('Incompatible macro action contract');
}
export const MACRO_NAMES = Object.freeze(actions.macroNames);
export const MACRO_COUNT = MACRO_NAMES.length;
/** 保留旧契约的下标。回放记录实际发生的切卡，推理只允许不会吞掉主动作的组合。 */
export const CYCLE_HAND = MACRO_NAMES.indexOf('CYCLE_HAND');
export function canLabelCycle(macroId: number) {
  return macroId !== CYCLE_HAND && macroId !== 51 && macroId !== 54;
}
export function permitsParallelCycle(macroId: number) {
  return (macroId >= 0 && macroId <= 7) || (macroId >= 43 && macroId <= 50);
}
export const MACRO_OUTCOME = Object.freeze(actions.outcomeCodes) as typeof outcomes;
/** 下标对应掩码位，数组中的值才是执行器接收的有效帧延迟。 */
export const DELAY_BUCKETS = Object.freeze(actions.delayBuckets) as readonly DelayBucket[];
export const DELAY_COUNT = DELAY_BUCKETS.length;
export const DEFAULT_HOLD_CADENCE = actions.defaultHoldCadence;
/** 等待、步行、蹲伏及两种防御在下一帧即可再次决策。 */
export const BASIC_HOLD_CADENCE = actions.basicHoldCadence;
export function isBasicHold(macroId: number) {
  return macroId >= 0 && macroId <= 4;
}
/** 已经在前冲时，每帧检查冲刺攻击；前冲的起手仍按指令执行。 */
export function holdNeedsNextFrame(macroId: number) {
  return isBasicHold(macroId) || macroId === 11;
}
/** 普通攻击、弹幕、冲刺攻击、技能和顶牌发动共用攻击统计口径。 */
export function isAttackMacro(macroId: number) {
  return macroId >= 28 && macroId <= 51;
}
export const CARD_ONLY_CADENCE = actions.cardOnlyCadence;
export const MACRO_EXTRA_DIM = 16;
