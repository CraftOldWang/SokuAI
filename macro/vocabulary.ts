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
export const MACRO_OUTCOME = Object.freeze(actions.outcomeCodes) as typeof outcomes;
/** 下标对应掩码位，数组中的值才是执行器接收的有效帧延迟。 */
export const DELAY_BUCKETS = Object.freeze(actions.delayBuckets) as readonly DelayBucket[];
export const DELAY_COUNT = DELAY_BUCKETS.length;
export const DEFAULT_HOLD_CADENCE = actions.defaultHoldCadence;
export const CARD_ONLY_CADENCE = actions.cardOnlyCadence;
export const MACRO_EXTRA_DIM = 16;
