/**
 * 【scenarios/ 场景层】在训练前检查快照描述、角色范围和练习起始动作。
 * 加载器先验证元数据，解压后再把实际局面与练习要求比对。
 */

import type { BattleState } from '../../battle/types.ts';
import { startingActions, specialistProfiles } from '../drills/index.ts';
import type { LegacyKey } from './types.ts';

export const top10 = Object.freeze([0, 2, 3, 5, 6, 7, 9, 14, 17, 18]);
export const categories = Object.freeze([
  'corner_guard',
  'mid_guard',
  'wrong_block',
  'myon_2c_cover',
  'tk_setup',
]);
const allowed: Record<string, string[]> = {
  punish: ['big_recovery', 'blocked_623c', 'loop_escape'],
  post_escape: ['post_2dd', 'post_28', 'post_6d', 'fake_gap_28', 'uncovered_3a', 'uncovered_6a'],
  initiative: ['initiative'],
  hitconfirm: ['hitconfirm'],
};

/** 若练习规定起手动作，检查对手当前 actionId 是否符合要求。 */
export function validateStart(key: LegacyKey, state: BattleState) {
  const actions = startingActions[key.category];
  if (actions && !actions.includes(state.players[1 - key.side].actionId))
    throw Error('Invalid drill starting action');
}
/** 检查席位、帧号、回合、对手和来源标识，提供摘要时还要检查格式。 */
export function validateDescriptor(row: LegacyKey) {
  if (
    ![0, 1].includes(row.side) ||
    !Number.isSafeInteger(row.frame) ||
    row.frame < 0 ||
    !Number.isSafeInteger(row.round) ||
    row.round < 0 ||
    !Number.isInteger(row.opponent) ||
    row.opponent < 0 ||
    row.opponent >= 20 ||
    !row.category ||
    !row.replay ||
    (row.sha256 !== undefined && !/^[a-f0-9]{64}$/.test(row.sha256))
  )
    throw Error('Invalid snapshot descriptor');
}
/** 核对常规对手池的训练角色、类别对应标签和必填摘要。 */
export function validateNormal(row: LegacyKey, targetChar: number) {
  if (
    row.targetChar !== targetChar ||
    !allowed[row.category]?.includes(row.tag ?? '') ||
    !row.sha256
  )
    throw Error('Invalid normal rival snapshot descriptor');
}
/** 按专项或连段模式筛选类别，妖梦训练还要核对允许的对手名单。 */
export function validateCategory(
  row: LegacyKey,
  targetChar: number,
  specialist = false,
  combo = false,
) {
  const valid = specialist
    ? Object.hasOwn(specialistProfiles, row.category)
    : categories.includes(row.category);
  if (
    (!valid && !(combo && row.category === 'guard_crush_followup')) ||
    (targetChar === 5 && !top10.includes(row.opponent))
  )
    throw Error('Invalid reset pool category or opponent');
}
