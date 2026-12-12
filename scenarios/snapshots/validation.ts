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

export function validateStart(key: LegacyKey, state: BattleState) {
  const actions = startingActions[key.category];
  if (actions && !actions.includes(state.players[1 - key.side].actionId))
    throw Error('Invalid drill starting action');
}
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
export function validateNormal(row: LegacyKey, targetChar: number) {
  if (
    row.targetChar !== targetChar ||
    !allowed[row.category]?.includes(row.tag ?? '') ||
    !row.sha256
  )
    throw Error('Invalid normal rival snapshot descriptor');
}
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
