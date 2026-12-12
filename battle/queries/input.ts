/**
 * 【battle/ 仿真防腐层】在屏幕左右与角色前后之间转换按键。
 * 特征编码和宏执行依据当前朝向共用同一套水平翻转规则。
 */

import type { Direction, InputWord } from '../../types/soku.d.ts';
import { DIRECTION, INPUT_BITS } from '../constants/common.ts';

/** In facing-relative input, bit 2 is back and bit 3 is forward. */
/** 将世界输入转成 ego word，面左时交换左右位，位 2 表示后、位 3 表示前。 */
export function toEgoWord(word: InputWord, facing: Direction): InputWord {
  const { MASK, LEFT, RIGHT } = INPUT_BITS;
  const input = word & MASK;
  if (facing !== DIRECTION.LEFT) return input;
  return (input & ~(LEFT | RIGHT)) | ((input & LEFT) << 1) | ((input & RIGHT) >> 1);
}

/** 按执行帧的朝向把相对前后还原成屏幕左右，保留其他有效按键。 */
export function fromEgoWord(word: InputWord, facing: Direction): InputWord {
  return toEgoWord(word, facing);
}
