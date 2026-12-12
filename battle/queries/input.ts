import type { Direction, InputWord } from '../../types/soku.d.ts';
import { DIRECTION, INPUT_BITS } from '../constants/common.ts';

/** In facing-relative input, bit 2 is back and bit 3 is forward. */
export function toEgoWord(word: InputWord, facing: Direction): InputWord {
  const { MASK, LEFT, RIGHT } = INPUT_BITS;
  const input = word & MASK;
  if (facing !== DIRECTION.LEFT) return input;
  return (input & ~(LEFT | RIGHT)) | ((input & LEFT) << 1) | ((input & RIGHT) >> 1);
}

export function fromEgoWord(word: InputWord, facing: Direction): InputWord {
  return toEgoWord(word, facing);
}
