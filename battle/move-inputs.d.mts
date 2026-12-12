import type { Direction, HeadlessEnv, HeadlessSnapshot, InputWord, Side } from '../types/soku.d.ts';

type SupportedMove = '2C' | '2c' | '623C' | '623c';
/** 把 2C 或 623C 按起手朝向展开成世界方向的逐帧输入字。 */
export function moveInputs(move: SupportedMove, direction: Direction, previousInput?: InputWord): InputWord[];
/** 在已 reset 的环境执行招式，返回每一步的观测记录。 */
export function executeMove(env: HeadlessEnv, side: Side, move: SupportedMove,
  opponentInput?: (observation: HeadlessSnapshot) => InputWord): HeadlessSnapshot[];
