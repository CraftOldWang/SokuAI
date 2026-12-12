import type { BattleData, BattleState, BattleStats, InputWord, PlayerState } from '../../types/soku.d.ts';
import type { BattleContext, InputFreeze, CharacterProgram } from './game-rules.mjs';

export interface AdvanceOptions {
  stats?: BattleStats;
  practice?: { trialKeys?: readonly unknown[]; [key: string]: unknown };
  presentation?: object;
  programs?: ReadonlyMap<number, CharacterProgram>;
  strict?: boolean;
  diagnostics?: unknown;
  cloneFrame?: (previous: BattleState) => BattleState;
  applyInput?: (player: PlayerState, word: InputWord, freeze: InputFreeze, data: BattleData, context: BattleContext) => void;
  afterInputs?: (state: BattleState) => void;
  dispatchInput?: (context: BattleContext, player: PlayerState) => void;
  /** 在战斗阶段只处理角色与接触，用于预判输入的结果。 */
  fighterReceiptOnly?: boolean;
}

/** 取得持有传入状态的录像步进函数。每次调用就地更新该状态。 */
export function replayStepper(state: BattleState, data: BattleData, stats?: BattleStats, options?: AdvanceOptions):
  (p1: InputWord, p2: InputWord) => BattleState;

/** 默认克隆上一帧后推进对局。双方输入处理先于角色更新。 */
export function advanceFrame(previous: BattleState, p1Input: InputWord, p2Input: InputWord, data: BattleData, options?: AdvanceOptions): BattleState;

/** 复制妖梦训练帧，复制输入与历史环的数组，共享已有历史记录。 */
export function cloneYoumuTrainingFrame(previous: BattleState): BattleState;
