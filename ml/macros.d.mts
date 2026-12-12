import type { BattleData, BattleState, DelayBucket, MacroExecutor, MacroMasks, MacroState, PlayerState, Side } from '../types/soku.d.ts';
import type { AdvanceOptions } from '../battle/advance-frame.mjs';

export {
  MACRO_NAMES, MACRO_COUNT, DELAY_BUCKETS, DELAY_COUNT, DEFAULT_HOLD_CADENCE,
  MACRO_EXTRA_DIM, CARD_ONLY_CADENCE,
} from './macro-vocabulary.mjs';

interface YoumuFeatureOptions {
  data?: BattleData;
  v3?: boolean;
  v4?: boolean;
  v5?: boolean;
  actionable?: boolean;
  cancelContactAge?: number;
}

interface MacroMaskOptions extends YoumuFeatureOptions {
  advanceOptions?: AdvanceOptions;
  defensePlanVersion?: number;
  myonDeliveryGate?: boolean;
  macroMask?: Uint8Array;
  delayMask?: Uint8Array;
}

interface ExecutorOptions extends Omit<MacroMaskOptions, 'macroMask' | 'delayMask' | 'cancelContactAge'> {
  side: Side;
  holdCadence?: number;
  exactHold?: boolean;
}

type YoumuMacroState = Required<MacroState> & { delayBucket: DelayBucket };

/** 追踪可取消命中后的有效帧龄，同一观察可重复读取。 */
export function createCancelClock(): (state: BattleState, side: Side) => number;
/** 提取妖梦宏的扩展观测，可复用调用方提供的缓冲区。 */
export function extractMacroExtraFeatures(state: BattleState, side: Side, options?: YoumuFeatureOptions, out?: Float32Array): Float32Array;
/** 通过输入回执和手牌次序变化判定是否换牌。 */
export function didCycleHand(old: PlayerState, player: PlayerState): boolean;
export function extractMacroMasks(state: BattleState, side: Side, options?: MacroMaskOptions): MacroMasks;
export function hasMacroDecision(state: BattleState, side: Side, masks: MacroMasks): boolean;
/** 把妖梦宏及延迟展开为逐帧输入，并通过下一帧的动作或牌序确认执行结果。 */
export function createMacroExecutor(options: ExecutorOptions): MacroExecutor & {
  status(): YoumuMacroState;
  lastOutcome(): YoumuMacroState;
};
