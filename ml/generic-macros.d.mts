import type {
  BattleData, BattleState, CharacterId, HandCard, MacroExecutor, MacroIndex, MacroMasks,
  MacroPlan, MacroSchema, ParsedReplay, PlayerState, Side,
} from '../types/soku.d.ts';

export { MACRO_NAMES, DELAY_BUCKETS, MACRO_COUNT, MACRO_EXTRA_DIM, DEFAULT_HOLD_CADENCE } from './macro-vocabulary.mjs';

interface GenericOptions {
  data: BattleData;
  /** 缺省时用当前角色，传入时会校验角色是否相符。 */
  charId?: CharacterId;
}

interface BufferOptions extends GenericOptions {
  macroMask?: Uint8Array;
  delayMask?: Uint8Array;
}

type CardEvent = 'penny' | 'upgrade' | 'card';
type PlanRow = (MacroPlan | undefined)[];

interface MacroPlanSet {
  /** 按宏 ID、延迟桶下标查找计划。 */
  rows: (PlanRow | undefined)[];
  bits: Uint8Array;
  count: number;
  cancel: boolean;
}

interface LazyPlanSession {
  planSingleMacro(macro: MacroIndex): boolean;
  hasDecision(selected?: MacroIndex): boolean;
  completeMacro(macro: MacroIndex): { row: PlanRow; bits: number; cancel: boolean };
  allPlans(): MacroPlanSet;
}

interface GenericTopCard extends HandCard {
  kind: 'skill' | 'system' | 'spell';
  slot: number | null;
  variant: number | null;
  /** 预计发动或升级后进入的动作 ID。 */
  activate: number | null;
  upgrade: number | null;
}

interface GenericLabelEvent {
  macro: MacroIndex | null;
  id: number;
  kind: CardEvent | 'cycle' | 'entry';
}

export function extractGenericMacroExtraFeatures(state: BattleState, side: Side,
  options?: Partial<GenericOptions> & { macroSchema?: MacroSchema }, out?: Float32Array): Float32Array;
export { extractGenericMacroExtraFeatures as extractMacroExtraFeatures };
export function genericMoveTable(state: BattleState, side: Side, options: GenericOptions):
  Record<'ground' | 'air', Record<string, number[]>>;
export function cardEvent(old: PlayerState, player: PlayerState): CardEvent | null;
export function isKnownForcedTick(state: BattleState, side: Side, charId: CharacterId, data: BattleData): boolean;
export function createLazyPlanSession(state: BattleState, side: Side, options: GenericOptions): LazyPlanSession;
export function plansFor(state: BattleState, side: Side, options: GenericOptions): MacroPlanSet;
export function extractMacroMasks(state: BattleState, side: Side, options: BufferOptions): MacroMasks;
export function resolveGenericTopCard(state: BattleState, side: Side, options: GenericOptions): GenericTopCard | null;
/** 将通用宏计划逐帧执行，并核对实战回执。 */
export function createMacroExecutor(options: GenericOptions & { side: Side; holdCadence?: number }): MacroExecutor;
export function labelGenericEvent(old: PlayerState, player: PlayerState, options: GenericOptions): GenericLabelEvent | null;
export function hasMacroDecision(state: BattleState, side: Side, masks: MacroMasks): boolean;
/** 从录像后续输入识别本帧的宏标签。bucket 是延迟桶下标，dt 是经过的帧数。 */
export function labelGenericDecision(state: BattleState, replay: ParsedReplay, side: Side, data: BattleData):
  { macro: MacroIndex; bucket: number; dt: number; reason: string | null; command: boolean; missed?: GenericLabelEvent } | null;
