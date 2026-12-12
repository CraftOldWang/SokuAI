import type { BattleData, BattleState, Direction, FeatureConfig, InputWord, PlayerState, Side } from '../types/soku.d.ts';

export const A: 16;
export const AB: 256;
export const B: 32;
export const BC: 512;
export const BUTTON_NAMES: ("A" | "B" | "C" | "D" | "AB" | "BC")[];
export const C: 64;
export const CARD_EMBED_DIM: 8;
export const CARD_EMBED_VOCAB: 257;
export const D: 128;
export const DEFAULT_DELAY_FRAMES: 20;
export const DIR9_NAMES: ("N" | "F" | "B" | "U" | "D" | "UF" | "UB" | "DF" | "DB")[];
export const DOWN: 2;
export const ENV_DIM: 37;
export const ENV_DIM_V2: 71;
export const GENERIC_MACRO_ENV_DIM: 91;
export const GENERIC_MACRO_V2_SCHEMA: "generic-macro-v2";
export const GENERIC_MACRO_V3_SCHEMA: "generic-macro-v3";
export const GENERIC_MACRO_V3_SELF_DIM: 115;
export const HAND_SLOTS: 5;
export const HISTORY_OFFSETS: number[];
export const LEFT: 4;
export const MACRO_V3_ENV_DIM: 102;
export const MACRO_V3_SCHEMA: "youmu-allchar-macro-v3";
export const MACRO_V3_SELF_DIM: 100;
export const MACRO_V4_CARD_DIM: 38;
export const MACRO_V4_ENV_DIM: 190;
export const MACRO_V4_SCHEMA: "youmu-allchar-macro-v4";
export const MACRO_V4_SELF_DIM: 138;
export const MACRO_V5_ENV_DIM: 215;
export const MACRO_V5_SCHEMA: "youmu-allchar-macro-v5";
export const MACRO_V5_SELF_DIM: 142;
export const OPP_CHAR_COUNT: 20;
export const RIGHT: 8;
export const SELF_DIM: 29;
export const SELF_DIM_V2: 61;
export const UP: 1;
export const YOUMU_MACRO_LAYOUTS: Readonly<{
  [MACRO_V3_SCHEMA]: FeatureConfig & { selfDim: 100; envDim: 102; featureVersion: 3 };
  [MACRO_V4_SCHEMA]: FeatureConfig & { selfDim: 138; envDim: 190; featureVersion: 4 };
  [MACRO_V5_SCHEMA]: FeatureConfig & { selfDim: 142; envDim: 215; featureVersion: 5 };
}>;

interface ActionMask {
  /** 低六位分别控制 A、B、C、D、AB、BC。 */
  btnMask: number;
  isPureHitstun: boolean;
}

/** 把世界方向转换成以角色面向为前方的输入字。 */
export function toEgoWord(rawWord: InputWord, direction: Direction): InputWord;
export function fromEgoWord(egoWord: InputWord, direction: Direction): InputWord;
export function encodeEgoAction(rawWord: InputWord, direction: Direction):
  { dir9: number; buttons6: number; egoWord: InputWord };
export function decodeEgoAction(dir9: number, buttons6: number, direction: Direction): InputWord;
export function extractSelfFeatures(state: BattleState, side: Side, prevEgoWord?: InputWord): Float32Array;
export function extractEnvFeatures(state: BattleState, side: Side): Float32Array;
/** 返回 [自身动作 ID, 对手动作 ID]。 */
export function extractActionIds(state: BattleState, side: Side): [number, number];
export function extractActionMask(state: BattleState, side: Side): ActionMask;
export function encodeActionMaskByte(state: BattleState, side: Side): number;
export function extractActionMaskV2(state: BattleState, side: Side): ActionMask;
export function encodeActionMaskByteV2(state: BattleState, side: Side): number;
export function extractButtonSupervisionMaskV2(state: BattleState, side: Side): number;
export function extractSelfFeaturesV2(state: BattleState, side: Side): Float32Array;
export function writeSelfFeaturesV2<T extends Float32Array>(state: BattleState, side: Side, out: T): T;
export function extractEnvFeaturesV2(state: BattleState, side: Side): Float32Array;
/** 双方各五个卡牌槽，0 表示空槽，1–256 对应原始卡 ID 0–255。 */
export function extractHandCardTokens(state: BattleState, side: Side): { selfCards: Uint16Array; oppCards: Uint16Array };
export function canScheduleCardCycle(state: BattleState, side: Side): boolean;
export function canCycleCardNow(state: BattleState, side: Side): boolean;
export function writeMacroV4CardFeatures(out: Float32Array, offset: number, state: BattleState, side: Side): void;
/** 计算当前姿势起到序列末尾的剩余帧数。 */
export function remainingPoseTicks(data: BattleData, player: PlayerState): number;
/** 按模型要求的宽度构造环境观测。 */
export function macroEnvFeatures(state: BattleState, side: Side, width: number, data?: BattleData): Float32Array;
