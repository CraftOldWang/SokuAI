/** 有序词表，索引就是模型输出的宏 ID。 */
export const MACRO_NAMES: readonly [
  "WAIT", "WALK_FORWARD", "BACK_HIGH_GUARD", "CROUCH", "LOW_GUARD",
  "JUMP_NEUTRAL", "JUMP_FORWARD", "JUMP_BACKWARD", "HIGH_JUMP_NEUTRAL", "HIGH_JUMP_FORWARD",
  "HIGH_JUMP_BACKWARD", "DASH_FORWARD", "DASH_BACKWARD", "FLY_1", "FLY_2",
  "FLY_3", "FLY_4", "FLY_6", "FLY_7", "FLY_8",
  "FLY_9", "BORDER_ESCAPE_DOWN", "BORDER_ESCAPE_DOWN_BACK", "BORDER_ESCAPE_FORWARD", "BORDER_ESCAPE_BACKWARD",
  "TECH_FORWARD", "TECH_BACKWARD", "TECH_NEUTRAL", "A", "4A",
  "2A", "3A", "6A", "j.8A", "B",
  "2B", "6B", "C", "2C", "6C",
  "66A", "66B", "66C", "236B", "236C",
  "623B", "623C", "214B", "214C", "22B",
  "22C", "ACTIVATE_TOP_CARD", "CYCLE_HAND", "HOLD_CHARGE", "UPGRADE_TOP_SKILL",
];
export const MACRO_COUNT: 55;
export const MACRO_OUTCOME: Readonly<{
  forced: 0;
  completed: 1;
  interrupted: 2;
  invalid: 3;
  pending: 4;
}>;
/** 桶下标到实际延迟帧数的映射。 */
export const DELAY_BUCKETS: readonly [0, 1, 2, 4, 8, 14];
export const DELAY_COUNT: 6;
export const DEFAULT_HOLD_CADENCE: 4;
export const MACRO_EXTRA_DIM: 16;
export const CARD_ONLY_CADENCE: 16;
