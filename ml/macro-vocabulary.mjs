// 链路 4 · 宏动作词表。数组下标就是策略输出的宏 ID，读取掩码和已保存的动作时须沿用此顺序。
export const MACRO_NAMES = Object.freeze([
  // 0–4 等待、行走与防御；5–12 跳跃、高跳与冲刺；13–20 八向飞行。
  'WAIT',
  'WALK_FORWARD',
  'BACK_HIGH_GUARD',
  'CROUCH',
  'LOW_GUARD',
  'JUMP_NEUTRAL',
  'JUMP_FORWARD',
  'JUMP_BACKWARD',
  'HIGH_JUMP_NEUTRAL',
  'HIGH_JUMP_FORWARD',
  'HIGH_JUMP_BACKWARD',
  'DASH_FORWARD',
  'DASH_BACKWARD',
  'FLY_1',
  'FLY_2',
  'FLY_3',
  'FLY_4',
  'FLY_6',
  'FLY_7',
  'FLY_8',
  'FLY_9',
  // 21–24 结界逃脱，25–27 受身。方向数字采用格斗游戏的小键盘记法。
  'BORDER_ESCAPE_DOWN',
  'BORDER_ESCAPE_DOWN_BACK',
  'BORDER_ESCAPE_FORWARD',
  'BORDER_ESCAPE_BACKWARD',
  'TECH_FORWARD',
  'TECH_BACKWARD',
  'TECH_NEUTRAL',
  // 28–39 普通攻击与射击，40–42 冲刺攻击，43–50 四种指令技各分 B/C 两键。
  'A',
  '4A',
  '2A',
  '3A',
  '6A',
  'j.8A',
  'B',
  '2B',
  '6B',
  'C',
  '2C',
  '6C',
  '66A',
  '66B',
  '66C',
  '236B',
  '236C',
  '623B',
  '623C',
  '214B',
  '214C',
  '22B',
  '22C',
  // 51–54 依次为发动首牌、轮换手牌、维持蓄力、升级首张技能卡。
  'ACTIVATE_TOP_CARD',
  'CYCLE_HAND',
  'HOLD_CHARGE',
  'UPGRADE_TOP_SKILL',
]);
export const MACRO_COUNT = 55;
export const MACRO_OUTCOME = Object.freeze({
  forced: 0,
  completed: 1,
  interrupted: 2,
  invalid: 3,
  pending: 4,
});
// 延迟头输出桶下标，映射为 0、1、2、4、8、14 帧。默认持续输入按 4 帧决策，仅换牌的决策另用 16 帧节奏。
export const DELAY_BUCKETS = Object.freeze([0, 1, 2, 4, 8, 14]);
export const DELAY_COUNT = DELAY_BUCKETS.length;
export const DEFAULT_HOLD_CADENCE = 4;
export const MACRO_EXTRA_DIM = 16;
export const CARD_ONLY_CADENCE = 16;
