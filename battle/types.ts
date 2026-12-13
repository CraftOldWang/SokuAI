/**
 * 【battle/ 仿真防腐层】汇集仿真边界共用的 TypeScript 类型。
 * 从底层声明转出战局、角色与输入等类型，供环境和策略标注接口。
 */

export type {
  ActionSequence,
  AttackBox,
  MoveFrame,
  BattleData,
  Box,
  Pose,
  InputWord,
  YoumuDifficulty,
  YoumuOptions,
  BattleEvent as EngineEvent,
  BattleStats,
  BattleObject,
  BattleState,
  HandCard,
  PlayerHand,
  PlayerState,
  ParsedReplay,
  ReplayMetadata,
  Side,
} from '../types/soku.d.ts';
