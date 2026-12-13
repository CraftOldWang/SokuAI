/**
 * 【agents/ 逐帧玩家层】对局循环通过统一接口驱动神经网络、Lua 和脚本玩家。
 * 每帧传入只读视图，收回引擎可用的按键位掩码。
 */

import type { BattleData, BattleState, InputWord, Side, EngineEvent } from '../battle/types.ts';
import type { BattleView } from '../battle/view.ts';
import type { HitHistorySnapshot } from '../battle/queries/index.ts';

/** 同一帧可同时按下的方向和按钮，按位组合。 */
export type InputMask = InputWord;
/** 开局分配的席位、角色、随机种子和双方共用的战斗数据。 */
export interface AgentContext {
  readonly side: Side;
  readonly data: BattleData;
  readonly seed: number;
  readonly charId: number;
}
/** Full frame for planners and Lua. Treat simulator fields as read-only. */
/** 在稳定视图上附带规划和 Lua 所需的完整状态，按只读方式使用。 */
export interface FrameView extends BattleView {
  readonly state: BattleState;
  readonly hitHistory?: HitHistorySnapshot;
}
/** 每个实例控制一方，由环境负责开局、逐帧询问和事件回传。 */
export interface FrameAgent {
  readonly id: string;
  /** 新对局开始前绑定本方上下文，清除上一局的记忆。 */
  reset(context: AgentContext): void;
  /** 根据推进前的视图给出这一帧的世界方向输入。 */
  step(view: FrameView): InputMask;
  /** 接收引擎原始事件，供有记忆的策略更新反应。 */
  event?(event: EngineEvent): void;
}
