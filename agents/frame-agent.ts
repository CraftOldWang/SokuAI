import type { BattleData, BattleState, InputWord, Side, EngineEvent } from '../battle/types.ts';
import type { BattleView } from '../battle/view.ts';

export type InputMask = InputWord;
export interface AgentContext {
  readonly side: Side;
  readonly data: BattleData;
  readonly seed: number;
  readonly charId: number;
}
/** Full frame for planners and Lua. Treat simulator fields as read-only. */
export interface FrameView extends BattleView {
  readonly state: BattleState;
}
export interface FrameAgent {
  readonly id: string;
  reset(context: AgentContext): void;
  step(view: FrameView): InputMask;
  event?(event: EngineEvent): void;
}
