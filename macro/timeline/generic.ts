/**
 * 【macro/ 宏动作层】为候选宏复用相同等待时间和输入前缀的预测帧。
 * 通用规划器通过仿真预测会话分叉，检查出招后的实际结果。
 */

import type { BattleState, BattleData, Side } from '../../battle/types.ts';
import type { ForecastNode, ForecastMetadata } from '../../battle/forecast/index.ts';
import { ForecastSession } from '../../battle/forecast/index.ts';
import { getTimeStopFrames, isFighting } from '../../battle/queries/index.ts';

/** 把一次预测会话的根、分支和末帧检查封装成规划器接口。 */
export type Timeline = ReturnType<typeof forecastTimeline>;
/** node 是等待结束时的检查点，wall 是含冻结在内的实际帧数。 */
export type Wait = { node: ForecastNode; wall: number };

export { cloneForecastFrame, genericAdvanceOptions } from '../../battle/forecast/index.ts';

// Guard waits use back or down-back through hitstop and stop at the first
// change of guard action. The command itself may dispatch on the recovery tick.
/** 持续按后或下后，按有效帧查询等待结果，防御动作改变后返回 null。 */
export function guardEscapeWaits(timeline: Timeline, side: Side, word: number) {
  const initial = timeline.root.state;
  const action = initial.players[side].actionId;
  const waits = [{ node: timeline.root, wall: 0 }];
  return function at(active: number) {
    while (waits.length <= active) {
      let { node, wall } = waits.at(-1)!;
      let frozen;
      do {
        const { state } = node;
        const p = state.players[side];
        if (
          !isFighting(state) ||
          state.currentRound !== initial.currentRound ||
          p.actionId !== action ||
          wall >= 180
        )
          return null;
        frozen = p.hitstop > 0 || getTimeStopFrames(state.players[1 - side]) > 0;
        node = timeline.child(node, word);
        wall++;
      } while (frozen);
      waits.push({ node, wall });
    }
    const wait = waits[active];
    return wait.node.state.players[side].actionId === action ? wait : null;
  };
}

/** 从当前帧建立共享预测树，支持继续分叉或只判断最后一帧的动作。 */
export function forecastTimeline(
  state: BattleState,
  side: Side,
  data: BattleData,
  metadata?: ForecastMetadata,
) {
  const session = new ForecastSession(state, side, data, metadata, Boolean(metadata));
  return {
    root: session.root,
    close: () => session.close(),
    child: (parent: ForecastNode, word: number) => session.fork(parent, word),
    waitNode: (state: BattleState) => session.waitNode(state),
    receipt: (parent: ForecastNode, word: number) => session.legacyReceipt(parent, word),
    /** 对跳跃或指定普攻尝试快速判定，无法确定时返回 undefined 供完整推演。 */
    terminal(parent: ForecastNode, word: number, macro: number, ids?: ReadonlySet<number>) {
      if (macro >= 5 && macro <= 10) return session.projectAction(parent, word, 'jump');
      if (!ids || macro < 28 || macro > 39) return;
      return session.projectAction(parent, word, macro < 34 ? 'a' : macro < 37 ? 'b' : 'c');
    },
  };
}
