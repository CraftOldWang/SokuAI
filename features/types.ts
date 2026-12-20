/**
 * 【features/ 观测编码层】约定每个特征块如何接收战局并写入观测。
 * 布局根据这些接口将当前帧和对应缓冲区切片交给各块。
 */

import type { BattleState, BattleData, Side } from '../battle/types.ts';
import type { HitHistorySnapshot } from '../battle/queries/index.ts';

/** 本方席位决定观察视角，另可传入距离可取消接触的帧数。 */
export interface ObservationInput {
  state: BattleState;
  side: Side;
  data: BattleData;
  cancelContactAge?: number;
  youmuPlannerMode?: 'forecast' | 'static';
  macroMode?: 'youmu' | 'generic';
  /** 截至当前帧的命中和跨身历史。单帧查询可省略。 */
  hitHistory?: HitHistorySnapshot;
}
/** 连续值、类别编号和物件槽有效位分别存储，避免混用数值类型。 */
export interface FeatureBuffers {
  readonly dense: Float32Array;
  readonly tokens: Int32Array;
  readonly validityMask: Uint8Array;
}
/** 用稳定的块名把契约中的字段规格与实际编码函数关联。 */
export interface FeatureBlock {
  readonly id: string;
  /** 只填调用方分配给本块的数组视图，各数组从局部下标零开始。 */
  write(input: ObservationInput, output: FeatureBuffers): void;
}
