import type { BattleState, BattleData, Side } from '../battle/types.ts';

export interface ObservationInput {
  state: BattleState;
  side: Side;
  data: BattleData;
  cancelContactAge?: number;
}
export interface FeatureBuffers {
  readonly dense: Float32Array;
  readonly tokens: Int32Array;
  readonly validityMask: Uint8Array;
}
export interface FeatureBlock {
  readonly id: string;
  write(input: ObservationInput, output: FeatureBuffers): void;
}
