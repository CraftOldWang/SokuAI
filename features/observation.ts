/**
 * 【features/ 观测编码层】将战局按布局写进可复用的观测数组。
 * 宏控制器逐帧调用，特征块只改写预先分给自己的区段。
 */

import { createLayout, assertLayoutCompatible, type FeatureLayout } from './layout.ts';
import type { FeatureBuffers, ObservationInput } from './types.ts';
import { boundDense, rawNonfiniteCount } from './blocks/range.ts';
export { rawNonfiniteCount };

/** 按布局一次分配浮点、整数和有效位数组，供后续多帧复用。 */
export function allocateObservation(layout: FeatureLayout): FeatureBuffers {
  return {
    dense: new Float32Array(layout.denseDim),
    tokens: new Int32Array(layout.tokenDim),
    validityMask: new Uint8Array(layout.entityCapacity),
  };
}
// Views are bound once. The returned observation is valid until the next write.
/** 预先绑定每块的数组视图，避免逐帧重新切片分配。 */
export class FeatureWriter {
  readonly layout: FeatureLayout;
  readonly buffers: FeatureBuffers;
  rawNonfiniteBeforeSanitization = 0;
  readonly #steps: ((input: ObservationInput) => void)[];
  /** 校验缓冲区类型和长度，可同时核对模型指定的布局指纹。 */
  constructor(
    layout: FeatureLayout = createLayout(),
    buffers = allocateObservation(layout),
    expectedFingerprint?: string,
  ) {
    if (expectedFingerprint !== undefined) assertLayoutCompatible(layout, expectedFingerprint);
    const { dense, tokens, validityMask } = buffers;
    if (
      !(dense instanceof Float32Array) ||
      dense.length !== layout.denseDim ||
      !(tokens instanceof Int32Array) ||
      tokens.length !== layout.tokenDim ||
      !(validityMask instanceof Uint8Array) ||
      validityMask.length !== layout.entityCapacity
    )
      throw RangeError('Observation buffer layout mismatch');
    this.layout = layout;
    this.buffers = buffers;
    this.#steps = layout.entries.map((e) => {
      const view = {
        dense: dense.subarray(e.denseOffset, e.denseOffset + e.dense),
        tokens: tokens.subarray(e.tokenOffset, e.tokenOffset + e.tokens),
        validityMask: validityMask.subarray(e.maskOffset, e.maskOffset + e.capacity),
      };
      return (input) => e.block.write(input, view);
    });
  }
  /** 先清零再填入当前帧，返回同一组数组，跨帧保存需在下次写入前复制。 */
  write(input: ObservationInput) {
    const before = rawNonfiniteCount();
    this.buffers.dense.fill(0);
    this.buffers.tokens.fill(0);
    this.buffers.validityMask.fill(0);
    for (const step of this.#steps) step(input);
    boundDense(this.buffers.dense);
    this.rawNonfiniteBeforeSanitization += rawNonfiniteCount() - before;
    return this.buffers;
  }
}
