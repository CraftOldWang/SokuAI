import { createLayout, assertLayoutCompatible, type FeatureLayout } from './layout.ts';
import type { FeatureBuffers, ObservationInput } from './types.ts';

export function allocateObservation(layout: FeatureLayout): FeatureBuffers {
  return {
    dense: new Float32Array(layout.denseDim),
    tokens: new Int32Array(layout.tokenDim),
    validityMask: new Uint8Array(layout.entityCapacity),
  };
}
// Views are bound once. The returned observation is valid until the next write.
export class FeatureWriter {
  readonly layout: FeatureLayout;
  readonly buffers: FeatureBuffers;
  readonly #steps: ((input: ObservationInput) => void)[];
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
  write(input: ObservationInput) {
    this.buffers.dense.fill(0);
    this.buffers.tokens.fill(0);
    this.buffers.validityMask.fill(0);
    for (const step of this.#steps) step(input);
    return this.buffers;
  }
}
