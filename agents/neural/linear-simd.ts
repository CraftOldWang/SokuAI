/** 可选的 WebAssembly SIMD 推理。权重在加载时打包，运行时只复制窄输入列。 */
import fs from 'node:fs';
import { interleaveRows } from './kernels.ts';

type Multiply = (x: number, w: number, b: number, out: number, endX: number, endY: number) => void;
let compiled: WebAssembly.Module | null | undefined;

function disableSimd(error: unknown) {
  compiled = null;
  console.warn('WebAssembly SIMD unavailable, using JS:', String(error));
}

function simdModule() {
  if (typeof WebAssembly === 'undefined') return null;
  if (compiled !== undefined) return compiled;
  try {
    compiled = new WebAssembly.Module(fs.readFileSync(new URL('./linear.wasm', import.meta.url)));
  } catch (error) {
    disableSimd(error);
  }
  return compiled;
}

/** 同步使用固定工作区。每行按 JS 版的顺序用双精度累加，最后只舍入一次。 */
export function prepareLinear8(
  weights: Float32Array,
  bias: Float32Array,
  width: number,
  packed = false,
) {
  const rows = bias.length;
  if (
    rows < 8 ||
    rows % 8 ||
    !Number.isSafeInteger(width) ||
    width < 1 ||
    weights.length !== rows * width
  )
    return;
  const module = simdModule();
  if (!module) return;
  const bytes = 4 * (width + weights.length + 2 * rows);
  if (bytes > 0x7fffffff) return;
  const pages = Math.ceil(bytes / 65536);
  let memory: WebAssembly.Memory;
  let mul: Multiply;
  try {
    memory = new WebAssembly.Memory({ initial: pages, maximum: pages });
    const { linear8 } = new WebAssembly.Instance(module, { env: { memory } }).exports;
    if (typeof linear8 !== 'function') throw Error('Missing linear8 export');
    mul = linear8 as Multiply;
  } catch (error) {
    disableSimd(error);
    return;
  }
  const x = new Float32Array(memory.buffer, 0, width);
  const w = new Float32Array(memory.buffer, x.byteLength, weights.length);
  const b = new Float32Array(memory.buffer, w.byteOffset + w.byteLength, rows);
  const out = new Float32Array(memory.buffer, b.byteOffset + b.byteLength, rows);
  w.set(packed ? weights : interleaveRows(weights, rows));
  b.set(bias);
  return (input: Float32Array) => {
    if (input.length !== width) throw Error('SIMD input width mismatch');
    x.set(input);
    mul(0, w.byteOffset, b.byteOffset, out.byteOffset, x.byteLength, bytes);
    return out;
  };
}
