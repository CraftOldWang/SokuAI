/** 连续观测的数值边界，使异常引擎值无法主导模型输入。 */
export const MAX_DENSE_FEATURE = 10;

// 每个 worker 独立累计，仅异常路径写计数。导出时取区间差值，不重置其他写入器的统计。
let rawNonfinite = 0;
export function rawNonfiniteCount() {
  return rawNonfinite;
}

/** 保留旧版可选字段的默认值，缺席的字段不计入异常。 */
export function finiteOr(value: number | undefined, fallback: number) {
  if (value === undefined) return fallback;
  if (Number.isFinite(value)) return value;
  rawNonfinite++;
  return fallback;
}

/** 将归一化后的值限幅。缺失值和无法解释的数值按零处理。 */
export function boundFeature(value: number, min = -MAX_DENSE_FEATURE, max = MAX_DENSE_FEATURE) {
  if (!Number.isFinite(value)) {
    rawNonfinite++;
    if (Number.isNaN(value)) return 0;
  }
  return Math.max(min, Math.min(max, value));
}

/** 在组装完观测后为所有连续特征提供同样的数值上限。 */
export function boundDense(out: Float32Array) {
  for (let i = 0; i < out.length; i++) out[i] = boundFeature(out[i]);
  return out;
}
