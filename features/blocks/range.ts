/** 连续观测的数值边界，使异常引擎值无法主导模型输入。 */
export const MAX_DENSE_FEATURE = 10;

/** 将归一化后的值限幅。缺失值和无法解释的数值按零处理。 */
export function boundFeature(value: number, min = -MAX_DENSE_FEATURE, max = MAX_DENSE_FEATURE) {
  return Number.isNaN(value) ? 0 : Math.max(min, Math.min(max, value));
}

/** 在组装完观测后为所有连续特征提供同样的数值上限。 */
export function boundDense(out: Float32Array) {
  for (let i = 0; i < out.length; i++) out[i] = boundFeature(out[i]);
  return out;
}
