/**
 * 【agents/neural/ 神经策略层】提供神经网络逐层计算用的数值函数。
 * 推理后端传入浮点数组，可复用输出空间减少逐帧分配。
 */

/** 按向量均值和方差归一化，再逐项缩放平移，结果写入 out。 */
export function layerNorm(
  x: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  out: Float32Array = new Float32Array(x.length),
) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    varSum += d * d;
  }
  const invStd = 1 / Math.sqrt(varSum / n + 1e-5);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

/** 直接将输入数组改写为 SiLU 激活值并返回同一数组。 */
export function siluInPlace(x: Float32Array) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
  return x;
}

/** 近似计算误差函数，供延迟预测层计算 GELU。 */
export function erf(x: number) {
  // Abramowitz and Stegun 7.1.26. Absolute error below 1.5e-7.
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const polynomial =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x));
}

const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
/** PyTorch gate order is reset, update, candidate. Input and output may alias. */
/** 按 PyTorch 的重置门、更新门、候选值顺序推进 GRU，输出可覆盖原隐藏向量。 */
export function gruStep(
  xGates: Float32Array,
  hGates: Float32Array,
  h: Float32Array,
  hNext: Float32Array = new Float32Array(h.length),
) {
  const hiddenDim = h.length;
  for (let i = 0; i < hiddenDim; i++) {
    const z = i + hiddenDim;
    const n = z + hiddenDim;
    const reset = sigmoid(xGates[i] + hGates[i]);
    const update = sigmoid(xGates[z] + hGates[z]);
    const candidate = Math.tanh(xGates[n] + reset * hGates[n]);
    hNext[i] = (1 - update) * candidate + update * h[i];
  }
  return hNext;
}

/** 将连续八行的同列系数相邻存放，尾部不足八行时保留原行序。 */
export function interleaveRows(weights: Float32Array, rows: number) {
  const cols = weights.length / rows;
  const packed = new Float32Array(weights.length);
  let offset = 0;
  for (let r = 0; r + 7 < rows; r += 8) {
    for (let c = 0; c < cols; c++) {
      for (let k = 0; k < 8; k++) packed[offset++] = weights[(r + k) * cols + c];
    }
  }
  packed.set(weights.subarray(offset), offset);
  return packed;
}

/** 八个输出共享一次输入读取，每行保持从左到右的双精度累加顺序。 */
export function linearInterleaved(
  x: Float32Array,
  weights: Float32Array,
  bias: Float32Array,
  out = new Float32Array(bias.length),
) {
  let i = 0,
    r = 0;
  for (; r + 7 < bias.length; r += 8) {
    let a = bias[r],
      b = bias[r + 1],
      c = bias[r + 2],
      d = bias[r + 3],
      e = bias[r + 4],
      f = bias[r + 5],
      g = bias[r + 6],
      h = bias[r + 7];
    for (let j = 0; j < x.length; j++, i += 8) {
      const v = x[j];
      a += weights[i] * v;
      b += weights[i + 1] * v;
      c += weights[i + 2] * v;
      d += weights[i + 3] * v;
      e += weights[i + 4] * v;
      f += weights[i + 5] * v;
      g += weights[i + 6] * v;
      h += weights[i + 7] * v;
    }
    out[r] = a;
    out[r + 1] = b;
    out[r + 2] = c;
    out[r + 3] = d;
    out[r + 4] = e;
    out[r + 5] = f;
    out[r + 6] = g;
    out[r + 7] = h;
  }
  for (; r < bias.length; r++) {
    let sum = bias[r];
    for (let j = 0; j < x.length; j++) sum += weights[i++] * x[j];
    out[r] = sum;
  }
  return out;
}
