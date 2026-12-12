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

export function siluInPlace(x: Float32Array) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
  return x;
}

export function erf(x: number) {
  // Abramowitz and Stegun 7.1.26. Absolute error below 1.5e-7.
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const polynomial =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x));
}

const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
/** PyTorch gate order is reset, update, candidate. Input and output may alias. */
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
