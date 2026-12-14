/**
 * 【agents/neural/ 神经策略层】集中处理可复现的随机选择。
 * 脚本和神经策略传入种子或随机源，采样时按掩码排除非法项。
 */

/** 相同种子和调用顺序产生相同的随机序列。 */
export function makeRng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

/** 仅在允许的下标中采样，温度非正时取最高分，空掩码会报错。 */
export function sampleMasked(
  logits: ArrayLike<number>,
  allowed: (index: number) => boolean,
  temp: number,
  rng: () => number,
) {
  let best = -1,
    count = 0;
  for (let i = 0; i < logits.length; i++) {
    if (!allowed(i)) continue;
    if (!Number.isFinite(logits[i])) throw new Error('Non-finite macro policy logits');
    if (best === -1 || logits[i] > logits[best]) best = i;
    count++;
  }
  if (best === -1) throw new Error('Empty macro policy mask');
  if (temp <= 0 || count === 1) return best;
  const peak = logits[best];
  let sum = 0;
  for (let i = 0; i < logits.length; i++)
    if (allowed(i)) sum += Math.exp((logits[i] - peak) / temp);
  let draw = rng() * sum;
  for (let i = 0; i < logits.length; i++) {
    if (!allowed(i)) continue;
    best = i;
    draw -= Math.exp((logits[i] - peak) / temp);
    if (draw < 0) return i;
  }
  return best;
}

// 仅在合法项间采样：温度非正时选最高分，正温度时按温度缩放后的 softmax 抽样。
/** 按温度生成候选宏的尝试顺序，供策略按排名逐个检查是否合法。 */
export function createMacroRanking(count: number, temp: number, rng: () => number) {
  const order = Array.from({ length: count }, (_, i) => i);
  const scores = new Float64Array(count);
  const noise = new Float64Array(count);
  let logits: ArrayLike<number>;
  const compare = (a: number, b: number) => {
    if (scores[a] !== scores[b]) return scores[b] - scores[a];
    // Equal scores can also arise from overflow at very low temperatures.
    return logits[b] - logits[a] || noise[b] - noise[a] || a - b;
  };
  return (values: ArrayLike<number>) => {
    logits = values;
    for (let i = 0; i < count; i++) {
      const logit = logits[i];
      if (!Number.isFinite(logit)) throw new Error('Non-finite macro policy logits');
      if (temp > 0) {
        const u = Math.max(Number.EPSILON, Math.min(1 - Number.EPSILON, rng()));
        noise[i] = -Math.log(-Math.log(u));
        scores[i] = logit / temp + noise[i];
      } else scores[i] = logit;
    }
    return order.sort(compare);
  };
}
