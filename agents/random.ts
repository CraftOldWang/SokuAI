export function makeRng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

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
