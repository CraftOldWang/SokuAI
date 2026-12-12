export function assertRewardAccounting(terms: Readonly<Record<string, number>>, total: number) {
  const sum = Object.values(terms).reduce((acc, x) => acc + x, 0);
  if (!(Math.abs(sum - total) <= 1e-9))
    throw Error(`Reward accounting mismatch: ${sum} vs ${total}`);
}
