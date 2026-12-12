/**
 * 【ml/reporting/ 报表层】检查奖励报表中的总数与分项是否一致。
 * 组合奖励汇总时调用，让训练记录和分项明细可以相互核对。
 */

/** 要求分项和与总奖励的绝对差不超过 1e-9，超差或差值为 NaN 时抛错。 */
export function assertRewardAccounting(terms: Readonly<Record<string, number>>, total: number) {
  const sum = Object.values(terms).reduce((acc, x) => acc + x, 0);
  if (!(Math.abs(sum - total) <= 1e-9))
    throw Error(`Reward accounting mismatch: ${sum} vs ${total}`);
}
