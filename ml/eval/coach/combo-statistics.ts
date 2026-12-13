import { COMBO_BUCKETS, type ComboBucket, type ComboOpportunity } from './combo-opportunities.ts';

const RATE_KEYS = [
  'limit100Rate',
  'forcedKnockdownRate',
  'observedKnockdownRate',
  'oneHitRate',
  'dropRate',
] as const;
const COMBO_METRIC_KEYS = [...RATE_KEYS, 'meanDamage', 'meanHits'] as const;
type RateKey = (typeof RATE_KEYS)[number];
type ComboMetricKey = (typeof COMBO_METRIC_KEYS)[number];
type ComboMetricValues = Record<ComboMetricKey, number | null>;

export interface ComboBucketStats extends ComboMetricValues {
  n: number;
  censored: number;
  rateIntervals95: Record<RateKey, [number, number]> | null;
}

export type ComboBuckets = Record<ComboBucket, ComboBucketStats | null>;
type Totals = Record<ComboMetricKey | 'n' | 'censored', number>;
export type ComboBucketTotals = Partial<Record<ComboBucket, Totals>>;

function emptyTotals(): Totals {
  return {
    n: 0,
    censored: 0,
    limit100Rate: 0,
    forcedKnockdownRate: 0,
    observedKnockdownRate: 0,
    oneHitRate: 0,
    dropRate: 0,
    meanDamage: 0,
    meanHits: 0,
  };
}

export function addComboOpportunities(
  target: ComboBucketTotals,
  opportunities: readonly ComboOpportunity[],
): void {
  for (const row of opportunities) {
    const total = (target[row.bucket] ??= emptyTotals());
    if (row.censored) {
      total.censored++;
      continue;
    }
    const limit100 = row.maxLimit >= 100;
    const forcedKnockdown = row.observedKnockdown && row.legalAirTechFrames === 0;
    total.n++;
    total.limit100Rate += Number(limit100);
    total.forcedKnockdownRate += Number(forcedKnockdown);
    total.observedKnockdownRate += Number(row.observedKnockdown);
    total.oneHitRate += Number(row.hits === 1);
    total.dropRate += Number(!limit100 && !forcedKnockdown && !row.ko);
    total.meanDamage += row.damage;
    total.meanHits += row.hits;
  }
}

export function mergeComboBucketTotals(target: ComboBucketTotals, source: ComboBucketTotals): void {
  for (const key of COMBO_BUCKETS) {
    const row = source[key];
    if (!row) continue;
    const total = (target[key] ??= emptyTotals());
    total.n += row.n;
    total.censored += row.censored;
    for (const metric of COMBO_METRIC_KEYS) total[metric] += row[metric];
  }
}

function wilson95(successes: number, n: number): [number, number] {
  const p = successes / n;
  const z = 1.959963984540054;
  const denominator = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denominator;
  const radius = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denominator;
  return [successes === 0 ? 0 : center - radius, successes === n ? 1 : center + radius];
}

function mapMetrics(get: (key: ComboMetricKey) => number | null): ComboMetricValues {
  return Object.fromEntries(COMBO_METRIC_KEYS.map((key) => [key, get(key)])) as ComboMetricValues;
}

export function summarizeComboBuckets(totals: ComboBucketTotals): ComboBuckets {
  return Object.fromEntries(
    COMBO_BUCKETS.map((key) => {
      const total = totals[key];
      if (!total) return [key, null];
      return [
        key,
        {
          n: total.n,
          censored: total.censored,
          ...mapMetrics((metric) => (total.n ? total[metric] / total.n : null)),
          rateIntervals95: total.n
            ? (Object.fromEntries(
                RATE_KEYS.map((metric) => [metric, wilson95(total[metric], total.n)]),
              ) as ComboBucketStats['rateIntervals95'])
            : null,
        },
      ];
    }),
  ) as ComboBuckets;
}

function difference(ai: ComboMetricValues, human: ComboMetricValues): ComboMetricValues {
  return mapMetrics((key) => {
    const a = ai[key],
      h = human[key];
    return a === null || h === null ? null : a - h;
  });
}

export function compareComboBuckets(ai: ComboBuckets, human: ComboBuckets) {
  const weights = emptyTotals();
  const aiWeighted = emptyTotals();
  const humanWeighted = emptyTotals();
  let aiBuckets = 0,
    humanBuckets = 0,
    sharedBuckets = 0,
    aiN = 0,
    humanN = 0,
    sharedHumanN = 0,
    aiCensored = 0,
    humanCensored = 0;
  const buckets = Object.fromEntries(
    COMBO_BUCKETS.map((key) => {
      const a = ai[key] ?? null;
      const h = human[key] ?? null;
      aiN += a?.n ?? 0;
      humanN += h?.n ?? 0;
      aiCensored += a?.censored ?? 0;
      humanCensored += h?.censored ?? 0;
      aiBuckets += Number(Boolean(a?.n));
      humanBuckets += Number(Boolean(h?.n));
      if (a?.n && h?.n) {
        sharedBuckets++;
        sharedHumanN += h.n;
        for (const metric of COMBO_METRIC_KEYS) {
          const aiValue = a[metric];
          const humanValue = h[metric];
          if (aiValue === null || humanValue === null) continue;
          weights[metric] += h.n;
          aiWeighted[metric] += aiValue * h.n;
          humanWeighted[metric] += humanValue * h.n;
        }
      }
      return [
        key,
        a || h ? { ai: a, human: h, delta: a?.n && h?.n ? difference(a, h) : null } : null,
      ];
    }),
  );
  // Use human opportunity counts on the same covered buckets for both sides.
  const weighted = (totals: Totals) =>
    mapMetrics((key) => (weights[key] ? totals[key] / weights[key] : null));
  const a = weighted(aiWeighted),
    h = weighted(humanWeighted);
  return {
    buckets,
    composite: { ai: a, human: h, delta: difference(a, h) },
    coverage: {
      aiBuckets,
      humanBuckets,
      sharedBuckets,
      totalBuckets: COMBO_BUCKETS.length,
      aiN,
      humanN,
      sharedHumanN,
      aiCensored,
      humanCensored,
      humanWeightCovered: humanN ? sharedHumanN / humanN : null,
    },
  };
}
