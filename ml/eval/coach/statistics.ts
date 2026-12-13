// 链路五 · 定义教练指标的分子、分母和适用角色，将逐场计数转换为合并比率及分位数。
import { normalPlayMetrics, topClips } from './combat-metrics.ts';
import {
  addComboOpportunities,
  mergeComboBucketTotals,
  summarizeComboBuckets,
  type ComboBucketTotals,
} from './combo-statistics.ts';
import { evaluateScorecard } from '../scorecard.ts';
export const specs: Record<
  string,
  { den: string; scale: number; dir: string; evidence: string; num: string; normal?: boolean }
> = {};
function metric(key: string, den: string, scale = 100, dir = 'both', evidence = key, num = key) {
  specs[key] = { den, scale, dir, evidence, num };
}
for (const k of ['standoff', 'backwalk', 'flight']) metric(k, 'frames');
metric('capIdle', 'frames', 100, 'high');
metric('singles', 'combos', 100, 'high');
metric('multi', 'combos', 100, 'low', 'singles');
metric('limitCombos', 'combos', 100, 'low', 'singles');
metric('BE', 'guardSequences', 100, 'low');
metric('hjEscapes', 'hjGaps', 100, 'low');
metric('hj28', 'hjGaps', 100, 'low', 'hjEscapes');
metric('guard', 'contactsTaken', 100, 'low', 'defense', 'blocks');
metric('selfCrush', 'guardSequences', 100, 'high', 'defense');
metric('counterTaken', 'hitsTaken', 100, 'high', 'defense');
metric('okiConverted', 'oki', 100, 'low', 'oki');
metric('waste', 'spends', 100, 'high');
metric('midWhiffs', 'midStarts', 100, 'high');
metric('punishMiss', 'punishWindows', 100, 'high');
for (const k of ['gapless', 'frametrap', 'escapable', 'fake'])
  metric('gap.' + k, 'links', 100, k === 'fake' ? 'high' : 'both', 'pressure');
for (const k of ['skill54', 'cast51', 'casts511', 'all236C', 'crush22', 'clone602', 'clone605'])
  metric(k, 'frames', 1000, 'both');
metric('236BGap', '236BLinks', 100, 'high', '236B');
metric('236BGapless', '236BLinks', 100, 'low', '236B');
metric('airLinkGap', 'airLinkLinks', 100, 'high', 'airLink');
for (const k of ['3[A]', '6[A]']) {
  metric(k, 'frames', 1000);
  metric(k + 'Miss', k, 100, 'high', k);
  metric(k + 'RawHit', k, 100, 'low', k);
  for (const x of ['Instant', 'Drain']) metric(k + x, k, 100, 'both', k);
}
for (const k of ['conv22', 'route22']) metric(k, 'crush22', 100, 'low', 'crush22');
metric('damage22', 'crush22', 1, 'low', 'crush22');
metric('convertedDamage22', 'conv22', 1, 'low', 'crush22', 'damage22');
for (const id of [602, 605]) {
  const k = 'clone' + id;
  metric(k + 'Active', k, 1, 'both', k);
  metric(k + 'Net', k, 1, 'low', k);
}
for (const k of ['attackSpell', 'spell603', 'spell604'])
  for (const x of [
    'Confirm',
    'Raw',
    'Hit',
    'GroundCrush',
    'AirCrush',
    'Blocked',
    'ChipOnly',
    'EmptyBlock',
    'Whiff',
    'Crush',
    'DamageOnly',
  ])
    metric(
      k + x,
      k,
      100,
      ['Confirm', 'Hit'].includes(x)
        ? 'low'
        : ['Raw', 'Blocked', 'Whiff'].includes(x)
          ? 'high'
          : 'both',
      k,
    );
for (const cat of ['5A/2A', '66A/dash', 'air', 'guardCrush', 'punish', 'other'])
  metric('damage.' + cat, 'starter.' + cat, 1, 'low', 'singles');
for (const [key, dir, evidence, scale] of [
  ['passiveShare', 'high', 'defense'],
  ['passiveInputShare', 'high', 'defense'],
  ['offenseInitiation', 'low', 'state.neutral'],
  ['bigRecoveryPunish', 'low', 'punishMiss'],
  ['blocked623CPunish', 'low', 'punish.5/521'],
  ['multiConversion', 'low', 'singles'],
  ['comboDamage', 'low', 'singles', 1],
  ['multiDamage', 'low', 'singles', 1],
  ['freeze', 'high', 'standoff'],
  ['escape2dd', 'both', 'BE'],
  ['escape28', 'both', 'hjEscapes'],
  ['escape6D', 'both', 'defense'],
  ['loopEscape', 'low', 'defense'],
] as const)
  specs[key] = { normal: true, den: key, num: key, dir, evidence, scale: scale ?? 100 };
export function applicable(key: string, char: number) {
  return (
    char === 5 ||
    !/^(3\[A\]|6\[A\]|spell60[34]|clone|casts511|all236C|crush22|route22|conv22|damage22|convertedDamage22|236B|airLink)/.test(
      key,
    )
  );
}
export function values(side: Record<string, any>) {
  const c = { ...side.counts, frames: side.frames };
  c.contactsTaken = (c.blocks ?? 0) + (c.hitsTaken ?? 0);
  c['236BGapless'] = (c['236BLinks'] ?? 0) - (c['236BGap'] ?? 0);
  const normal: Record<string, any> = normalPlayMetrics(side);
  return Object.fromEntries(
    Object.entries(specs)
      .filter(([key]) => applicable(key, side.charId))
      .map(([key, s]) => [
        key,
        s.normal
          ? normal[key]
          : {
              n: c[s.num] ?? 0,
              d: c[s.den] ?? 0,
              value: c[s.den] ? ((c[s.num] ?? 0) * s.scale) / c[s.den] : null,
            },
      ]),
  );
}
/** Older tapes name the decision denominator policyDecisions. Keep both names in reports. */
export function profileStatistics(side: Record<string, any>, wins: number) {
  const metrics = values(side);
  const rawCounts = {
    ...side.counts,
    passiveDecisions: metrics.passiveShare.n,
    totalDecisions: metrics.passiveShare.d,
    passiveInput: metrics.passiveInputShare.n,
    freeInputFrames: metrics.passiveInputShare.d,
  };
  const { rounds, roundWins, damageDealt } = side.counts;
  const scorecard = evaluateScorecard({ wins, rounds, roundWins, damageDealt }, metrics);
  return { metrics, rawCounts, scorecard };
}

function add(target: Record<string, any>, source: Record<string, any>) {
  for (const [k, v] of Object.entries(source ?? {})) {
    if (typeof v === 'number') target[k] = (target[k] ?? 0) + v;
    else add((target[k] ??= {}), v);
  }
}
export function pool(rows: Record<string, any>[], clips = false) {
  const comboBucketTotals: ComboBucketTotals = {};
  let includesComboOpportunities = false;
  const result: Record<string, any> = {
    charId: rows[0]?.charId,
    frames: 0,
    counts: {},
    hist: {},
    punish: {},
    clusters: {},
    spellTables: {},
    clips: {},
  };
  for (const r of rows) {
    result.frames += r.frames;
    if (r.comboBucketTotals) {
      mergeComboBucketTotals(comboBucketTotals, r.comboBucketTotals);
      includesComboOpportunities = true;
    } else if (r.comboOpportunities) {
      addComboOpportunities(comboBucketTotals, r.comboOpportunities);
      includesComboOpportunities = true;
    }
    for (const k of ['counts', 'hist', 'punish', 'clusters', 'spellTables']) add(result[k], r[k]);
    // Normalize each legacy row before mixing it with newer, already pooled reports.
    if (r.counts?.totalDecisions == null && r.counts?.policyDecisions != null)
      result.counts.totalDecisions = (result.counts.totalDecisions ?? 0) + r.counts.policyDecisions;
    if (clips)
      for (const [key, list] of Object.entries<import('./combat-metrics.ts').Clip[]>(r.clips))
        for (const item of list) topClips((result.clips[key] ??= []), item);
  }
  if (includesComboOpportunities) result.comboBucketTotals = comboBucketTotals;
  return result;
}
export function comboBucketsForSide(side: Record<string, any>) {
  if (side.comboBucketTotals) return summarizeComboBuckets(side.comboBucketTotals);
  if (!side.comboOpportunities) return null;
  const totals: ComboBucketTotals = {};
  addComboOpportunities(totals, side.comboOpportunities);
  return summarizeComboBuckets(totals);
}
export function band(nums: (number | null)[]) {
  const a = nums.filter((n): n is number => Number.isFinite(n)).sort((a: number, b: any) => a - b);
  if (!a.length) return null;
  const q = (p: number) => {
    const x = (a.length - 1) * p,
      i = Math.floor(x);
    return a[i] + (a[Math.ceil(x)] - a[i]) * (x - i);
  };
  return {
    samples: a.length,
    mean: a.reduce((s: number, x: number) => s + x, 0) / a.length,
    P10: q(0.1),
    P25: q(0.25),
    P50: q(0.5),
    P75: q(0.75),
    P90: q(0.9),
  };
}
export function distribution(hist: Record<string, Record<string, number>>) {
  return Object.fromEntries(
    Object.entries(hist).map(([s, h]) => {
      const total = Object.values(h).reduce((a, b) => a + b, 0);
      return [s, Object.fromEntries(Object.entries(h).map(([id, n]) => [id, n / total]))];
    }),
  );
}
export function divergence(observed: Record<string, number>, reference: Record<string, number>) {
  const keys = [...new Set([...Object.keys(observed), ...Object.keys(reference)])];
  const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
  const n = sum(observed),
    d = sum(reference);
  if (!n || !d) return { kl: null, anomalies: [] };
  let kl = 0;
  const anomalies = [];
  for (const id of keys) {
    const p = ((observed[id] ?? 0) + 0.5) / (n + 0.5 * keys.length),
      q = ((reference[id] ?? 0) + 0.5) / (d + 0.5 * keys.length);
    kl += p * Math.log(p / q);
    const ratio = (observed[id] ?? 0) / n / ((reference[id] ?? 0) / d);
    if ((ratio >= 3 && observed[id] >= 3) || (ratio <= 0.15 && (n * (reference[id] ?? 0)) / d >= 3))
      anomalies.push({
        id,
        observed: observed[id] ?? 0,
        expected: (n * (reference[id] ?? 0)) / d,
        ratio: Number.isFinite(ratio) ? ratio : null,
        kind: ratio >= 3 ? 'overused' : 'underused',
      });
  }
  return {
    kl,
    anomalies: anomalies.sort(
      (a, b) => Math.abs(b.observed - b.expected) - Math.abs(a.observed - a.expected),
    ),
  };
}
// 合并比率先累加各场机会数；分位数使用逐场指标，两者的权重不同。
export function baseline(rows: Record<string, any>[]) {
  const total = pool(rows),
    v = rows.map(values),
    bands: Record<string, any> = {};
  for (const key of Object.keys(values(total))) bands[key] = band(v.map((x) => x[key].value));
  const actionKL: Record<string, any> = {};
  for (const [state, h] of Object.entries<Record<string, number>>(total.hist))
    actionKL[state] = band(
      rows.map((row) => {
        const ref = { ...h };
        for (const [id, n] of Object.entries<number>(row.hist[state] ?? {})) ref[id] -= n;
        return divergence(row.hist[state] ?? {}, ref).kl;
      }),
    );
  return {
    matches: rows.length,
    frames: total.frames,
    pooled: values(total),
    bands,
    counts: total.counts,
    hist: total.hist,
    distributions: distribution(total.hist),
    actionKL,
    punish: total.punish,
    clusters: total.clusters,
    spellTables: total.spellTables,
    comboBuckets: comboBucketsForSide(total),
  };
}
