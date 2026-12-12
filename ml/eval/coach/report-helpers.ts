import assert from 'node:assert/strict';
import { diagnose, severity } from './ai-coach-audit.ts';
import { pool, values } from './statistics.ts';

const sum = (rows: Record<string, any>[], fn: (...args: any[]) => any) =>
  rows.reduce((n: any, r) => n + (fn(r) ?? 0), 0);
const rate = (n: number, d: any, scale = 100) => ({ n, d, value: d ? (n * scale) / d : null });

export function group(rows: Record<string, any>[], pro: any, previous: any, withCoach = true) {
  const side = pool(
      rows.map((r) => r.youmu),
      true,
    ),
    metrics = values(side),
    c = side.counts;
  const opp = (key: string) => sum(rows, (r) => r.opponentCounts[key]);
  const n = (k: any) => c[k] ?? 0;
  const starts = Object.values<Record<string, number>>(side.hist).reduce(
    (s, h) => s + (h[521] ?? 0),
    0,
  );
  const dp = opp('blocked623CWindows'),
    cancel = opp('blocked623CCancelled');
  const x = {
    uncancelled623C: rate(dp, dp + cancel),
    uncancelledPerCast: rate(dp, starts),
    punished623C: rate(opp('blocked623CHits'), dp),
    uncancelled623CFrames: rate(dp, side.frames, 1000),
    raw603Whiff: rate(side.spellTables[603]?.rawWhiff ?? 0, n('spell603Raw')),
    raw604Whiff: rate(side.spellTables[604]?.rawWhiff ?? 0, n('spell604Raw')),
    '3[A]Uncovered': rate(n('3[A]Uncovered'), n('3[A]')),
    '6[A]Uncovered': rate(n('6[A]Uncovered'), n('6[A]')),
    loopStarts: rate(opp('loopSequences'), side.frames, 1000),
    loopRepeats: rate(opp('loopRepeats'), opp('loopSequences')),
    loopEscapedByFoe: rate(opp('loopEscaped'), opp('loopOpportunities')),
    allLoopAttempts: rate(n('sequence2A5A22B'), side.frames, 1000),
    consecutiveLoops: rate(n('consecutive2A5A22B'), n('sequence2A5A22B')),
    selected54: rate(
      sum(rows, (r) => r.macros?.[54]),
      n('policyDecisions'),
    ),
  };
  assert.equal(opp('loopSequences'), opp('loopOpportunities') + opp('loopRepeats'));
  const complete = rows.filter((r) => r.stop === 'match-complete');
  const g = { side, matches: rows.length, wins: complete.filter((r) => r.score[0] === 2).length };
  const profile = withCoach ? diagnose(rows[0].candidate, g, pro, previous) : null;
  const foe = {
    initiative: rate(opp('initiations'), opp('neutralExchanges')),
    recoveryPunish: rate(opp('bigRecoveryHits'), opp('bigRecoveryWindows')),
    escape2dd: rate(opp('escape2ddSuccess'), opp('escape2ddEligible')),
    escape28: rate(opp('escape28Success'), opp('escape28Eligible')),
    multihitConversion: rate(opp('normalMulti'), opp('normalCombos')),
  };
  return {
    scheduled: rows.length,
    complete: complete.length,
    wins: g.wins,
    rounds: [sum(rows, (r) => r.score[0]), sum(rows, (r) => r.score[1])],
    frames: side.frames,
    censored623C: opp('blocked623CCensored'),
    metrics: { ...metrics, ...x },
    foe,
    profile,
  };
}

const directions: Record<string, string> = {
  uncancelled623C: 'high',
  uncancelledPerCast: 'high',
  uncancelled623CFrames: 'high',
  punished623C: 'high',
  raw603Whiff: 'high',
  raw604Whiff: 'high',
  '3[A]Uncovered': 'high',
  '6[A]Uncovered': 'high',
  loopStarts: 'both',
  allLoopAttempts: 'both',
  consecutiveLoops: 'high',
  loopRepeats: 'high',
  loopEscapedByFoe: 'high',
  escape2dd: 'both',
  escape28: 'both',
};
export function extraGate(key: string, x: Record<string, any>, h: Record<string, any>) {
  // 仅在双方机会数及人类分布的样本数均足够时，才据此指标给出判断。
  if (x.d < 30 || h.d < 30 || !h.band || h.band.samples < 10) return null;
  if (
    ['uncancelled623CFrames', 'allLoopAttempts', 'loopStarts'].includes(key) &&
    (h.n < 5 || (x.d * h.n) / h.d < 5)
  )
    return null;
  const band = {
    ...h.band,
    P10: Math.min(h.band.P10, h.value),
    P25: Math.min(h.band.P25, h.value),
    P75: Math.max(h.band.P75, h.value),
    P90: Math.max(h.band.P90, h.value),
  };
  return severity(x.value, band, directions[key]);
}
