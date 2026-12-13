import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateScorecard } from '../../ml/eval/scorecard.ts';
import { baseline, pool, profileStatistics } from '../../ml/eval/coach/statistics.ts';
import { diagnose } from '../../ml/eval/coach/ai-coach-audit.ts';
import { normalPlayMetrics } from '../../ml/eval/coach/normal-play.ts';

const totals = { wins: 2, rounds: 10, roundWins: 1, damageDealt: 45000 };
const counts = {
  ...totals,
  neutralExchanges: 10,
  initiations: 3,
  normalCombos: 20,
  normalMulti: 9,
  midStarts: 5,
  midWhiffs: 2,
  passiveInput: 13,
  freeInputFrames: 20,
};

test('v2 uses identical frame inputs at different policy decision cadences', () => {
  const side = { counts, charId: 5, frames: 20 };
  const frequent = normalPlayMetrics(side, [18, 2]);
  const sparse = normalPlayMetrics(side, [1, 4]);
  assert.equal(frequent.passiveShare.value, 90);
  assert.equal(sparse.passiveShare.value, 20);
  const a = evaluateScorecard(totals, frequent);
  assert.deepEqual(a, evaluateScorecard(totals, sparse));
  assert.equal(a.gateVersion, 2);
  assert.deepEqual(a.gates.passiveInputShare, {
    numerator: 13,
    denominator: 20,
    actual: 65,
    operator: '≤',
    threshold: 65,
    passed: true,
  });
  assert.ok(!('passiveShare' in a.gates));
  const large = evaluateScorecard(totals, {
    passiveInputShare: { n: 5_200_000_000_000_001, d: 8_000_000_000_000_001 },
  });
  assert.equal(large.gates.passiveInputShare.passed, false);
});

test('coach keeps both passive measures and compares exact pooled counts before rounding', () => {
  const side = {
    charId: 5,
    frames: 20,
    counts: { ...counts, passiveDecisions: 8, policyDecisions: 9 },
  };
  const profile = profileStatistics(side, 2);
  assert.equal(profile.scorecard.result, 'PASS');
  assert.equal(profile.scorecard.met, 7);
  assert.equal(profile.rawCounts.totalDecisions, 9);
  assert.equal(profile.rawCounts.passiveDecisions, 8);
  assert.equal(profile.rawCounts.passiveInput, 13);
  assert.equal(profile.rawCounts.freeInputFrames, 20);
  assert.equal(profile.metrics.passiveShare.value, 800 / 9);
  assert.equal(profile.metrics.passiveInputShare.value, 65);
  const more = { frames: 100000, counts: { passiveInput: 65001, freeInputFrames: 100000 } };
  const { scorecard } = profileStatistics(pool([side, more]), 2);
  assert.equal(scorecard.gates.passiveInputShare.actual?.toFixed(2), '65.00');
  assert.equal(scorecard.gates.passiveInputShare.passed, false);
  assert.equal(scorecard.result, 'FAIL');
  assert.equal(scorecard.met, 6);
});

test('no free input frames leaves the passive gate unavailable even with decision counts', () => {
  const side = {
    charId: 5,
    frames: 20,
    counts: {
      ...counts,
      passiveInput: 0,
      freeInputFrames: 0,
      passiveDecisions: 1,
      totalDecisions: 20,
    },
  };
  const { scorecard, metrics } = profileStatistics(side, 2);
  assert.equal(metrics.passiveShare.value, 5);
  assert.equal(metrics.passiveInputShare.value, null);
  assert.equal(scorecard.gates.passiveInputShare.actual, null);
  assert.equal(scorecard.gates.passiveInputShare.passed, null);
  assert.equal(scorecard.result, 'PENDING');
});

test('nested pools mix old and new decision counts exactly once', () => {
  const rows = [
    { frames: 20, counts: { passiveDecisions: 4, policyDecisions: 10 } },
    { frames: 30, counts: { passiveDecisions: 7, policyDecisions: 20, totalDecisions: 20 } },
  ];
  const { metrics } = profileStatistics(pool([pool(rows), rows[0]]), 0);
  assert.deepEqual(metrics.passiveShare, { n: 15, d: 40, value: 37.5 });
});

test('policy cadence cannot change the coach verdict on either character perspective', () => {
  for (const charId of [5, 6]) {
    const side = pool([{ charId, frames: 100, counts: { ...counts, policyDecisions: 100 } }]);
    const human = baseline([side, side, side]);
    const report = (passiveDecisions: number) =>
      diagnose(
        'model',
        {
          side: { ...side, counts: { ...side.counts, passiveDecisions } },
          wins: 2,
          matches: 4,
        },
        human,
        undefined,
      );
    const frequent = report(95);
    const sparse = report(10);
    assert.notEqual(frequent.metrics.passiveShare.value, sparse.metrics.passiveShare.value);
    assert.deepEqual(frequent.scorecard, sparse.scorecard);
    assert.deepEqual(frequent.findings, sparse.findings);
  }
});
