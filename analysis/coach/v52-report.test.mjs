import assert from 'node:assert/strict';
import test from 'node:test';
import { extraGate, group } from './v52-report.mjs';
import { escapeObserver } from './normal-play.mjs';

test('repeat count includes successive qualifying loops in the same pressure episode', () => {
  const counts = {},
    tracker = escapeObserver(counts);
  tracker.openLoop(2);
  tracker.block(3);
  tracker.openLoop(8);
  tracker.openLoop(25);
  tracker.injured();
  tracker.block(73);
  tracker.openLoop(95);
  assert.deepEqual([counts.loopSequences, counts.loopOpportunities, counts.loopRepeats], [3, 2, 1]);
});
test('offender-side 623C, uncovered charges and raw spell whiffs use independent denominators', () => {
  const youmu = {
    charId: 5,
    frames: 1000,
    counts: { '6[A]': 3, '6[A]Uncovered': 2, '6[A]Miss': 1, spell603: 5, spell603Raw: 3 },
    hist: { neutral: { 521: 3 }, offense: { 521: 7 } },
    spellTables: { 603: { rawWhiff: 2, confirmWhiff: 1 } },
    clips: {},
  };
  const input = {
    youmu,
    opponentCounts: {
      blocked623CWindows: 4,
      blocked623CCancelled: 2,
      blocked623CCensored: 1,
      blocked623CHits: 3,
    },
    score: [1, 0],
    stop: 'match-limit',
    candidate: 'v52',
  };
  const g = group([input], null, null, false),
    m = g.metrics;
  assert.deepEqual([g.complete, g.wins, g.censored623C], [0, 0, 1]);
  assert.deepEqual(
    [m.uncancelled623C.n, m.uncancelled623C.d, m.uncancelledPerCast.d, m.punished623C.n],
    [4, 6, 10, 3],
  );
  assert.deepEqual([m['6[A]Uncovered'].n, m['6[A]Miss'].n, m['6[A]Uncovered'].d], [2, 1, 3]);
  assert.deepEqual([m.raw603Whiff.n, m.raw603Whiff.d, m.raw604Whiff.value], [2, 3, null]);
});
test('supplemental verdicts use a pooled-rate band and suppress sparse comparisons', () => {
  const band = { samples: 11, P10: 0, P25: 1, P75: 4, P90: 5 },
    h = { d: 75, value: 7, band },
    x = { d: 30, value: 7 };
  assert.equal(extraGate('uncancelled623C', x, h), 'GREEN');
  assert.equal(extraGate('uncancelled623C', { ...x, value: 8 }, h), 'RED');
  assert.equal(extraGate('uncancelled623C', { ...x, d: 29 }, h), null);
  assert.equal(extraGate('uncancelled623C', x, { ...h, d: 29 }), null);
  assert.equal(extraGate('uncancelled623C', x, { ...h, band: { ...band, samples: 9 } }), null);
});
