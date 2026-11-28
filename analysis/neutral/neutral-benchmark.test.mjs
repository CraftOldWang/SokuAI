import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { counts, scoreRound, summarize } from './eval-neutral-benchmark.mjs';

function risk(ids, hits) {
  const t = counts();
  scoreRound(t, {
    starts: ids.map(([f, id]) => ({ f, id, neutral: false })),
    hits: hits.map((f) => ({ f })),
    contacts: [],
    guardExits: [],
  });
  return t;
}
test('all B starts include point blank recovery and direct HJ/jump cancels, through frame 35 inclusive', () => {
  for (const id of [400, 401, 402, 404, 406]) {
    assert.equal(risk([[10, id]], [13, 17]).bHit, 1);
    for (const startup of [6, 8, 208, 209, 212]) {
      const t = risk(
        [
          [10, id],
          [21, startup],
          [28, 9],
        ],
        [45],
      );
      assert.deepEqual([t.shotsB, t.bHit, t.cancelB, t.cancelHit, t.midB], [1, 1, 1, 1, 0]);
    }
    assert.equal(
      risk(
        [
          [10, id],
          [21, 208],
        ],
        [46],
      ).cancelHit,
      0,
    );
    assert.equal(
      risk(
        [
          [10, id],
          [17, 0],
          [21, 208],
        ],
        [24],
      ).cancelB,
      0,
    );
  }
});
test('published schema pools raw events and represents empty denominators', async () => {
  const empty = summarize('empty', []);
  assert.equal(empty.metrics.bShotPunishedRate, null);
  const root = new URL('../../output/analysis/', import.meta.url);
  for (const [name, n] of [
    ['human-elo-neutral-bands', 4],
    ['neutral-benchmark-baseline', 10],
  ]) {
    const r = JSON.parse(await readFile(new URL(name + '.json', root)));
    assert.equal(r.schema, 'neutral-benchmark-v1');
    assert.equal(r.groups.length, n);
    assert.deepEqual(
      r.bands.map((b) => b.elo),
      [1800, 2000, 2300, 2500],
    );
    assert.deepEqual(
      Object.keys(r.fields).sort(),
      [
        'flightShare',
        'approachPer1k',
        'approachIntercepted',
        'cleanHit',
        'guard',
        'bPer1k',
        'cPer1k',
        'bShotPunishedRate',
        'bCancelHjPunishedRate',
        'cShotPunishedRate',
        'bulletCoverEntry',
        'entryDirectHit',
        'entrySafeBlockstring',
        'entrySingleGuard',
        'meleeWhiff',
        'meleeIntercepted',
      ].sort(),
    );
    assert.equal(r.rows.length, 160 + n - 4);
    for (const g of r.groups) {
      assert.deepEqual(
        g,
        summarize(
          g.label,
          r.rows.filter((row) => row.label === g.label),
        ),
      );
      assert.ok(g.counts.shotsB > 0 && g.counts.entry > 0 && g.counts.approach > 0);
      assert.equal(g.counts.entry, g.counts.direct + g.counts.string + g.counts.single);
      assert.equal(g.counts.attempt, g.counts.entry + g.counts.stuffed + g.counts.whiff);
      for (const [k, v] of Object.entries(g.metrics))
        assert.ok(v === null || (v >= 0 && (k.endsWith('Per1k') || v <= 100)));
    }
  }
});
