import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  eligibleSides,
  jumpAction,
  jumpFrame,
  jumpSource,
  summarizeJ6A,
  scoreWindow,
  summary,
  loadHumanBands,
  humanTable,
} from './eval-human-elo-bands.mjs';
import { markdown } from './eval-pressure-benchmark.mjs';

test('mirror eligibility follows individual ratings', () => {
  const sides = (ratings) =>
    eligibleSides({ characters: [5, 5], ratings }, { rmin: 1700, rmax: 1900 });
  assert.deepEqual(sides([1750, 1950]), [0]);
  assert.deepEqual(sides([1680, 1723]), [1]);
  assert.deepEqual(sides([1750, 1800]), [0, 1]);
});

test('low j.6A uses the pre-transition height and preserves takeoff through grounded startup', () => {
  const track = { round: null, takeoff: null, starts: [], frameStarts: [] };
  const actor = (actionId, positionY = 0, speedY = 0) => ({
    actionId,
    positionY,
    speedY,
    sequenceId: 0,
  });
  jumpAction(track, actor(412), 209, 100, 0);
  jumpFrame(track, actor(209), 100);
  jumpFrame(track, actor(209, 17.5, 17.5), 105);
  jumpAction(track, actor(209, 17.5, 17.5), 307, 106, 0);
  jumpFrame(track, actor(307, 34.2), 106);
  const [start] = track.starts;
  assert.equal(start.y, 17.5);
  assert.equal(start.postY, 34.2);
  assert.deepEqual(start.takeoff, {
    id: 209,
    from: 412,
    source: 'bulletCancelHJ',
    offset: 6,
    airborneOffset: 1,
    path: [],
  });
  jumpAction(track, actor(307, 34.2), 10, 115, 0);
  jumpAction(track, actor(10, 3), 307, 116, 0);
  assert.equal(track.starts[1].takeoff, null);
  assert.deepEqual(
    [7, 208, 212, 27, 28, 29].map((id) => jumpSource(id, 0)),
    ['normalJump', 'regularHJ', 'regularHJ', null, null, null],
  );
  assert.equal(jumpSource(209, 560), 'skillCancelHJ');
});

test('strict and practical bands count direct rising attacks from in-band Youmu', () => {
  const start = (y, vy, source = 'normalJump', path = [], inBand = true) => ({
    y,
    vy,
    inBand,
    takeoff: { source, path, offset: 12, airborneOffset: 5 },
  });
  const stats = summarizeJ6A(
    [
      start(40, 1),
      start(80, 1, 'regularHJ'),
      start(81, 1),
      start(30, -1),
      start(10, 1, 'bulletCancelHJ', [{ id: 9 }]),
      start(10, 1, 'regularHJ', [{ id: 202 }]),
      start(15, 1, 'regularHJ', [], false),
    ],
    100,
    40,
  );
  assert.deepEqual(stats.ultraLow.bySource, {
    normalJump: 1,
    regularHJ: 0,
    bulletCancelHJ: 1,
    skillCancelHJ: 0,
  });
  assert.deepEqual(stats.practical.bySource, {
    normalJump: 1,
    regularHJ: 1,
    bulletCancelHJ: 1,
    skillCancelHJ: 0,
  });
  assert.equal(stats.practical.per100Pressure, 3);
  assert.equal(stats.audit.totalStarts, 7);
  assert.equal(stats.audit.inBandStarts, 6);
});

test('follow-ups require a new move, whiffs allow late contact, and stuffing is strict', () => {
  const a = {
    actions: [
      { f: 120, id: 302 },
      { f: 145, id: 304 },
      { f: 146, id: 560 },
    ],
    events: [{ f: 175, kind: 'comboHit', start: 99 }],
    contacts: [{ f: 190, start: 145 }],
  };
  const d = {
    events: [
      { f: 175, kind: 'comboHit' },
      { f: 190, kind: 'spiritBlocked', amount: 100 },
    ],
  };
  const t = scoreWindow(a, d, 100, { hp: 500, spirit: 300 }, { hp: 450, spirit: 200 }, 175);
  assert.deepEqual([t.confirmHit, t.confirmBlock, t.confirm, t.used22B], [false, true, true, true]);
  assert.deepEqual([t.hit, t.caught, t.stuffed, t.whiffs, t.attempts], [true, true, false, 1, 2]);
  assert.deepEqual([t.spiritDamage, t.spiritDelta, t.hpDelta], [100, -100, -50]);
});

test('optional human bands load and render beneath the AI table', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'human-bands-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'bands.json');
  const empty = summary([]);
  const fixture = {
    protocol: 'AI: 80 snapshots. Human: real-match 90-frame windows, 40 replays per tier.',
    bands: [1800, 2000, 2300, 2500].map((elo) => ({
      elo,
      replays: 40,
      perspectives: 40,
      pressure: { ...empty, mid: 0, corner: 0, meanDistinctPerReplay: 0 },
      wrong: empty,
      wrongAll: empty,
      busy: { ...empty, wastedSpirit: 0 },
      tk: { count: 0, per100Pressure: null, perReplay: 0 },
    })),
  };
  const ai = { protocol: 'AI trials', models: [], executor: [] };
  assert.doesNotMatch(markdown(ai), /Human Elo/);
  assert.equal(await loadHumanBands(null), null);
  await assert.rejects(loadHumanBands(path), { code: 'ENOENT' });
  await writeFile(path, JSON.stringify(fixture));
  const loaded = await loadHumanBands(path);
  assert.deepEqual(loaded, fixture);
  const md = markdown({ ...ai, humanBands: loaded });
  assert.ok(
    md.includes(humanTable(loaded)) && md.indexOf('Human Elo') > md.indexOf('Pressure trials'),
  );
  assert.match(md, /Human 1800 \| Human 2000 \| Human 2300 \| Human 2500/);
  assert.match(md, /Escape catch rate \| — \| — \| — \| —/);
  for (const band of loaded.bands) band.tk = summarizeJ6A([], 0, 40);
  const audited = markdown({ ...ai, humanBands: loaded });
  assert.match(audited, /Bullet-cancel high jump → rising j\.6A/);
  assert.match(audited, /j\.6A height bin 40–80/);
});
