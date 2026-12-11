import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import {
  advance,
  fighting,
  loadMatchData,
  observer,
  startMatch,
} from '../pressure/pressure-engine.mjs';
import {
  defaultPool,
  loadTrainingPool,
  pack,
  poolFormat,
  top10,
} from '../pressure/training-snapshot-pool.mjs';
import { auditPath, poolPath, verifyOverlap, wireCategory } from './extract-combo-snapshots.mjs';
import { dummyWord, horizon, markdown, models, summarize, trial } from './eval-combo-benchmark.mjs';
import { humanPath, humanTable, run as human } from './eval-human-combo-bands.mjs';
import { confirmable, hitstun, special, zone } from './openings.mjs';
import { readJson, readSplit, output, sha256 } from './split.mjs';

const { Eb: context, sa: setAction } = await import('../../battle/game-rules.mjs');
const baseline = resolve(output, 'combo-benchmark-baseline');

test('250 compact training states restore in the production loader and exclude every held set, replay and digest', async () => {
  const [split, pool, loader, audit, reference] = await Promise.all([
    readSplit(),
    readJson(poolPath),
    loadTrainingPool(poolPath),
    readJson(auditPath),
    readJson(defaultPool),
  ]);
  assert.deepEqual(Object.keys(pool), Object.keys(reference));
  assert.equal(pool.format, poolFormat);
  assert.equal(pool.snapshots.length, 250);
  assert.equal(audit.snapshots.length, 250);
  assert.equal(split.sets.size, 14);
  assert.equal(split.benchmark.length, 27);
  const bytes = await readFile(poolPath);
  assert.equal(audit.bytes, bytes.length);
  assert.equal(audit.poolSha256, sha256(bytes));
  assert.deepEqual(verifyOverlap(pool.snapshots, split), { set: 0, replay: 0, sha256: 0 });
  assert.deepEqual(audit.overlap, { set: 0, replay: 0, sha256: 0 });
  // A renamed duplicate outside the held sets must still be rejected.
  const held = split.benchmark[0];
  for (const field of ['set', 'id', 'sha256']) assert.ok(split.overlaps({ [field]: held[field] }));
  const counts = {};
  for (const [i, row] of pool.snapshots.entries()) {
    assert.deepEqual(Object.keys(row), Object.keys(reference.snapshots[0]));
    const { state, key } = loader.restore(row),
      meta = audit.snapshots[i],
      q = state.players[1 - key.side];
    for (const [k, v] of Object.entries(key)) assert.equal(meta[k], v);
    assert.equal(meta.sha256, split.byId.get(key.replay).sha256);
    assert.equal(state.matchState, fighting);
    assert.ok(
      confirmable.has(meta.starter) && hitstun(q.actionId) && q.realLimit < 100 && q.hp > 2000,
    );
    assert.equal(meta.hp, q.hp);
    assert.equal(meta.limit, q.realLimit);
    assert.equal(meta.damage, state.players[key.side].comboDamage);
    assert.equal(meta.hits, state.players[key.side].comboCount);
    assert.equal(meta.zone, zone(meta.x));
    const bucket = special.has(meta.starter)
      ? 'special_starter'
      : meta.zone + '_' + (meta.air ? 'air' : 'ground');
    assert.equal(meta.bucket, bucket);
    assert.equal(key.category, wireCategory[bucket]);
    const group = (counts[key.opponent] ??= {});
    group[bucket] = (group[bucket] ?? 0) + 1;
  }
  assert.deepEqual(counts, audit.byBucket);
  assert.deepEqual([...loader.groups.keys()], top10);
  for (const char of top10)
    for (const [bucket, wire] of Object.entries(wireCategory)) {
      assert.equal(counts[char][bucket], 5);
      assert.equal(pool.counts[char][wire], 5);
    }
});

test('macro worker resets and plays one frame from the generated pool', () => {
  const config = {
    seed: 7,
    gamma: 1,
    maxFrames: 1,
    oppChars: [0],
    comboPool: poolPath,
    comboHorizon: 1,
  };
  const msg = Buffer.from(JSON.stringify({ envIndices: [0], configs: [config] }));
  const header = Buffer.alloc(5);
  header[0] = 1;
  header.writeUInt32LE(msg.length, 1);
  const result = spawnSync(
    process.execPath,
    [resolve(output, '../../ml/rl-env-worker-macro.mjs'), '1', '102'],
    { input: Buffer.concat([header, msg, Buffer.from([2, 0, 0, 3])]) },
  );
  assert.equal(result.status, 0, result.stderr.toString());
  const packetSize = 4 + 12 + (100 + 102 + 3) * 4 + 114;
  assert.equal(result.stdout.subarray(0, 4).toString(), 'MCV3');
  const [ep] = JSON.parse(result.stdout.subarray(packetSize * 2));
  assert.equal(ep.frames, 1);
  assert.equal(ep.oppCharId, 0);
  assert.ok(ep.comboEpisode && ep.snapshot && ep.opponentType === 'always-tech');
});

test('dummy techs on the first eligible tick in either direction, rolls on wakeup and guards on reset', async () => {
  const data = await loadMatchData(5, 0);
  for (const parity of [0, 1]) {
    let state = startMatch(data, 5, 7, 14, 0);
    const q = state.players[1];
    q.positionY = 120;
    setAction(context(state, data, {}), q, 71);
    q.realLimit = 40;
    q.untech = 1;
    state = advance(state, 0, dummyWord(state, 1, 1 - parity), data, {});
    assert.equal(state.players[1].untech, 0);
    assert.ok(hitstun(state.players[1].actionId));
    const next = advance(state, 0, dummyWord(state, 1, parity), data, {});
    assert.equal(next.players[1].actionId, parity ? 180 : 181);
    assert.equal(next.players[1].realLimit, 0);
    assert.ok([4, 8].includes(dummyWord(next, 1, parity)));
  }
  let state = startMatch(data, 5, 7, 14, 0);
  setAction(context(state, data, {}), state.players[1], 98);
  for (let t = 0; t < horizon && hitstun(state.players[1].actionId); t++) {
    state = advance(state, 0, dummyWord(state, 1, t), data, {});
  }
  assert.ok([197, 198].includes(state.players[1].actionId));
});

test('a real Youmu hit crosses 100 and blocks directional air tech through knockdown', async () => {
  const data = await loadMatchData(5, 0);
  let state = startMatch(data, 5, 7, 14, 0);
  const [p, q] = state.players;
  p.positionX = 500;
  q.positionX = 560;
  setAction(context(state, data, {}), p, 302);
  setAction(context(state, data, {}), q, 53);
  q.realLimit = 99;
  let reached = false,
    airborne = false;
  for (let t = 0; t < horizon; t++) {
    state = advance(state, 0, dummyWord(state, 1, t), data, {});
    const victim = state.players[1];
    reached ||= victim.realLimit >= 100;
    airborne ||= reached && victim.positionY > 0;
    assert.ok(![180, 181].includes(victim.actionId));
    if (reached && !hitstun(victim.actionId)) break;
  }
  assert.ok(reached && airborne);
  assert.ok([197, 198, 199].includes(state.players[1].actionId));
});

test('a lethal follow-up below 100 credits success and keeps the opening damage', async () => {
  const { loadModel } = await import('../../ml/policy-runtime.mjs');
  const data = await loadMatchData(5, 0),
    state = startMatch(data, 5, 7, 14, 0);
  const [p, q] = state.players;
  p.positionX = 500;
  q.positionX = 560;
  setAction(context(state, data, {}), p, 302);
  setAction(context(state, data, {}), q, 53);
  q.hp = 1;
  const key = { side: 0, round: state.currentRound };
  const meta = { zone: 'mid', damage: 200, hits: 1, limit: 0, finisher: 300 };
  const policy = await loadModel(resolve(output, '../ml-models', models[0] + '.json'));
  const r = trial({ record: pack(key, state), key, meta, history: observer(data) }, policy, data);
  assert.equal(r.outcome, 'ko');
  assert.ok(r.limit < 100 && r.damage > 200 && r.hits > 1);
  const s = summarize([r]);
  assert.deepEqual([s.successRate, s.koRate, s.dropRate, s.limitRate], [1, 1, 0, 0]);
});

test('eligible human replays reproduce the reference bands after conservative size exclusions', async () => {
  const expected = await readJson(humanPath + '.json');
  const current = await human({ save: false });
  assert.deepEqual(
    current.bands.filter((row) => row.elo !== 2000),
    expected.bands.filter((row) => row.elo !== 2000),
  );
  assert.deepEqual(current.starters, expected.starters);
  const affected = current.bands.find((row) => row.elo === 2000);
  assert.deepEqual(
    [affected.replays, affected.excluded, affected.all.n, affected.confirmable.n],
    [39, 1, 839, 636],
  );
  assert.deepEqual(
    expected.bands.map((b) => b.elo),
    [1800, 2000, 2300, 2500],
  );
  for (const b of expected.bands) {
    assert.equal(b.replays, 40);
    assert.ok(b.perspectives >= 40 && b.confirmable.n < b.all.n);
    for (const s of [b.all, b.confirmable]) {
      assert.equal(s.n, s.corner.n + s.mid.n);
      assert.ok(
        Math.abs(s.n * s.limitRate - s.corner.n * s.corner.limitRate - s.mid.n * s.mid.limitRate) <
          1e-8,
      );
    }
  }
  for (const k of ['all', 'confirmable']) {
    const rows = expected.starters.filter((s) => k === 'all' || confirmable.has(s.id));
    assert.equal(
      rows.reduce((n, s) => n + s.n, 0),
      expected.bands.at(-1)[k].n,
    );
  }
  assert.equal(await readFile(humanPath + '.md', 'utf8'), humanTable(expected) + '\n');
});

test('the five greedy policies have a balanced pinned benchmark and matching published tables', async () => {
  const actual = await readJson(baseline + '.json');
  assert.deepEqual(
    actual.models.map((m) => m.model),
    models,
  );
  const pins = new Map(actual.heldReplays.map((r) => [r.id, r]));
  assert.equal(pins.size, 27);
  assert.equal(actual.heldSets.length, 14);
  assert.deepEqual(actual.humanBands, await readJson(humanPath + '.json'));
  for (const s of actual.snapshots) {
    const pin = pins.get(s.replay);
    assert.ok(pin && pin.set === s.set && pin.sha256 === s.sha256);
    assert.ok(confirmable.has(s.starter) && s.limit < 100 && s.hp > 2000);
  }
  for (const char of top10)
    for (const zone of ['mid', 'corner'])
      assert.equal(
        actual.snapshots.filter((s) => s.opponent === char && s.zone === zone).length,
        3,
      );
  for (const m of actual.models) {
    assert.equal(m.runs.length, 60);
    assert.deepEqual(summarize(m.runs), m.summary);
    assert.ok(m.summary.attacks > 0, 'Macro executor must observe distinct live frames');
    for (const [i, r] of m.runs.entries()) {
      assert.ok(r.frames > 0 && r.frames <= horizon && r.hits >= actual.snapshots[i].hits);
      assert.equal(r.limit >= 100, r.outcome === 'limit');
      if (r.outcome === 'drop') assert.notEqual(r.escapeAction, null);
    }
    const s = m.summary;
    assert.ok(Math.abs(s.successRate - s.limitRate - s.koRate) < 1e-9);
    assert.ok(Math.abs((s.successRate + s.dropRate) * s.n + s.timeouts + s.roundEnds - s.n) < 1e-9);
  }
  assert.equal(await readFile(baseline + '.md', 'utf8'), markdown(actual));
});
