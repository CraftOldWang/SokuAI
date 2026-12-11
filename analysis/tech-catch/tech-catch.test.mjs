import assert from 'node:assert/strict';
import test from 'node:test';
import { resolve } from 'node:path';
import { fighting, guard, loadMatchData } from '../pressure/pressure-engine.mjs';
import { defaultPool, loadTrainingPool, top10 } from '../pressure/training-snapshot-pool.mjs';
import { output, readJson, readSplit } from '../combo/split.mjs';
import { verifyOverlap } from '../combo/extract-combo-snapshots.mjs';
import { poolPath, whiffRecovery, canPunish } from './extract-specialist-snapshots.mjs';
import { summarize, techObserver } from './windows.mjs';
import { humanPath } from './eval-human-tech-bands.mjs';
import { trial } from './eval-tech-benchmark.mjs';
import { responses, replaySpecialistProfiles, techCandidate } from '../../ml/specialist-drill.mjs';

test('240 compact states restore, meet the predicates and exclude held sets, IDs and replay bytes', async () => {
  const [split, raw, ref, loader, data] = await Promise.all([
    readSplit(),
    readJson(poolPath),
    readJson(defaultPool),
    loadTrainingPool(poolPath, { specialist: true }),
    loadMatchData(top10),
  ]);
  assert.deepEqual(Object.keys(raw), Object.keys(ref));
  assert.equal(raw.snapshots.length, 240);
  assert.equal(split.train.length, 1472);
  assert.deepEqual(verifyOverlap(raw.snapshots, split), { set: 0, replay: 0, sha256: 0 });
  const h = split.benchmark[0];
  for (const k of ['set', 'id', 'sha256']) assert.ok(split.overlaps({ [k]: h[k] }), k);
  for (const id of top10) {
    const group = loader.groups.get(id);
    for (const k of Object.keys(replaySpecialistProfiles))
      assert.equal(group.filter((r) => r.category === k).length, 8);
    for (const row of group) {
      assert.deepEqual(Object.keys(row), Object.keys(ref.snapshots[0]));
      const { state, key } = loader.restore(row),
        q = state.players[1 - key.side];
      assert.equal(state.matchState, fighting);
      if (key.category === 'guard_crush')
        assert.ok(guard(q.actionId) && q.actionId !== 158 && q.spirit <= 450);
      if (key.category === 'tech_catch') assert.ok(techCandidate(q));
      if (key.category === 'whiff_punish')
        assert.ok(whiffRecovery(state, key.side, data) && canPunish(state, key.side, data));
    }
  }
  await assert.rejects(loadTrainingPool(poolPath), /category|descriptor/);
});

test('audit windows exclude pre-tech damage, include frame 45 and attribute projectile hits by origin', () => {
  const obs = techObserver([0]),
    state = {
      frame: 0,
      currentRound: 1,
      matchState: fighting,
      players: [{ id: 0 }, { id: 1, actionId: 71, positionY: 110, realLimit: 40 }],
    };
  const q = state.players[1],
    ctx = { state };
  const shot = { owner: 1, handle: 11 },
    old = { owner: 1, handle: 12 };
  obs.setState(state);
  obs.tap.spawn(ctx, old, q);
  obs.stats.event({ kind: 'comboHit', side: 0, amount: 900 });
  obs.tap.action(ctx, q, 181);
  obs.finalizeFrame(state);
  for (let i = 1; i <= 46; i++) {
    state.frame = i;
    obs.setState(state);
    if (i === 1) {
      obs.stats.event({ kind: 'comboHit', side: 1, amount: 100, object: old });
      assert.equal(obs.rows[0].stuffed, false);
      obs.tap.action(ctx, q, 404);
      obs.tap.spawn(ctx, shot, q);
      obs.stats.event({ kind: 'comboHit', side: 1, amount: 100, object: shot });
    }
    if (i >= 45) {
      obs.stats.event({ kind: 'counterHit', side: 0 });
      obs.stats.event({ kind: 'comboHit', side: 0, amount: 150 });
    }
    obs.finalizeFrame(state);
  }
  const [r] = obs.rows;
  assert.equal(r.damage, 150);
  assert.equal(r.frames, 45);
  assert.ok(r.hit && r.counter && r.stuffed && r.gotHit);
  assert.equal(r.behavior, 'airBulletSkill');
});

test('held benchmark has balanced scripts and the cold drill is deterministic on eligible playback', async () => {
  const [split, report, human, data] = await Promise.all([
    readSplit(),
    readJson(resolve(output, 'tech-catch-benchmark-baseline.json')),
    readJson(humanPath + '.json'),
    loadMatchData(top10),
  ]);
  assert.deepEqual(report.humanBands, human);
  assert.deepEqual(
    report.heldReplays,
    split.benchmark.map(({ id, set, sha256 }) => ({ id, set, sha256 })),
  );
  assert.deepEqual(new Set(report.heldSets), split.sets);
  for (const b of human.bands) {
    assert.equal(b.replays, 40);
    assert.equal(b.excluded, 0);
    const rows = human.events.filter((r) => r.elo === b.elo);
    assert.deepEqual(b, { elo: b.elo, replays: 40, excluded: 0, ...summarize(rows) });
    assert.ok(
      rows.every((r) => [180, 181].includes(r.tech) && r.limitBefore < 100 && r.frames <= 45),
    );
  }
  for (const id of top10) assert.equal(report.snapshots.filter((s) => s.opponent === id).length, 4);
  for (const s of report.snapshots) {
    assert.ok(split.benchmark.some((r) => r.id === s.replay && r.set === s.set));
    assert.ok(s.y > 0 && s.untech <= 8 && s.realLimit < 100 && s.action >= 50 && s.action < 143);
  }
  for (const m of report.models) {
    assert.equal(m.runs.length, 120);
    assert.deepEqual(m.summary, summarize(m.runs));
    assert.deepEqual(
      new Set(m.runs.filter((r) => r.observedTech).map((r) => r.tech)),
      new Set([180, 181]),
    );
    assert.ok(m.runs.every((r) => r.elapsed <= 90));
    for (const k of responses) assert.equal(m.byResponse[k].n, 40);
  }
  const { snapshots } = await readJson(poolPath);
  const record = snapshots.find(
    (row) => row.category === 'tech_catch' && !split.overlaps(split.byId.get(row.replay)),
  );
  assert.ok(record);
  const model = report.models[0];
  const { loadModel } = await import('../../ml/policy-runtime.mjs');
  const policy = await loadModel(resolve(output, '../ml-models', model.model + '.json'));
  for (const response of responses) {
    assert.deepEqual(
      trial(record, policy, data, response, true),
      trial(record, policy, data, response, true),
    );
  }
});
