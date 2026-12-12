// 检查压制、连段、立回和受身评测的计分口径、样本隔离和报表。
await import('../../analysis/pressure/pressure-engine.mjs');

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { advance, loadMatchData, observer, startMatch } =
    await import('../../analysis/pressure/pressure-engine.mjs');
  const { pack } = await import('../../analysis/pressure/training-snapshot-pool.mjs');
  const { verifyOverlap } = await import('../../analysis/combo/extract-combo-snapshots.mjs');
  const { resolve } = await import('node:path');
  const { dummyWord, horizon, markdown, summarize, trial } =
    await import('../../analysis/combo/eval-combo-benchmark.mjs');
  const { humanPath, humanTable } = await import('../../analysis/combo/eval-human-combo-bands.mjs');
  const { confirmable, hitstun } = await import('../../analysis/combo/openings.mjs');
  const { readJson, sha256 } = await import('../../analysis/combo/split.mjs');
  const { Eb: context, sa: setAction } = await import('../../battle/game-rules.mjs');
  test('compact combo records reject duplicate frames, wrong sides and held replay identities', () => {
    const row = { id: 'train', set: 'blue', characters: [5, 0], sha256: 'b'.repeat(64) };
    const split = {
      byId: new Map([[row.id, row]]),
      sets: new Set(),
      ids: new Set(),
      hashes: new Set(),
    };
    const key = { replay: row.id, set: row.set, opponent: 0, side: 0, frame: 42 };
    assert.deepEqual(verifyOverlap([key], split), { set: 0, replay: 0, sha256: 0 });
    assert.throws(() => verifyOverlap([key, key], split), /Duplicate/);
    assert.throws(() => verifyOverlap([{ ...key, side: 1 }], split));
    for (const [field, value] of [
      ['sets', row.set],
      ['ids', row.id],
      ['hashes', row.sha256],
    ]) {
      assert.throws(() => verifyOverlap([key], { ...split, [field]: new Set([value]) }));
    }
  });

  test('a binary worker resets from a generated, digest-pinned combo pool and executes one frame', async (t) => {
    const { spawnSync } = await import('node:child_process');
    const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const dir = await mkdtemp(resolve(tmpdir(), 'combo-reset-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const data = await loadMatchData([7, 5]);
    const state = startMatch(data, 7, 7, 14, 5);
    const key = {
      side: 0,
      opponent: 5,
      round: state.currentRound,
      frame: state.frame,
      category: 'mid_guard',
      set: 'training',
      replay: 'sample',
    };
    const bytes = JSON.stringify({
      format: 'pressure-training/v1',
      targetChar: 7,
      replayManifest: 'generated',
      snapshots: [pack(key, state)],
    });
    const path = resolve(dir, 'pool.json');
    await writeFile(path, bytes);
    const config = {
      seed: 7,
      gamma: 1,
      maxFrames: 1,
      oppChars: [5],
      comboPool: path,
      comboPoolSha256: sha256(bytes),
      comboHorizon: 1,
    };
    const message = Buffer.from(JSON.stringify({ envIndices: [0], configs: [config] }));
    const header = Buffer.alloc(5);
    header[0] = 1;
    header.writeUInt32LE(message.length, 1);
    const result = spawnSync(
      process.execPath,
      [
        resolve(import.meta.dirname, '../../ml/rl-env-worker-macro.mjs'),
        '1',
        '91',
        '--p1-char',
        '7',
        '--chars',
        '5,7',
      ],
      { input: Buffer.concat([header, message, Buffer.from([2, 0, 0, 3])]), timeout: 60000 },
    );
    assert.equal(result.status, 0, result.stderr?.toString() || result.error?.message);
    assert.equal(result.stdout.subarray(0, 4).toString(), 'MCV2');
    const packetSize = result.stdout.indexOf('MCV2', 4);
    assert.ok(packetSize > 16);
    const [episode] = JSON.parse(result.stdout.subarray(packetSize * 2));
    assert.equal(episode.frames, 1);
    assert.equal(episode.oppCharId, 5);
    assert.ok(episode.comboEpisode && episode.snapshot && episode.opponentType === 'always-tech');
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
    const policy = await loadModel(
      resolve(import.meta.dirname, '../../models/youmu_ppo_macro_v5_3_final.json'),
    );
    const r = trial({ record: pack(key, state), key, meta, history: observer(data) }, policy, data);
    assert.equal(r.outcome, 'ko');
    assert.ok(r.limit < 100 && r.damage > 200 && r.hits > 1);
    const s = summarize([r]);
    assert.deepEqual([s.successRate, s.koRate, s.dropRate, s.limitRate], [1, 1, 0, 0]);
  });

  test('human band tables pool corner and mid openings and render every Elo tier', async () => {
    const expected = await readJson(humanPath + '.json');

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
          Math.abs(
            s.n * s.limitRate - s.corner.n * s.corner.limitRate - s.mid.n * s.mid.limitRate,
          ) < 1e-8,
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
    for (const row of expected.bands)
      assert.match(humanTable(expected), new RegExp(String(row.elo)));
  });

  test('combo scoring distinguishes limit, KO, drop and unresolved trials in its published table', async () => {
    const runs = ['limit', 'ko', 'drop', 'timeout', 'roundEnd'].map((outcome, i) => ({
      outcome,
      zone: i ? 'mid' : 'corner',
      damage: 100 * i,
      hits: i + 1,
      finisher: 302,
      attacks: [302, i % 2 ? 301 : 302],
    }));
    const summary = summarize(runs);
    assert.deepEqual(
      [
        summary.successRate,
        summary.limitRate,
        summary.koRate,
        summary.dropRate,
        summary.timeouts,
        summary.roundEnds,
      ],
      [0.4, 0.2, 0.2, 0.2, 1, 1],
    );
    assert.deepEqual(
      [
        summary.corner.limitRate,
        summary.mid.limitRate,
        summary.damage,
        summary.hits,
        summary.attacks,
      ],
      [1, 0, 200, 3, 10],
    );
    const humanBands = await readJson(humanPath + '.json');
    assert.match(
      markdown({
        protocol: 'fixture protocol',
        models: [{ model: 'fixture', summary }],
        humanBands,
      }),
      /\| fixture \| 5 \|/,
    );
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { resolve } = await import('node:path');
  const { fighting, loadMatchData } = await import('../../analysis/pressure/pressure-engine.mjs');
  const { top10 } = await import('../../analysis/pressure/training-snapshot-pool.mjs');
  const { readJson } = await import('../../analysis/combo/split.mjs');
  const { summarize, techObserver } = await import('../../analysis/tech-catch/windows.mjs');
  const { humanPath } = await import('../../analysis/tech-catch/eval-human-tech-bands.mjs');
  const { trial } = await import('../../analysis/tech-catch/eval-tech-benchmark.mjs');
  const { responses, techCandidate } = await import('../../ml/specialist-drill.mjs');
  test('tech candidates require airborne, living defenders in recoverable hitstun below limit', () => {
    const player = { positionY: 10, actionId: 71, hp: 1000, realLimit: 99, untech: 8 };
    assert.ok(techCandidate(player));
    for (const bad of [
      { positionY: 0 },
      { actionId: 49 },
      { actionId: 143 },
      { hp: 0 },
      { realLimit: 100 },
      { untech: 9 },
    ])
      assert.equal(techCandidate({ ...player, ...bad }), false);
  });

  test('a whiff only becomes punishable during recovery and within melee reach', async () => {
    const { advance, startMatch } = await import('../../analysis/pressure/pressure-engine.mjs');
    const { Eb, sa } = await import('../../battle/game-rules.mjs');
    const { whiffRecovery, canPunish } =
      await import('../../analysis/tech-catch/extract-specialist-snapshots.mjs');
    const data = await loadMatchData([5, 0]);
    let state = startMatch(data, 5, 7, 14, 0);
    state.players[0].positionX = 400;
    state.players[1].positionX = 640;
    sa(Eb(state, data, {}), state.players[1], 300);
    assert.equal(whiffRecovery(state, 0, data), false);
    for (let frame = 0; frame < 9; frame++) state = advance(state, 0, 0, data, {});
    assert.ok(whiffRecovery(state, 0, data));
    assert.equal(canPunish(state, 0, data), false);
    state.players[0].positionX = state.players[1].positionX - 42;
    assert.ok(canPunish(state, 0, data));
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
    const [report, human, data] = await Promise.all([
      readJson(
        new URL('../../benchmarks/baselines/tech-catch-benchmark-baseline.json', import.meta.url),
      ),
      readJson(humanPath + '.json'),
      loadMatchData(top10),
    ]);
    assert.deepEqual(report.humanBands, human);
    const replaySets = new Map(report.heldReplays.map((row) => [row.id, row.set]));
    assert.deepEqual(new Set(Array.from(replaySets.values(), String)), new Set(report.heldSets));

    for (const b of human.bands) {
      assert.equal(b.replays, 40);
      assert.equal(b.excluded, 0);
      const rows = human.events.filter((r) => r.elo === b.elo);
      assert.deepEqual(b, { elo: b.elo, replays: 40, excluded: 0, ...summarize(rows) });
      assert.ok(
        rows.every((r) => [180, 181].includes(r.tech) && r.limitBefore < 100 && r.frames <= 45),
      );
    }
    for (const id of top10)
      assert.equal(report.snapshots.filter((s) => s.opponent === id).length, 4);
    for (const s of report.snapshots) {
      assert.ok(replaySets.get(s.replay) === s.set);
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
    const { pack } = await import('../../analysis/pressure/training-snapshot-pool.mjs');
    const { startMatch } = await import('../../analysis/pressure/pressure-engine.mjs');
    const { Eb, sa } = await import('../../battle/game-rules.mjs');
    const state = startMatch(data, 5, 7, 14, 0);
    const defender = state.players[1];
    sa(Eb(state, data, {}), defender, 71);
    defender.positionY = 110;
    defender.untech = 0;
    assert.ok(techCandidate(defender));
    const record = pack({ side: 0, round: state.currentRound, frame: state.frame }, state);
    const { loadModel } = await import('../../ml/policy-runtime.mjs');
    const policy = await loadModel(
      resolve(import.meta.dirname, '../../models/youmu_ppo_macro_v5_3_final.json'),
    );

    for (const response of responses) {
      const result = trial(record, policy, data, response, true);
      assert.ok(result.observedTech && result.elapsed > 0);
      assert.deepEqual(result, trial(record, policy, data, response, true));
    }
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { readFile } = await import('node:fs/promises');
  const { counts, scoreRound, summarize } =
    await import('../../analysis/neutral/eval-neutral-benchmark.mjs');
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
    const root = new URL('../../benchmarks/baselines/', import.meta.url);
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
}

{
  const { default: assert } = await import('node:assert/strict');
  const { join } = await import('node:path');
  const { default: test } = await import('node:test');
  const { heldOutRows } = await import('../../analysis/pressure/benchmark-snapshots.mjs');
  const { benchmarkSets } = await import('../../ml/replay-sets.mjs');
  const root = import.meta.dirname;
  const manifest = {
    replays: Array.from({ length: 32 }, (_, i) => ({
      id: `r${i}`,
      set: String(i >> 1),
      oppId: i % 2,
    })),
  };

  test('pinned keys preserve order and select every replay sharing a benchmark set', async (t) => {
    const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const dir = await mkdtemp(join(tmpdir(), 'pressure-keys-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const file = join(dir, 'keys.json');
    const snapshots = [9, 2].map((i) => ({
      replay: `r${i}`,
      set: String(i >> 1),
      opponent: i % 2,
      frame: 42,
    }));
    await writeFile(file, JSON.stringify({ snapshots }));
    const result = await heldOutRows(root, manifest, [], file);
    assert.deepEqual(result.snapshotKeys, snapshots);
    assert.deepEqual(
      result.rows.map((r) => r.id),
      ['r2', 'r3', 'r8', 'r9'],
    );
    await writeFile(file, JSON.stringify({ snapshots: [{ ...snapshots[0], opponent: 8 }] }));
    await assert.rejects(heldOutRows(root, manifest, [], file), /does not match/);
  });

  test('null and missing baselines fall back to the dynamic split', async () => {
    const smallManifest = { replays: manifest.replays.slice(0, 12) };
    const sets = benchmarkSets(smallManifest.replays);
    const expected = smallManifest.replays.filter((row) => sets.has(String(row.set)));
    assert.ok(expected.length > 0 && expected.length < smallManifest.replays.length);

    for (const baselinePath of [null, join(root, 'missing-pressure-benchmark-baseline.json')]) {
      const { rows, snapshotKeys } = await heldOutRows(root, smallManifest, [], baselinePath);
      assert.deepEqual(rows, expected);
      assert.equal(snapshotKeys, null);
    }
  });
}

{
  const { default: test } = await import('node:test');
  const { default: assert } = await import('node:assert/strict');
  const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
  const { join } = await import('node:path');
  const { tmpdir } = await import('node:os');
  const {
    eligibleSides,
    jumpAction,
    jumpFrame,
    jumpSource,
    summarizeJ6A,
    scoreWindow,
    summary,
    loadHumanBands,
    humanTable,
  } = await import('../../analysis/pressure/eval-human-elo-bands.mjs');
  const { markdown } = await import('../../analysis/pressure/eval-pressure-benchmark.mjs');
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
    assert.deepEqual(
      [t.confirmHit, t.confirmBlock, t.confirm, t.used22B],
      [false, true, true, true],
    );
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
}
