// 验证实战快照的还原、来源隔离和出招判定，并用模拟器复查连段路线。
await import('../../ml/eval/benchmarks/pressure-engine.ts');

{
  const { default: test } = await import('node:test');
  const { default: assert } = await import('node:assert/strict');
  const { advance, loadMatchData, startMatch, observer, stepper, live, guard, zone } =
    await import('../../ml/eval/benchmarks/pressure-engine.ts');
  const { gapBin, netGap, minePerspective } =
    await import('../../ml/eval/benchmarks/pressure-mining.ts');
  test('stage walls, inclusive boundaries, and guard recovery on the contact tick', () => {
    assert.deepEqual([200, 201, 1079, 1080].map(zone), ['corner', 'mid', 'mid', 'corner']);
    assert.deepEqual([-2, 0, 1, 3, 4, 8, 9, 20, 21, null].map(gapBin), [
      '<=0',
      '<=0',
      '1..3',
      '1..3',
      '4..8',
      '4..8',
      '9..20',
      '9..20',
      '>20',
      'unmeasured',
    ]);
    assert.equal(netGap({ f: 10, recovery: 22 }, 27, [{ f: 25, id: 0 }]), 2);
    assert.equal(netGap({ f: 10, recovery: 22 }, 18, []), -4);
  });

  test('same-ID cancels, cover contacts and STOP are distinct observations', () => {
    const empty = () => ({ actions: [], contacts: [], events: [], exits: [], coverage: [] });
    const self = empty(),
      opp = empty();
    self.actions = [
      { f: 1, id: 303, round: 0, from: 2 },
      { f: 21, id: 303, round: 0, from: 303, delay: 2 },
    ];
    self.contacts = [
      { f: 8, start: 1 },
      { f: 28, start: 21 },
    ].map((c) => ({
      ...c,
      a: 303,
      guard: 150,
      round: 0,
      source: 303,
      handle: null,
      zone: 'mid',
      distance: 180,
      cover: false,
      recovery: c.f + 15,
    }));
    opp.exits = [
      { f: 23, id: 0 },
      { f: 43, id: 0 },
    ];
    self.coverage = [[24, 26]];
    const r = minePerspective(
      { sides: [self, opp], rounds: [{ first: 1, last: 125 }], inputs: 125 },
      0,
      { oppId: 5 },
    );
    assert.equal(r.episodes.length, 1);
    assert.equal(r.episodes[0].end, 88);
    const [a, b] = r.transitions;
    assert.equal(a.b, 303);
    assert.equal(a.delay, 2);
    assert.equal(a.gap, 5);
    assert.equal(a.intervalCover, true);
    assert.equal(a.myon, 'near');
    assert.equal(b.b, 'STOP/RESET');
  });

  test('22B accepted by both masks can lose its mailbox on 2C return tick', async () => {
    const data = await loadMatchData([5, 0]);
    const { extractMacroMasks } = await import('../../features/youmu.ts');
    let state = startMatch(data, 5, 7, 14, 0);
    const h = state.objectManagers[0].slots.find(
      (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
    ).handle;
    for (let f = 1; f <= 85; f++) {
      state = advance(state, f === 1 ? 66 : 0, 0, data, {});
      if (f < 84) continue;
      let branch = state,
        spent = 0,
        sawStartup = false;
      for (const actionable of [true, false])
        assert.ok(extractMacroMasks(branch, 0, { data, actionable }).delayMask[49] & 1);
      for (let i = 0; i < 18; i++) {
        branch = advance(branch, [2, 0, 34][i] ?? 0, 0, data, {
          stats: {
            event: (e) => {
              if (e.kind === 'spiritSpent' && e.actionId === 560) spent += e.amount;
            },
          },
        });
        sawStartup ||= branch.players[0].actionId === 560;
      }
      assert.equal(sawStartup, true);
      assert.equal(spent, 200);
      assert.equal(live(branch, 0, h).sequenceId, f === 84 ? 0 : 8);
    }
  });

  test('observed in-place playback matches independent immutable steps through a live guard and Myon command', async () => {
    const data = await loadMatchData([5, 0]);
    let normal = startMatch(data, 5, 7, 14, 0);
    normal.players[0].positionX = 580;
    normal.players[1].positionX = 625;
    const fast = structuredClone(normal),
      obs = observer(data),
      step = stepper(fast, data, obs.stats);
    obs.sides[0].follower = fast.objectManagers[0].slots.find(
      (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
    ).handle;
    const first = fast.frame;
    for (let t = 0; t < 140; t++) {
      const w = t === 0 ? 18 : t === 40 ? 66 : 0;
      globalThis.pressureTap = null;
      normal = advance(normal, w, 8, data, {});
      globalThis.pressureTap = obs.tap;
      obs.setState(fast);
      step(w, 8);
      obs.finalizeFrame(fast);
      if (t % 19 === 0) assert.deepEqual(fast, normal);
    }
    globalThis.pressureTap = null;
    assert.deepEqual(fast, normal);
    const c = obs.sides[0].contacts[0];
    assert.equal(c.a, 303);
    assert.ok(guard(c.guard));
    assert.equal(c.recovery, obs.sides[1].exits[0].f);
    const cmd = obs.sides[0].actions.find((x) => x.id === 412);
    assert.ok(cmd.firstProjectile > cmd.accepted && cmd.accepted > first);
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { resolve } = await import('node:path');
  const { loadMatchData } = await import('../../ml/eval/benchmarks/pressure-engine.ts');
  const { readPartition } = await import('../../ml/datasets/snapshots/training-snapshot-pool.ts');
  const { tkTrial } = await import('../../ml/eval/benchmarks/tk-exam.ts');

  test('whole held sets stay excluded and reset provenance must match the recorded side and opponent', async (t) => {
    const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const dir = await mkdtemp(resolve(tmpdir(), 'pressure-partition-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const replays = Array.from({ length: 16 }, (_, i) => ({
      id: `r${i}`,
      set: i === 14 ? 0 : i,
      oppId: 0,
      characters: [0, 5],
      verified: { ok: true },
    }));
    const snapshots = replays.slice(0, 14).map((r) => ({ replay: r.id, set: r.set, opponent: 0 }));
    const source = resolve(dir, 'manifest.json'),
      pins = resolve(dir, 'pins.json');
    await writeFile(source, JSON.stringify({ replays }));
    await writeFile(pins, JSON.stringify({ snapshots }));
    const split = await readPartition(source, pins);
    const key = { replay: 'r15', set: 15, opponent: 0, side: 1 };
    assert.equal(split.sets.size, 14);
    assert.deepEqual(
      split.rows.map((r) => r.id),
      ['r15'],
    );
    split.check(key);
    for (const bad of [{ replay: 'r14' }, { set: 0 }, { side: 0 }, { opponent: 2 }])
      assert.throws(() => split.check({ ...key, ...bad }));
  });

  test('a packed P2 snapshot preserves both input buffers, decks and independent restored state', async () => {
    const { pack, restoreSnapshot } =
      await import('../../ml/datasets/snapshots/training-snapshot-pool.ts');
    const { startMatch, advance } = await import('../../ml/eval/benchmarks/pressure-engine.ts');
    const data = await loadMatchData([0, 5]);
    let original = startMatch(data, 0, 7, 14, 5);
    for (const [left, right] of [
      [4, 8],
      [5, 16],
      [0, 2],
      [8, 8],
    ])
      original = advance(original, left, right, data, {});
    const key = {
      side: 1,
      opponent: 0,
      frame: original.frame,
      round: original.currentRound,
      replay: 'sample',
      category: 'mid_guard',
    };
    const bytes = Buffer.from(pack(key, original).packed, 'base64');
    const restore = () => restoreSnapshot(bytes, key, 5).state;
    const copy = restore();
    assert.deepEqual(copy, original);
    copy.players[0].hp--;
    assert.deepEqual(restore(), original);
    assert.throws(() => restoreSnapshot(bytes, { ...key, side: 0 }, 5), /cache mismatch/);
  });

  test('TK starts admit a forward high jump and frame-six aerial 6A from either side', async () => {
    const { startMatch } = await import('../../ml/eval/benchmarks/pressure-engine.ts');
    const data = await loadMatchData([5, 0]);
    for (const side of [0, 1]) {
      const snapshot = startMatch(data, side ? 0 : 5, 7, 14, side ? 5 : 0);
      snapshot.players[0].positionX = 500;
      snapshot.players[1].positionX = 560;
      const result = tkTrial(data, { snapshot, side, horizon: 12 });
      assert.ok(result.fast);
      assert.equal(result.attack, result.jump + 6);
    }
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { createHash } = await import('node:crypto');
  const { mkdtemp, rm, writeFile } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { pack, loadTrainingPool, loadSharedTrainingPool, attachTrainingPool } =
    await import('../../ml/datasets/snapshots/training-snapshot-pool.ts');
  const { controlled } = await import('../../ml/datasets/snapshots/controlled-states.ts');
  const { createEpisodeSampler } = await import('../../env/reset/sampler.ts');

  function fixture(opponent, frame, side) {
    const key = {
      targetChar: 0,
      opponent,
      side,
      frame,
      round: 1,
      replay: 'fixture',
      sha256: 'a'.repeat(64),
      set: 1,
      tag: 'big_recovery',
      category: 'punish',
      origin: 'controlled',
    };
    const players = [{ characterId: 0 }, { characterId: opponent }];
    if (side === 1) players.reverse();
    return pack(key, { frame, currentRound: 1, players });
  }
  test('normal bank pins bytes and preserves source index and side across shared workers', async (t) => {
    const dir = await mkdtemp(join(tmpdir(), 'normal-rival-test-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const path = join(dir, 'pool.json');
    const rows = [fixture(5, 10, 1), fixture(7, 30, 0), fixture(5, 25, 0)];
    const serialized = JSON.stringify({
      format: 'normal-rival/v1',
      targetChar: 0,
      snapshots: rows,
    });
    await writeFile(path, serialized);
    const verifiedSha256 = createHash('sha256').update(serialized).digest('hex');
    const opts = { normal: true, verifiedSha256 };
    await assert.rejects(loadTrainingPool(path, {}), /pinned normal/);
    await assert.rejects(
      loadTrainingPool(path, { normal: true, verifiedSha256: 'b'.repeat(64) }),
      /SHA-256/,
    );
    const direct = await loadTrainingPool(path, opts),
      shared = attachTrainingPool(await loadSharedTrainingPool(path, opts));
    for (let i = 0; i < rows.length; i++) assert.deepEqual(direct.at(i), shared.at(i));
    const sampler = createEpisodeSampler(false, true, async (actual, options) => {
      assert.equal(actual, path);
      assert.deepEqual(options, opts);
      return shared;
    });
    const config = {
      seed: 100,
      normalChar: 0,
      normalIndex: 0,
      snapshotPool: path,
      normalPoolSha256: verifiedSha256,
      opponent: { type: 'neural', oppCharId: 5, modelPath: 'frozen' },
      oppChars: [5, 7],
    };
    const { opponent, snapshot } = await sampler(config);
    assert.deepEqual(opponent, config.opponent);
    assert.equal(snapshot.key.side, 1);
    await assert.rejects(sampler({ ...config, normalIndex: 1 }), /matchup mismatch/);
    await assert.rejects(sampler({ ...config, normalChar: 13 }), /matchup mismatch/);
    await assert.rejects(sampler({ ...config, normalIndex: 9 }), /Invalid snapshot index/);
    await assert.rejects(sampler({ ...config, normalPoolSha256: undefined }), /verified generic/);
  });

  test('constructed rare scenarios require real blocked inputs and an accepted Myon command in either facing', async () => {
    const { loadMatchData, startMatch } =
      await import('../../ml/eval/benchmarks/pressure-engine.ts');
    const data = await loadMatchData([5, 2]);
    for (const side of [0, 1]) {
      const source = { id: 'fixture', sha256: 'a'.repeat(64), set: 1, side };
      const seed = startMatch(data, side === 0 ? 2 : 5, 7, 14, side === 0 ? 5 : 2);
      const initialFrame = seed.frame;
      const dp = controlled(source, seed, data, 2, 'blocked_623c');
      assert.deepEqual(
        dp.witness.blocks.map((b) => b.id),
        [521, 521],
      );
      const loop = controlled(source, seed, data, 2, 'loop_escape');
      assert.deepEqual(
        loop.witness.blocks.slice(0, 2).map((b) => b.id),
        [303, 300],
      );
      assert.equal(loop.witness.myon22bAccepted, true);
      assert.ok(loop.witness.attacks.some(([, id]) => id === 560));
      assert.equal(seed.frame, initialFrame);
    }
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { spawnSync } = await import('node:child_process');
  const { mkdtemp, readFile, rm, writeFile } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { fileURLToPath } = await import('node:url');
  const { default: test } = await import('node:test');
  const { unpack } = await import('../../ml/datasets/combo/extract-combo-snapshots.ts');
  const { auditDemoPool } = await import('../../ml/datasets/combo/build-cleista-demos.ts');
  const { sha256 } = await import('../../scenarios/snapshots/provenance.ts');
  const { parseCleistaRoute, playCleistaRoute, prepareCleistaSearch, searchCleistaCombos } =
    await import('../../ml/datasets/combo/cleista-searcher.ts');
  const { exportCleistaDemos, mapCleistaRoute, replayMacroTrajectory } =
    await import('../../ml/datasets/combo/cleista-macro-mapper.ts');
  const root = fileURLToPath(new URL('../../', import.meta.url));
  const loadAnchors = async () =>
    JSON.parse(
      await readFile(
        new URL('../../benchmarks/manifests/grpo-snapshots-v4-4.json', import.meta.url),
        'utf8',
      ),
    );

  const readAnchor = async (replay, frame) => {
    const { snapshots } = await loadAnchors();
    const row = snapshots.find((row) => row.replay === replay && row.frame === frame);
    assert.ok(row, 'Missing pinned training anchor');
    return unpack(row);
  };

  function replay(prepared, mapped) {
    assert.ok(mapped?.verified);
    const verified = replayMacroTrajectory(
      { ...prepared, schema: mapped.schema },
      mapped.decisions,
    );
    for (const key of ['damage', 'hits', 'limit', 'spiritSpent', 'meterSpent', 'lastHitFrame']) {
      assert.equal(verified[key], mapped[key], key);
    }
    assert.deepEqual(verified.entries, mapped.entries);
    for (const [i, { macroId, delayBucket }] of mapped.decisions.entries()) {
      const row = verified.rows[i];
      assert.equal(row.macroMask[macroId], 1);
      assert.ok(row.delayMask[macroId] & (1 << delayBucket));
      if (!(row.flags & 2)) assert.ok(row.delayMask.every((bits) => bits <= 1));
    }
    return verified;
  }

  const describe = (result) =>
    `${result.expected} · ${result.damage} damage / ${result.hits} hits · limit ${result.limit} · spirit ${result.spiritSpent}`;

  test('headless Cleista honors explicit 放帧 and filters unavailable skills and spells', async (t) => {
    const result = await searchCleistaCombos({
      position: 'corner',
      playerX: 1194,
      dummyX: 1240,
      effort: 'quick',
      maxLength: 2,
      starter: '5A:0 5AA:3',
      maxTicks: 2500,
      beam: 4,
      offsets: [0, 3, 4],
      airOffsets: [0, 2],
      movementOffsets: [0, 4],
      skills: false,
      spells: true,
      deck: [],
      hand: [],
    });
    assert.ok(result.ticks > 0 && result.ticks <= 2500);
    assert.deepEqual(result.cfg.airOffsets, [0, 2]);
    assert.deepEqual(result.cfg.offsets, [0, 3, 4]);
    assert.deepEqual(result.cfg.movementOffsets, [0, 4]);
    assert.equal(result.state.players[0].positionX, 1194);
    const route = result.routes.find((route) => route.expected === '5a 5aa:3');
    assert.ok(route?.verified);
    assert.equal(route.damage, 394);
    assert.equal(route.hits, 2);
    assert.ok(route.entries[1].frame > route.entries[0].frame + 3);
    assert.equal(parseCleistaRoute('5A → 5AA:3', 5)[1].delay, 3);
    assert.throws(() => parseCleistaRoute('5a:601', 5), /Invalid Cleista route/);
    assert.throws(() => playCleistaRoute(result, '5a d623c'), /Invalid Cleista route/);
    assert.throws(() => playCleistaRoute(result, '5a sc203'), /Invalid Cleista route/);
    assert.equal(playCleistaRoute(result, '5a 5aa:60').verified, false);

    const frames = route.words.map((word, i) => [word, route.defenderWords[i]]);
    const mapped = await mapCleistaRoute({ prepared: result }, frames);
    assert.equal(replay(result, mapped).damage, 394);
    assert.throws(() => replayMacroTrajectory(result, [{ macroId: 28, delayBucket: 5 }]), /Masked/);
    t.diagnostic(describe(route));
  });

  test('Youmu converts the exact 22B crush with a high jump cancel, j.2A and grounded 2C', async (t) => {
    const snapshot = await readAnchor('20261107-youmu-utsuho-102', 10085);
    const start = await searchCleistaCombos({
      snapshot,
      seeds: ['hj9 j.2A:16 2C'],
      maxLength: 3,
      maxTicks: 1800,
    });
    assert.equal(start.kind, 'crush');
    assert.equal(start.state.players[start.side].actionId, 560);
    assert.equal(start.state.players[1 - start.side].actionId, 143);
    assert.deepEqual(
      start.state.players.map((p) => p.mem),
      snapshot.state.players.map((p) => p.mem),
    );
    const raw = start.verifiedSeeds.find((route) => route.expected === 'hj9 j2a:16 2c');
    assert.ok(raw?.verified);
    assert.equal(raw.contacts[0].actionId, 308);
    assert.ok(raw.contacts.some((hit) => hit.actionId === 412));
    const mapped = await mapCleistaRoute({ prepared: start, macroBeam: 14, maxStates: 250 }, raw);
    const verified = replay(start, mapped);
    assert.deepEqual(
      mapped.decisions.filter((step) => step.macroId).map((step) => step.macroId),
      [9, 30, 38],
    );
    assert.equal(mapped.entries.find(Boolean).from, 560);
    assert.equal(verified.contacts[0].victimActionId, 143);
    assert.equal(verified.contacts[0].actionId, 308);
    assert.ok(verified.contacts.some((hit) => hit.actionId === 412));
    assert.ok(verified.damage >= 1000);
    t.diagnostic(describe(mapped));
  });

  test('side 1 continuation and a Remilia 564 rebound punish use live snapshots', async (t) => {
    const snapshot = await readAnchor('20261102-utsuho-youmu-151', 3030);
    const start = await prepareCleistaSearch({ snapshot });
    assert.equal(start.side, 1);
    assert.equal(start.state.players[1].characterId, 5);
    const { snapshots } = await loadAnchors();
    const confirmRow = snapshots.find(
      (row) => row.side === 1 && row.category === 'combo_confirm' && row.frame === 5638,
    );
    assert.ok(confirmRow);
    const confirm = await searchCleistaCombos({
      snapshot: unpack(confirmRow),
      maxLength: 3,
      maxTicks: 4500,
    });
    const continued = confirm.routes.find((route) => route.expected === 'd623c');
    assert.ok(continued?.verified);
    assert.equal(
      replay(confirm, await mapCleistaRoute({ prepared: confirm }, continued)).damage,
      989,
    );

    const rebound = await prepareCleistaSearch({
      snapshot: unpack(snapshots.find((row) => row.category === 'remilia_22b')),
    });
    assert.equal(rebound.state.players[1 - rebound.side].actionId, 564);
    const mapped = await mapCleistaRoute(
      { prepared: rebound },
      playCleistaRoute(rebound, 'j66 j2a:17'),
    );
    const verified = replay(rebound, mapped);
    assert.equal(verified.damage, 1000);
    assert.equal(verified.contacts[0].victimActionId, 564);
    t.diagnostic(describe(continued));
    t.diagnostic(describe(mapped));
  });

  test('generic Yuyuko and Youmu demo binaries load in Python ml.datasets.BCDataset', async (t) => {
    const temp = await mkdtemp(join(tmpdir(), 'cleista-demo-test-'));
    t.after(() => rm(temp, { recursive: true, force: true }));
    const directories = [];
    for (const [character, expected, damage] of [
      [5, '5a d623c:3', 1340],
      [7, '5a 3a', 1653],
    ]) {
      const demos = [];
      for (const [i, dummyX] of [1240, 1238].entries()) {
        const start =
          character === 7 && i === 0
            ? await searchCleistaCombos({
                character,
                dummyX,
                maxTicks: 2000,
                maxLength: 2,
                starter: '5a',
              })
            : await prepareCleistaSearch({ character, dummyX });
        const raw =
          character === 7 && i === 0
            ? start.routes.find((route) => route.expected === expected)
            : playCleistaRoute(start, expected);
        assert.ok(raw?.verified);
        const mapped = await mapCleistaRoute({ prepared: start, macroBeam: 6, maxStates: 45 }, raw);
        assert.equal(replay(start, mapped).damage, damage);
        demos.push({
          ...mapped,
          anchorId: `fixture-${character}-${i}`,
          tag: 'starter',
          replayId: `fixture-${character}-${i}`,
          group: `group-${i}`,
          oppChar: 5,
          round: 0,
        });
      }
      const dir = join(temp, String(character));
      const meta = await exportCleistaDemos(dir, demos);
      assert.equal(meta.oppActLayout, 'fixed-1024-unk0');
      assert.equal(meta.episodes.length, 2);
      assert.deepEqual(
        [meta.selfDim, meta.envDim, meta.featureVersion],
        character === 5 ? [138, 190, 4] : [115, 91, 3],
      );
      const summary = JSON.parse(await readFile(join(dir, 'routes.json'), 'utf8'));
      assert.deepEqual(summary.routes[0].decisions, demos[0].decisions);
      assert.equal(summary.routes[0].damage, damage);
      const flags = await readFile(join(dir, 'flags.u8'));
      let removedSupervision = 0;
      for (const [i, demo] of demos.entries()) {
        const { start, length, valid, frames } = meta.episodes[i];
        const firstMove = demo.decisions.findIndex((step) => step.macroId !== 0);
        const lastMove = demo.decisions.findLastIndex((step) => step.macroId !== 0);
        assert.equal(length, demo.rows.length);
        assert.equal(
          frames,
          demo.rows.reduce((sum, row) => sum + row.dt, 0),
        );
        const expectedFlags = demo.rows.map((row, index) => {
          if (index >= firstMove && index <= lastMove) return row.flags;
          if (index > lastMove) removedSupervision += row.flags & 1;
          return row.flags & ~1;
        });
        assert.deepEqual([...flags.subarray(start, start + length)], expectedFlags);
        assert.equal(valid, expectedFlags.filter((flag) => flag & 1).length);
        assert.ok(valid > 0);
      }
      assert.ok(removedSupervision > 0, 'fixture must contain eligible post-route WAITs');
      if (character === 7) assert.ok(demos[0].decisions.some((step) => step.delayBucket > 0));
      directories.push(dir);
      t.diagnostic(describe(demos[0]));
    }
    const python = spawnSync(
      process.env.PYTHON ?? 'python',
      [
        '-B',
        '-c',
        `
import sys
from pathlib import Path
from ml.datasets import BCDataset, grouped_split
import json
for folder in sys.argv[1:]:
    root = Path(folder)
    dataset = BCDataset.load(root, macro_mode='youmu' if root.name == '5' else 'generic')
    meta = json.loads((root / 'meta.json').read_text())
    assert dataset.weights.sum() == meta['valid'] > 0
    assert len(dataset) == meta['totalMacroSteps']
    split = grouped_split([row['group'] for row in meta['episodes']])
    assert split['trainSets'] and split['valSets']
    assert dataset.frame_index is not None and dataset.round_index is not None
`,
        ...directories,
      ],
      { cwd: root, encoding: 'utf8', timeout: 60000, windowsHide: true },
    );
    assert.equal(python.status, 0, python.stderr || python.error?.message);
    t.diagnostic(python.stdout.trim());
  });

  test('the CLI pool audit binds training snapshots to the verified source digest', async (t) => {
    const dir = await mkdtemp(join(tmpdir(), 'cleista-held-out-test-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const row = (await loadAnchors()).snapshots[0];
    const pool = join(dir, 'training.json');
    const bytes = JSON.stringify({ snapshots: [row] });
    const key = JSON.stringify([
      row.replay,
      String(row.set),
      row.side,
      row.round,
      row.frame,
      row.opponent,
    ]);
    const proof = [{ sha256: sha256(bytes), heldOutOverlap: 0, anchors: [[key, row.sha256]] }];
    await writeFile(pool, bytes);
    const eligible = await auditDemoPool(pool, proof);
    assert.equal(eligible.rows.length, 1);
    assert.equal(eligible.restore(eligible.rows[0].row).state.frame, row.frame);
    await writeFile(pool, bytes + '\n');
    await assert.rejects(auditDemoPool(pool, proof), /Missing independent training pool audit/);
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { chooseComboStarts, comboHoldout, eligibleSpells, verifyComboOverlap } =
    await import('../../ml/datasets/combo/extract-combo-snapshots.ts');
  test('spell confirms check all first three slots against weather-adjusted cost', () => {
    const player = {
      characterId: 5,
      hand: {
        cards: [
          { id: 205, cost: 5 },
          { id: 202, cost: 3 },
          { id: 203, cost: 5 },
          { id: 200, cost: 1 },
        ],
      },
    };
    const state = { players: [player], weather: { active: 21 } };
    const selected = () =>
      eligibleSpells(state, 0).map(({ id, slot, effectiveCost }) => [id, slot, effectiveCost]);
    assert.deepEqual(selected(), [[202, 1, 3]]);
    state.weather.active = 2;
    assert.deepEqual(selected(), [
      [203, 2, 4],
      [202, 1, 2],
      [205, 0, 4],
    ]);
    state.weather.active = 11;
    player.hand.cards.pop();
    assert.deepEqual(selected(), [
      [203, 2, 1],
      [202, 1, 1],
      [205, 0, 1],
    ]);
    player.hand.cards = [
      { id: 20, cost: 1 },
      { id: 101, cost: 1 },
    ];
    assert.deepEqual(selected(), []);
    player.hand.cards = [{ id: 203, cost: 5 }];
    player.characterId = 2;
    assert.deepEqual(selected(), []);
  });

  test('combo selection fills each bucket evenly and prefers unused starters and replays', () => {
    const row = (replay, starter, rank) => ({ key: { replay }, meta: { starter }, rank });
    const cells = () =>
      new Map([
        ['mid', [row('one', 300, 1), row('one', 300, 2), row('two', 301, 3)]],
        ['corner', [row('one', 300, 1), row('two', 300, 2), row('three', 302, 3)]],
      ]);
    assert.deepEqual(
      chooseComboStarts(cells(), 2).map((record) => [record.key.replay, record.meta.starter]),
      [
        ['one', 300],
        ['three', 302],
        ['two', 301],
        ['one', 300],
      ],
    );
    assert.equal(chooseComboStarts(cells(), 2, 3).length, 3);
    assert.throws(() => chooseComboStarts(cells(), 4), /Insufficient combo starts/);
  });

  test('only live hit-confirms on the matching frame enter the combo pool', async () => {
    const { validStart } = await import('../../ml/datasets/combo/openings.ts');
    const { fighting } = await import('../../ml/eval/benchmarks/pressure-engine.ts');
    const opening = { side: 1, frame: 50, round: 1, starter: 300, damage: 300, limit: 99 };
    const state = {
      frame: 50,
      currentRound: 1,
      matchState: fighting,
      players: [
        { hp: 2001, actionId: 53 },
        { hp: 1, actionId: 300 },
      ],
    };
    assert.ok(validStart(opening, state));
    for (const diff of [{ frame: 49 }, { round: 0 }, { limit: 100 }, { damage: 0 }, { starter: 0 }])
      assert.equal(validStart({ ...opening, ...diff }, state), false);
    for (const diff of [{ hp: 2000 }, { actionId: 0 }])
      assert.equal(
        validStart(opening, {
          ...state,
          players: [{ ...state.players[0], ...diff }, state.players[1]],
        }),
        false,
      );
  });

  test('combo training rejects overlap by set, renamed replay bytes, ID or identical frame', () => {
    const held = { replay: 'red', set: 'set-red', sha256: 'a'.repeat(64), side: 1, frame: 17 };
    const key = { replay: 'blue', set: 'set-blue', sha256: 'b'.repeat(64), side: 1, frame: 13 };
    const blocked = comboHoldout({
      heldSets: [held.set],
      heldReplays: [{ ...held, id: held.replay }],
      snapshots: [held],
    });
    const check = (candidate) => verifyComboOverlap([{ key: candidate, meta: candidate }], blocked);
    assert.deepEqual(check(key), { set: 0, replay: 0, sha256: 0, snapshot: 0 });
    for (const field of ['set', 'replay', 'sha256'])
      assert.throws(() => check({ ...key, [field]: held[field] }));
    assert.throws(() => check(held));
  });
}
