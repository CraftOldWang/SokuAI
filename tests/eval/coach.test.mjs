// 核对教练报告中的出招、惩罚、逃脱和双方统计，并对照录像逐帧复查。
await import('../../ml/eval/benchmarks/pressure-engine.ts');

{
  const { default: test } = await import('node:test');
  const { default: assert } = await import('node:assert/strict');
  const { join } = await import('node:path');
  const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const {
    analyzeBO3,
    analyzeReplay,
    chargeKind,
    exactCrushRoute,
    gapBucket,
    normalPlayMetrics,
    punishResult,
    recoveryLeft,
    spellCast,
    stateBucket,
    topClips,
    whiffKey,
  } = await import('../../ml/eval/coach/combat-metrics.ts');
  const { blocked623Outcome, escapeObserver, neutralObserver, normalEscapeAction, passiveInput } =
    await import('../../ml/eval/coach/normal-play.ts');
  const { loadMatchData } = await import('../../ml/eval/benchmarks/pressure-engine.ts');
  const { baseline, band, divergence } = await import('../../ml/eval/coach/statistics.ts');
  const { diagnose, normalPromotionGate, prescription, severity } =
    await import('../../ml/eval/coach/ai-coach-audit.ts');
  const { excluded, json, buildFence, safeRead, stratified, tutorial } =
    await import('../../ml/eval/coach/replay-selection.ts');
  const { quiet } = await import('../../ml/eval/coach/worker-pool.ts');
  const { parseReplayBinary } = await import('../../ml/datasets/replay-io.ts');
  quiet();
  test('blocked default 623C uses one cast and only an immediately accepted 602/605 exempts it', () => {
    const cast = { blocked: true, passive: true, next: 0 };
    for (const cloneAtEntry of [true, false]) {
      assert.equal(blocked623Outcome({ ...cast, cloneAtEntry }), 'missedPassive');
      for (const next of [602, 605]) {
        assert.equal(blocked623Outcome({ ...cast, next, paid: true, cloneAtEntry }), 'cancelled');
        assert.equal(blocked623Outcome({ ...cast, next, paid: false }), 'missedPassive');
        assert.equal(blocked623Outcome({ ...cast, next, paid: true, hit: true }), 'punished');
      }
      assert.equal(blocked623Outcome({ ...cast, paid: true, laterCast: 602 }), 'missedPassive');
      for (const next of [603, 604, 560])
        assert.equal(blocked623Outcome({ ...cast, next, paid: true }), 'missedPassive');
    }
    assert.equal(blocked623Outcome({ ...cast, attempt: true }), 'attempted');
    assert.equal(blocked623Outcome({ ...cast, next: undefined }), 'censored');
    assert.equal(blocked623Outcome({ ...cast, next: 602, cancelCensored: true }), 'censored');
    for (const flag of ['hitBeforeBlock', 'comboAtEntry'])
      assert.equal(blocked623Outcome({ ...cast, [flag]: true }), null);
    assert.equal(blocked623Outcome({ ...cast, blocked: false }), null);
  });
  test('verified modern source reproduces multi-block single punish, accepted direct 602 and clone-active punish', async () => {
    const dir = 'data/web-collect-rep/soku-top10-high';
    const modern = (await json(join(dir, 'manifest.json'))).replays.map((row) => ({
      ...row,
      file: join(dir, row.file),
    }));
    const fence = { modern, ids: new Set(), sets: new Set(), sizes: new Set(), hashes: new Set() };
    for (const [id, char, expectedCancelled] of [
      ['20261010-remilia-youmu-24', 6, 1],
      ['20261111-youmu-yuyuko-93', 7, 0],
    ]) {
      const row = fence.modern.find(
        (r) =>
          r.id === id &&
          r.verified?.ok &&
          !excluded(r, fence) &&
          r.ratings[r.characters.indexOf(char)] >= 2300,
      );
      assert.ok(row);
      const read = await safeRead(row, fence),
        rep = parseReplayBinary(read.bytes);
      assert.equal(rep.frameCount, row.verified.frameCount);
      const result = analyzeReplay(rep, await loadMatchData(row.characters), id, undefined, {
        collectClips: false,
        requireActionHooks: true,
      });
      const c = result.sides[row.characters.indexOf(char)].counts;
      assert.equal(Math.max(...result.score), 2);
      assert.deepEqual(
        [c.blocked623CWindows, c.blocked623CHits, c.blocked623CCancelled ?? 0],
        [1, 1, expectedCancelled],
      );
      assert.ok(
        c.bigRecoveryWindows >= c.blocked623CWindows && c.bigRecoveryHits >= c.blocked623CHits,
      );
    }
  });
  test('escape gates recognize the physical command, facing, engine receipt, pressure episode and survival', () => {
    assert.equal(normalEscapeAction(208, 1, 1, 4, 2), '28');
    assert.equal(normalEscapeAction(208, 129, 1, 4, 2), null);
    assert.equal(normalEscapeAction(208, 1, 1, 0, 2), null);
    assert.equal(normalEscapeAction(214, 132, -1, 0, 0), '6D');
    assert.equal(normalEscapeAction(214, 136, -1, 0, 0), null);
    assert.equal(normalEscapeAction(202, 8, 1, 0, 0), null);
    const c = {},
      esc = escapeObserver(c);
    esc.attempt('2dd', 0);
    assert.equal(c.escape2ddEligible, undefined);
    esc.block(5);
    esc.eligible('2dd');
    esc.eligible('2dd');
    esc.attempt('2dd', 6);
    esc.block(12);
    esc.frame(14, 150);
    assert.equal(c.escape2ddSuccess, undefined);
    esc.openLoop(14);
    esc.attempt('2dd', 15);
    esc.frame(23, 220);
    esc.ownAttack(30);
    esc.ownAttack(31);
    esc.hit(35);
    assert.deepEqual(
      [
        c.pressureEpisodes,
        c.escape2ddEligible,
        c.escape2ddAttempts,
        c.escape2ddReceipts,
        c.escape2ddSuccess,
        c.escape2ddPostAttack,
        c.escape2ddPostHit,
        c.loopOpportunities,
        c.loopEscaped,
      ],
      [1, 1, 1, 2, 1, 1, 1, 1, 1],
    );
    esc.block(50);
    esc.attempt('6D', 51);
    esc.injured();
    esc.frame(65, 50);
    assert.equal(c.escape6DSuccess, undefined);
  });
  test('neutral exchange gives both sides simultaneous starts and counts only uninterrupted freezes', () => {
    const c = [{}, {}],
      n = neutralObserver(c),
      p = [
        { x: 300, y: 0, approached: false },
        { x: 700, y: 0, approached: false },
      ];
    for (let f = 1; f <= 62; f++) n.frame(f, p, [0, 0], false, false);
    n.attack(0);
    n.attack(1);
    n.frame(63, p, [0, 0], false, false);
    for (let f = 64; f <= 100; f++) n.frame(f, p, [0, 0], true, false);
    n.end();
    for (const counts of c)
      assert.deepEqual(
        [counts.neutralFreezeFrames, counts.neutralExchanges, counts.initiations],
        [62, 1, 1],
      );
    assert.ok(
      passiveInput(6, 1) && passiveInput(10, -1) && !passiveInput(6, -1) && !passiveInput(2, -1),
    );
  });
  test('pooled normal gates retain counts, absent human macro choices and opportunity-qualified promotion', () => {
    const side = {
      frames: 100,
      counts: {
        freeInputFrames: 80,
        passiveInput: 64,
        multi: 2,
        combos: 4,
        multiDamageTotal: 3000,
        comboDamageTotal: 3600,
      },
    };
    assert.deepEqual(normalPlayMetrics(side).passiveShare, { n: 0, d: 0, value: null });
    const counts = Array(55).fill(0);
    counts[0] = 30;
    counts[2] = 20;
    counts[4] = 15;
    counts[28] = 35;
    const m = normalPlayMetrics(side, counts);
    assert.deepEqual(
      [
        m.passiveShare.value,
        m.passiveInputShare.value,
        m.multiConversion.value,
        m.comboDamage.value,
        m.multiDamage.value,
      ],
      [65, 80, 50, 900, 1500],
    );
    const row = (value, d = 40) => ({ value, d });
    assert.equal(normalPromotionGate('freeze', row(30), row(40), row(20)).closure, 0.5);
    assert.equal(
      normalPromotionGate('offenseInitiation', row(50), row(40), row(80)).decision,
      'pass',
    );
    assert.equal(
      normalPromotionGate('escape28', row(50, 29), row(40), row(80)).decision,
      'inconclusive',
    );
    assert.equal(
      normalPromotionGate('escape2dd', row(62), row(50), row(55), [45, 60]).decision,
      'review',
    );
  });
  test('contact-gap cutoffs and whiff sequence retain both starters and horizontal bucket', () => {
    assert.deepEqual([0, 1, 5, 6, 14, 15].map(gapBucket), [
      'gapless',
      'frametrap',
      'frametrap',
      'escapable',
      'escapable',
      'fake',
    ]);
    assert.equal(whiffKey(510, 308, 311, 199), '510 → 308 → 311 @ 100–199px');
    assert.equal(whiffKey(510, 308, 311, 350), '510 → 308 → 311 @ 350+px');
  });
  test('confirm uses defender state at entry; ground crush, guard, tech and wakeup are raw', () => {
    for (const id of [603, 604]) {
      assert.equal(spellCast(id, 58).confirm, true);
      for (const a of [0, 97, 143, 145, 150, 197]) assert.equal(spellCast(id, a).confirm, false);
    }
    assert.equal(chargeKind(302, 0), undefined);
    assert.equal(chargeKind(302, 1), '6[A]');
    assert.equal(chargeKind(304, 1), '3[A]');
    assert.equal(chargeKind(300, 1), undefined);
  });
  test('22B crush route requires the post-crush HJC, airborne j.2A and fresh grounded 2C in the same combo', () => {
    const j = { id: 308, frame: 25, air: true },
      shot = { id: 412, frame: 36, air: false };
    assert.ok(exactCrushRoute(12, { moves: [j, j, shot] }, [14]));
    assert.ok(!exactCrushRoute(12, { moves: [j, shot] }, [8]));
    assert.ok(!exactCrushRoute(12, { moves: [j, { id: 300 }, shot] }, [14]));
    assert.ok(!exactCrushRoute(12, { moves: [j, { ...shot, frame: 2 }] }, [14]));
  });
  test('recovery excludes startup, active frames, cancel, guard and HJC; punish classifications are exclusive', () => {
    const p = (duration, x = {}) => ({ duration, hitBoxes: [], ...x });
    const seq = [p(3), p(4, { hitBoxes: [{}] }), p(10), p(6), p(20, { highJumpCancellable: true })];
    assert.equal(recoveryLeft(seq, 0, 0, true), 0);
    assert.equal(recoveryLeft(seq, 1, 0, true), 0);
    assert.equal(recoveryLeft(seq, 2, 1, true), 15);
    assert.equal(recoveryLeft(seq, 2, 1, false), 0);
    for (const x of [{ cancellable: true }, { flags: { guardAvailable: true } }])
      assert.equal(recoveryLeft([p(16, x)], 0, 0, true), 0);
    assert.deepEqual(
      [{ hit: true, attempt: true }, { attempt: true }, { passive: true }, {}].map(punishResult),
      ['punished', 'attempted', 'missedPassive', 'other'],
    );
  });
  test('KL and ratio distinguish overuse, absent human moves, and missing states', () => {
    assert.equal(stateBucket(0, 55, true), 'hitconfirm');
    assert.equal(stateBucket(150, 302, false), 'defense');
    assert.equal(divergence({ 302: 20 }, { 302: 20 }).kl, 0);
    const d = divergence({ 302: 95, 304: 1, 399: 4 }, { 302: 10, 304: 90 });
    assert.ok(d.kl > 1);
    assert.equal(d.anomalies.find((a) => a.id === '304').kind, 'underused');
    assert.ok(Math.abs(d.anomalies.find((a) => a.id === '302').ratio - 9.5) < 1e-12);
    assert.equal(d.anomalies.find((a) => a.id === '399').ratio, null);
    assert.equal(divergence({}, { 302: 5 }).kl, null);
  });
  test('top five clips are ranked, stable and retain exact match/round/spacing', () => {
    const rows = [];
    for (const score of [1, 3, 9, 6, 8, 10, 4])
      topClips(rows, {
        matchLabel: 'A',
        round: 1,
        startFrame: score,
        endFrame: score + 3,
        score,
        spacingPx: 120,
        summary: 'whiff',
      });
    topClips(rows, { ...rows[0] });
    assert.deepEqual(
      rows.map((x) => x.score),
      [10, 9, 8, 6, 4],
    );
    assert.equal(rows.length, 5);
    assert.ok(rows.every((x) => x.matchLabel === 'A' && x.round === 1 && x.spacingPx === 120));
  });
  test('human bands, adverse-direction severity and machine-readable prescriptions', () => {
    assert.equal(band([null]), null);
    const b = band([0, 10, 20, 30, 40]);
    assert.deepEqual(
      [
        severity(3, b, 'low'),
        severity(6, b, 'low'),
        severity(22, b, 'low'),
        severity(50, b, 'low'),
      ],
      ['RED', 'YELLOW', 'GREEN', 'GREEN'],
    );
    assert.equal(severity(null, b), 'YELLOW');
    assert.deepEqual(Object.keys(prescription('punish.6/564', { max: 0.1 }, 'Late jab')), [
      'lever',
      'target',
      'why',
      'suggestedAction',
    ]);
  });
  test('all three pin sources, wiki subtrees and size aliases are rejected before payload reads', async () => {
    const row = { id: 'fixture-id', set: 'fixture-set', sha256: 'a'.repeat(64), bytes: 32 };
    const sibling = { ...row, id: 'sibling', bytes: 64 };
    const pin = { ...row, replay: row.id };
    const f = buildFence(
      [row],
      { snapshots: [pin] },
      { heldSets: [row.set], heldReplays: [row], snapshots: [pin] },
      [row, sibling],
    );
    assert.ok(f.ids.has('sibling') && f.sizes.has(64));
    const stub = { file: 'never-open-this.rep', id: 'safe', set: null };
    for (const x of [
      { id: [...f.ids][0] },
      { set: [...f.sets][0] },
      { sha256: [...f.hashes][0] },
      { bytes: [...f.sizes][0] },
      { file: 'classic/其他/04 wiki攻略心得/nested/a.rep' },
    ]) {
      assert.ok(excluded({ ...stub, ...x }, f));
      assert.equal(await safeRead({ ...stub, ...x }, f), null);
    }
    assert.equal(tutorial('classic/其他/04 wiki攻略心得-old/a.rep'), false);
    const dir = await mkdtemp(join(tmpdir(), 'coach-test-'));
    try {
      const path = join(dir, 'unknown.rep');
      await writeFile(path, Buffer.alloc([...f.sizes][0]));
      for (const header of [true, false])
        assert.equal(await safeRead({ ...stub, file: path }, f, header), null);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
    const r = { file: 'a', source: 'modern', characters: [5, 5], ratings: [2299, 2300] };
    assert.equal(stratified([r], 5)[0].side, 1);
  });
  test('real engine BO3 and serialized .rep yield identical metrics and clips on both sides', async () => {
    const { readFile } = await import('node:fs/promises');
    const bytes = await readFile(
      new URL(
        '../../showcases/50_ppo_macro_v5_1_vs_remilia_macro_v2_final_bo3_deck20.rep',
        import.meta.url,
      ),
    );
    const rep = parseReplayBinary(bytes),
      label = 'Remilia integration';
    const chars = [rep.player1.character.id, rep.player2.character.id];
    const data = await loadMatchData(chars);
    const playback = analyzeReplay(rep, data, label);
    const batch = {
      decks: [rep.player1.deck, rep.player2.deck],
      p1Char: chars[0],
      oppChar: chars[1],
    };
    const m = {
      seed: rep.randomSeed,
      stop: 'match-complete',
      inputPairs: rep.player1.inputWords
        .slice(0, playback.consumed)
        .map((word, i) => [word, rep.player2.inputWords[i]]),
      finalFrame: playback.frames,
      fightingFrames: playback.sides[0].frames,
      rounds: [{ score: playback.score }],
    };
    assert.equal(Math.max(...playback.score), 2);
    const live = analyzeBO3(batch, m, data, label);
    assert.deepEqual(live, playback);
    const [p, q] = live.sides;
    assert.equal(p.counts.standoff, q.counts.standoff);
    assert.equal(p.counts.singles + p.counts.multi, p.counts.combos);
    assert.deepEqual(
      [p.counts.clone602Active, p.counts.midWhiffs, p.counts.singles, p.counts.multi],
      [240, 17, 9, 11],
    );
    assert.equal(p.comboOpportunities.length, p.counts.combos);
    const delayed = p.comboOpportunities.find((row) => row.startFrame === 1505);
    assert.deepEqual(
      [delayed.starterActionId, delayed.bucket, delayed.hits, delayed.damage],
      [404, 'projectile_other|corner|ground|normal', 6, 1039],
    );
    const missedTech = p.comboOpportunities.find((row) => row.startFrame === 4540);
    assert.equal(missedTech.observedKnockdown, true);
    assert.equal(missedTech.legalAirTechFrames, 6);
    assert.equal(
      p.comboOpportunities.find((row) => row.startFrame === 470).bucket,
      'air|corner|ground|ch',
    );
    assert.equal(globalThis.pressureTap, null);

    const pro = baseline([p, p, p, p, p]);
    const result = diagnose('fixture', { side: p, matches: 1, wins: 1 }, pro);
    assert.equal(Object.keys(pro.comboBuckets).length, 60);
    assert.ok(result.comboComparison.coverage.sharedBuckets > 0);
    assert.equal(result.comboComparison.coverage.humanWeightCovered, 1);
    assert.ok(Object.values(result.comboComparison.composite.delta).every((delta) => delta === 0));
    for (const f of result.findings) {
      assert.ok(['RED', 'YELLOW', 'GREEN'].includes(f.status));
      if (f.status !== 'GREEN')
        assert.ok(f.prescription.lever && f.prescription.why && f.prescription.suggestedAction);
      assert.ok(
        f.clips.every(
          (k) =>
            k.matchLabel === label && k.endFrame >= k.startFrame && Number.isFinite(k.spacingPx),
        ),
      );
    }
  });
  test('Typhoon spell damage preserves the defender action and scores one damage-only cast', async () => {
    const { readFile } = await import('node:fs/promises');
    const { measureForensics } = await import('../../ml/eval/audits/forensics-core.ts');
    const { dataFor } = await import('../../ml/datasets/snapshots/match-data.ts');
    const replay = parseReplayBinary(
      await readFile(
        new URL('../../showcases/53_ppo_macro_v5_1_vs_iku_god_ai_bo3_deck20.rep', import.meta.url),
      ),
    );
    const data = await dataFor([5, 13]);
    const receipts = [];
    let current;
    measureForensics(replay, data, [], undefined, {
      farInput() {},
      action() {},
      block() {},
      event(event, origin, frame, round, players, state) {
        if (event.kind === 'comboHit' && event.side === 0 && origin?.id === 604)
          current = {
            frame,
            before: players[1].actionId,
            weather: state.weather.active,
            damage: event.amount,
          };
      },
      frame(before, after) {
        if (current) receipts.push({ ...current, after: after.players[1].actionId });
        current = null;
      },
    });
    assert.deepEqual(
      receipts.map((row) => row.frame),
      [8789, 8800, 8811, 8822, 8833, 8844],
    );
    for (const row of receipts)
      assert.ok(row.weather === 13 && row.damage > 0 && row.before === 214 && row.after === 214);
    const { sides } = analyzeReplay(replay, data, 'Typhoon', undefined, { collectClips: false });
    assert.deepEqual(sides[0].spellTables[604], { rawDamageOnly: 1 });
    const combo = sides[0].comboOpportunities.find((row) => row.startFrame === 8789);
    assert.deepEqual(
      [combo.starterActionId, combo.hits, combo.damage, combo.observedKnockdown],
      [604, 6, 4629, false],
    );
  });

  test('Youmu 4A into 623C yields a completed, sub-Limit forced knockdown in a real replay', async () => {
    const { readFile } = await import('node:fs/promises');
    const { scanReplay } = await import('../../ml/datasets/combo/openings.ts');
    const { addComboOpportunities, summarizeComboBuckets } =
      await import('../../ml/eval/coach/combo-statistics.ts');
    const replay = parseReplayBinary(
      await readFile(
        new URL(
          '../../showcases/38_ppo_macro_v4_3_vs_yuyuko_macro_v2_final_bo3_deck20.rep',
          import.meta.url,
        ),
      ),
    );
    const data = await loadMatchData([5, 7]);
    const original = scanReplay(replay, [0], data).find((row) => row.frame === 4930);
    assert.deepEqual([original.starter, original.finisher, original.limit], [330, 521, 40]);
    const { sides } = analyzeReplay(replay, data, '4A to 623C', undefined, { collectClips: false });
    const combo = sides[0].comboOpportunities.find((row) => row.startFrame === original.frame);
    const totals = {};
    addComboOpportunities(totals, [combo]);
    const bucket = summarizeComboBuckets(totals)['light|corner|ground|normal'];
    assert.deepEqual(
      [bucket.n, bucket.limit100Rate, bucket.forcedKnockdownRate, bucket.dropRate],
      [1, 0, 1, 0],
    );
  });

  test('card table and PAT identify exact casts, both guard heights, and clone duration', async () => {
    const { spellProperties } = await import('../../ml/eval/coach/domain.ts');
    const p = await spellProperties(),
      move = (id) => p.actions.find((r) => r.id === id);
    assert.equal(move(603).name, '人鬼「未来永劫斬」');
    assert.equal(move(604).name, '断迷剣「迷津慈航斬」');
    for (const id of [603, 604])
      for (const f of move(id).bodyAttackFrames) {
        assert.equal(f.flags & 6, 6);
        assert.equal(f.flags & 0x400000, 0);
        assert.equal(f.spirit, id === 603 ? 0 : 200);
      }
    assert.deepEqual([move(602).cloneTimer, move(605).cloneTimer], [240, 600]);
    assert.ok([609, 610, 611].every((id) => move(id).card === null));
  });
}

{
  const { default: assert } = await import('node:assert/strict');
  const { default: test } = await import('node:test');
  const { extraGate, group } = await import('../../ml/eval/coach/report-helpers.ts');
  const { escapeObserver } = await import('../../ml/eval/coach/normal-play.ts');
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
    assert.deepEqual(
      [counts.loopSequences, counts.loopOpportunities, counts.loopRepeats],
      [3, 2, 1],
    );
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
}
