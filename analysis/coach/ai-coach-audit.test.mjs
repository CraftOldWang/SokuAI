import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import {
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
} from './combat-metrics.mjs';
import {
  blocked623Outcome,
  escapeObserver,
  neutralObserver,
  normalEscapeAction,
  passiveInput,
} from './normal-play.mjs';
import { loadMatchData } from '../pressure/pressure-engine.mjs';
import { baseline, band, divergence, values } from './statistics.mjs';
import { diagnose, normalPromotionGate, prescription, severity } from './ai-coach-audit.mjs';
import {
  excluded,
  json,
  loadFence,
  out,
  safeRead,
  stratified,
  tutorial,
} from './replay-selection.mjs';
import { quiet } from './worker-pool.mjs';
const { encodeReplay, playerMetadata } = await import('../../ml/export-replay.mjs');
const { parseReplayBinary } = await import('../../ml/export-dataset.mjs');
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
  const fence = await loadFence();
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
    [severity(3, b, 'low'), severity(6, b, 'low'), severity(22, b, 'low'), severity(50, b, 'low')],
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
  const f = await loadFence(),
    stub = { file: 'never-open-this.rep', id: 'safe', set: null };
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
  const { batch } = await json(
    join(out, 'ppo-macro-v5-1/evaluation-work/combat-v51-final-v31-remilia-6.json'),
  );
  const m = batch.matchResults.find((x) => x.seed === 7),
    data = await loadMatchData([5, 6]),
    label = 'Remilia integration';
  const live = analyzeBO3(batch, m, data, label);
  const metadata = {
    player1: playerMetadata(batch.decks[0], 0, 5),
    player2: playerMetadata(batch.decks[1], 1, 6),
    postPlayer: 1,
    stageId: 14,
    musicId: 43,
    randomSeed: m.seed,
  };
  const rep = parseReplayBinary(encodeReplay(metadata, m.inputPairs, m.finalFrame));
  const playback = analyzeReplay(rep, data, label);
  assert.deepEqual(playback.sides, live.sides);
  assert.deepEqual(playback.score, live.score);
  const [p, q] = live.sides,
    c = p.counts;
  assert.deepEqual([c.crush22, c.conv22, c.damage22, c.route22], [1, 1, 962, 0]);
  assert.deepEqual([c['6[A]'], c['3[A]'] ?? 0, c['6[A]Miss']], [1, 0, 1]);
  for (const id of [603, 604]) {
    assert.deepEqual(p.spellTables[id], { rawBlocked: 1 });
    assert.equal(c['spell' + id + 'GroundCrush'], 0);
  }
  assert.equal(c.clone602Active, 240);
  assert.equal(c.standoff, q.counts.standoff);
  assert.equal(p.clusters['302 → 560 → 307 @ 200–349px'], 2);
  assert.ok(!Object.keys(q.clusters).some((k) => k.includes('→ 564 @')));
  assert.equal(
    Object.values(p.clusters).reduce((a, b) => a + b),
    c.midWhiffs,
  );
  assert.ok(p.punish['6/564'].punished);
  assert.ok(q.punish['5/521'].missedPassive);
  assert.equal(q.counts.BE, 2);
  assert.equal(q.counts.selfCrush, 3);
  assert.equal(c.singles + c.multi, c.combos);
  assert.equal(c.spiritDrainCrush, 3);
  assert.ok(c.okiConverted <= c.oki && q.counts.hj28 <= q.counts.hjEscapes);
  assert.ok(!Object.hasOwn(values(q), '6[A]'));
  assert.equal(globalThis.pressureTap, null);
  const pro = baseline([p, p, p, p, p]);
  const result = diagnose('fixture', { side: p, matches: 1, wins: 1 }, pro);
  for (const f of result.findings) {
    assert.ok(['RED', 'YELLOW', 'GREEN'].includes(f.status));
    if (f.status !== 'GREEN')
      assert.ok(f.prescription.lever && f.prescription.why && f.prescription.suggestedAction);
    assert.ok(
      f.clips.every(
        (k) => k.matchLabel === label && k.endFrame >= k.startFrame && Number.isFinite(k.spacingPx),
      ),
    );
  }
});
test('the two historical damage-only spells preserve the defender action in Typhoon', async () => {
  const { noStunReceipts } = await import('./suite.mjs');
  const rows = await noStunReceipts();
  assert.deepEqual(
    rows.map((r) => [r.spell, r.receipts[0].frame, r.receipts[0].before, r.receipts[0].after]),
    [
      [603, 3103, 323, 323],
      [604, 4669, 155, 155],
    ],
  );
});
test('card table and PAT identify exact casts, both guard heights, and clone duration', async () => {
  const { spellProperties } = await import('./domain.mjs');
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
