import assert from 'node:assert/strict';
import test from 'node:test';
import { normalMatchReward, normalRewardTable, pressureReward } from './pressure-reward.mjs';
import { BehaviorObserver, behaviorTotals, rewardIndex } from './behavior-telemetry.mjs';

const rival = 'rival_normal_v3_3';
const fighter = (characterId, extras) => ({
  characterId,
  hp: 10000,
  spirit: 1000,
  actionId: 0,
  poseId: 0,
  poseFrame: 0,
  sequenceId: 0,
  currentFrame: 0,
  realLimit: 0,
  comboCount: 0,
  positionX: 100,
  positionY: 0,
  hitstop: 0,
  ...extras,
});
const state = (a = {}, b = {}) => ({ players: [fighter(5, a), fighter(0, b)] });
const shape = (s = state(), side = 0, profile = rival, snapshot = null, obs = null, data = null) =>
  normalMatchReward(profile, side, data, s, snapshot, obs);
const event = (r, s, side, kind, amount = 1, actionId, object) =>
  r.event({ side, kind, amount, actionId, object }, s);
const near = (actual, expected) =>
  assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} vs ${expected}`);

test('universal ledger is antisymmetric and caps independent event units for each side', () => {
  const s = state(),
    after = state({ hp: 9820 }, { hp: 9000 });
  const a = shape(s),
    b = shape(s, 1);
  for (const r of [a, b]) {
    r.before(s);
    for (let n = 0; n < 9; n++) event(r, s, 0, 'counterHit');
    for (let n = 0; n < 2; n++) event(r, s, 1, 'counterHit');
    for (let n = 0; n < 5; n++) event(r, s, 1, 'guardCrush');
    event(r, s, 0, 'guardCrush');
    event(r, s, 1, 'spiritBlocked', 900);
    event(r, s, 1, 'spiritBlocked', 250);
    event(r, s, 0, 'spiritBlocked', 200);
    r.frame(s, after, true);
    r.finishMatch(true, [2, 1]);
    r.finishMatch(true, [2, 1]);
  }
  const expected = 0.82 + 0.3 + 0.4 + 0.2 + 10;
  near(a.take(), expected);
  near(b.take(), -expected);
  assert.deepEqual(a.ledger.spiritDamage[0], { raw: 1150, credited: 1000, signed: 0.25 });
  assert.equal(a.ledger.counterHit[0].raw, 9);
  assert.equal(a.ledger.match[0].credited, 1);
  assert.equal(Object.keys(a.ledger).length, 10);
});

test('time limits, ties and snapshots give zero win reward and each new episode has a fresh cap', () => {
  for (const [snapshot, complete, score] of [
    [null, false, [1, 0]],
    [{}, true, [2, 0]],
    [null, true, [2, 2]],
  ]) {
    const s = state(),
      r = shape(s, 0, rival, snapshot);
    r.finishMatch(complete, score);
    near(r.take(), 0);
    for (let i = 0; i < 6; i++) event(r, s, 0, 'counterHit');
    near(r.take(), 0.5);
  }
});

test('punish requires positive owned damage in an observed 15f recovery, once per move', () => {
  const poses = [
    { duration: 2, hitBoxes: [{}] },
    { duration: 18, hitBoxes: [] },
  ];
  const data = { actionSequences: () => ({ sequences: [{ poses }] }) };
  const active = state({}, { actionId: 306 }),
    tail = state({}, { actionId: 306, poseId: 1, poseFrame: 2, currentFrame: 3 });
  const r = shape(active, 0, rival, null, null, data);
  r.before(active);
  r.before(tail);
  event(r, tail, 0, 'hit', 1, 306);
  event(r, tail, 0, 'comboHit', 0, 300);
  near(r.take(), 0);
  for (let j = 0; j < 2; j++) {
    event(r, tail, 0, 'hit', 1, 306);
    event(r, tail, 0, 'comboHit', 100, 300);
  }
  near(r.take(), 0.15);
  const short = shape(active, 0, rival, null, null, data);
  short.before(active);
  tail.players[1].poseFrame = 5;
  short.before(tail);
  event(short, tail, 0, 'hit', 1, 306);
  event(short, tail, 0, 'comboHit', 100, 300);
  near(short.take(), 0);
});

test('noncombo blocked Youmu 521 remains punishable with an existing clone, including a restored window', () => {
  for (const clone of [0, 120])
    for (const cancel of [null, 602, 605]) {
      const s = state({ actionId: 521, mem: { 2262: clone } }, {}),
        r = shape(s, 1);
      r.before(s);
      event(r, s, 1, 'blockedContact', 1, 521);
      event(r, s, 1, 'blockedContact', 1, 521);
      if (cancel) {
        s.players[0].actionId = cancel;
        r.before(s);
      }
      event(r, s, 1, 'hit', 1, s.players[0].actionId);
      event(r, s, 1, 'comboHit', 300, 300);
      near(r.take(), cancel ? 0 : 0.15);
    }
  const s = state({ actionId: 521 }, {}),
    r = shape(s, 1, rival, { category: 'punish', tag: 'blocked_623c' });
  r.before(s);
  event(r, s, 1, 'hit', 1, 521);
  event(r, s, 1, 'comboHit', 120, 303);
  near(r.take(), 0.15);
  const confirm = state({ actionId: 521 }, { actionId: 50 }),
    c = shape(confirm, 1);
  c.before(confirm);
  event(c, confirm, 1, 'blockedContact', 1, 521);
  event(c, confirm, 1, 'hit', 1, 521);
  event(c, confirm, 1, 'comboHit', 150, 303);
  near(c.take(), 0);
});

test('combo limit pays once; drop requires a failed new attack; censor KO, knockdown, truncation and pre-existing limit', () => {
  const start = state({ actionId: 300, comboCount: 1 }, { actionId: 50, realLimit: 20 });
  const next = state({ actionId: 320, comboCount: 1 }, { actionId: 50, realLimit: 20 });
  for (const [victim, terminal, expected] of [
    [{ actionId: 0 }, false, -0.08],
    [{ actionId: 98 }, false, 0],
    [{ actionId: 0 }, true, 0],
  ]) {
    const r = shape(start);
    r.frame(start, next, false);
    r.frame(next, state({ actionId: 320 }, victim), terminal);
    near(r.take(), expected);
  }
  const single = shape(start);
  single.frame(start, state(), false);
  near(single.take(), 0);
  const limit = shape(start),
    max = state({ actionId: 300, comboCount: 2 }, { actionId: 50, realLimit: 100 });
  event(limit, max, 0, 'comboHit', 100, 300);
  limit.frame(start, max, false);
  limit.frame(max, max, false);
  near(limit.take(), 0.2);
  const restored = shape(max);
  restored.frame(max, max, false);
  near(restored.take(), 0);
  const killed = shape(start);
  killed.frame(start, next, false);
  const ko = state({ actionId: 320 }, { actionId: 0, hp: 0 });
  killed.frame(next, ko, true);
  assert.equal(killed.ledger.comboDrop[0].raw, 0);
});

test('clean_v2 only debits raw no-contact 603/604 on expiry, censors live objects and caps by episode', () => {
  const base = state(),
    cast = state({ actionId: 603 }),
    r = shape(base, 0, 'clean_v2');
  for (let i = 0; i < 5; i++) {
    r.frame(base, cast, false);
    r.frame(cast, base, false);
  }
  near(r.take(), -0.75);
  for (const kind of [
    'comboHit',
    'chip',
    'blockedContact',
    'projectileBlocked',
    'censored',
    'confirmed',
    'unresolvedObject',
  ]) {
    const s = state({}, kind === 'confirmed' ? { actionId: 50 } : {}),
      q = shape(s, 0, 'clean_v2');
    q.frame(s, cast, false);
    if (kind === 'unresolvedObject') {
      q.event({ side: 0, kind: 'spawn', actionId: 603, object: { manager: 0, handle: 16 } }, cast);
      const live = state();
      live.objectManagers = [{ slots: [{ handle: 16 }] }, { slots: [] }];
      q.frame(cast, live, false);
      q.frame(live, live, true);
    } else if (kind === 'censored') q.frame(cast, cast, true);
    else {
      if (kind !== 'confirmed')
        event(q, cast, ['comboHit', 'chip'].includes(kind) ? 0 : 1, kind, 100, 603);
      q.frame(cast, base, false);
    }
    near(q.take(), 0);
  }
});

test('profiles isolate micro shaping and reconcile named rewards with legacy telemetry channels', () => {
  const s = state({ actionId: 214, spirit: 200 }),
    clean = shape(s, 0, 'clean_v2');
  const totals = behaviorTotals(),
    observer = new BehaviorObserver(totals, 0, false);
  const normal = shape(s, 0, rival, null, observer);
  observer.begin();
  observer.discount = 1;
  for (let i = 0; i < 120; i++) {
    for (const r of [normal, clean]) {
      event(r, s, 0, 'projectileGrazed', 1, 501, { manager: 1, handle: i });
      r.frame(s, s, false);
    }
  }
  near(normal.take(), 0);
  near(clean.take(), -0.2);
  event(normal, s, 1, 'guardCrush');
  event(normal, s, 1, 'counterHit');
  const paid = normal.take();
  near(paid, 0.1);
  near(observer.rewards[rewardIndex.guardCrush], 0.2);
  near(observer.rewards[rewardIndex.counterTaken], -0.1);
  observer.finish(1, false, paid);
  const legacy = pressureReward(0, { graze: 0.8 });
  legacy.event({ side: 0, kind: 'projectileGrazed', object: { manager: 1, handle: 7 } });
  near(legacy.take(), 0.8);
  assert.equal(normalRewardTable.rawSpellWhiff[0], -0.25);
});

test('owned engine scores exactly one Iku return punish after both Youmu 623C block contacts', async () => {
  const { startMatch, loadMatchData } = await import('../battle/engine.mjs');
  const { replayStepper } = await import('../battle/advance-frame.mjs');
  const { createDefenseSparringAgent } = await import('./defense-sparring.mjs');
  const data = await loadMatchData([5, 13]),
    battle = startMatch(data, 5, 7, 14, 13);
  battle.players[0].positionX = 500;
  battle.players[1].positionX = 555;
  const bot = createDefenseSparringAgent({
    side: 1,
    charId: 13,
    data,
    rng: () => 0.4,
    profile: 'patient_punisher',
    normalPolicy: { word: () => 0 },
  });
  const r = shape(battle, 1, rival, null, null, data);
  let blocks = 0,
    hits = 0;
  const step = replayStepper(battle, data, {
    event(e) {
      r.event(e, battle);
      bot.event(e);
      if (e.side === 1 && e.actionId === 521 && e.kind === 'blockedContact') blocks++;
      if (e.side === 1 && e.actionId === 521 && e.kind === 'hit') hits++;
    },
  });
  for (let tick = 0; tick < 170; tick++) {
    r.before(battle);
    const before = {
      players: battle.players.map((p) => ({
        actionId: p.actionId,
        currentFrame: p.currentFrame,
        comboCount: p.comboCount,
        hp: p.hp,
        spirit: p.spirit,
        realLimit: p.realLimit,
      })),
    };
    step([8, 2, 74][tick] ?? 0, bot.word(battle));
    r.frame(before, battle, false);
  }
  assert.equal(blocks, 2);
  assert.equal(hits, 1);
  assert.equal(r.ledger.punish[0].raw, 1);
  near(r.ledger.punish[0].signed, 0.15);
});
