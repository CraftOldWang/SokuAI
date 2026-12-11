import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import {
  Eb as context,
  Ha as fighting,
  sa as setAction,
  ua as drawCard,
} from '../battle/game-rules.mjs';
import { pressureReward } from '../ml/pressure-reward.mjs';
import { BehaviorObserver, behaviorTotals, counterKeys } from '../ml/behavior-telemetry.mjs';
import { startYoumuDeckMatch } from '../ml/youmu-decks.mjs';

const data = await loadMatchData(5, 5);
const base = startMatch(data);

test('raw attack spells pay full on block and one quarter on a lucky hit, excluding clones and confirms', () => {
  const state = (id, foe) => ({ players: [{ characterId: 5, actionId: id }, { actionId: foe }] });
  for (const id of [602, 603, 604, 605])
    for (const [prior, after, kind, factor] of [
      [0, 150, 'blockedContact', 1],
      [0, 0, 'comboHit', 1],
      [0, 54, 'comboHit', 0.25],
      [145, 54, 'comboHit', 0],
      [50, 54, 'comboHit', 0],
    ]) {
      const shape = pressureReward(0, { rawAttackSpell: 0.4 });
      shape.event({ kind, side: kind === 'comboHit' ? 0 : 1, amount: 20, actionId: id });
      shape.frame(state(0, prior), state(id, after), true);
      assert.equal(shape.take(), (id === 603 || id === 604) && factor ? -0.4 * factor : 0);
    }
});

test('raw block removes the wasted spell discount and recovery confirmation uses the previous pose', () => {
  const poses = [
    { hitBoxes: [] },
    { hitBoxes: [{}] },
    { hitBoxes: [] },
    { hitBoxes: [], cancellable: true },
  ];
  const moves = { actionSequences: () => ({ sequences: [{ poses }] }), cardTable: () => new Map() };
  const state = (id, poseId, foe) => ({
    players: [
      { characterId: 5, actionId: id, positionX: 0, positionY: 0 },
      { characterId: 2, actionId: foe, sequenceId: 0, poseId, positionX: 120, positionY: 0 },
    ],
  });
  for (const [pose, coef, expected] of [
    [0, 0, -0.65],
    [0, 1, -2],
    [1, 1, -2],
    [2, 1, -0.65],
    [3, 1, -2],
  ]) {
    const shape = pressureReward(0, { wastedSpell: 1, rawAttackSpell: coef }, moves);
    shape.event({ kind: 'blockedContact', side: 1, actionId: 603 });
    shape.frame(state(0, pose, 300), state(603, 0, 150), true);
    assert.equal(shape.take(), expected);
  }
});

test('only the charged sequence pays the uncovered attempt cost, including on a hit', () => {
  for (const id of [302, 304])
    for (const seq of [0, 1]) {
      const state = (actionId, sequenceId, foe) => ({
        players: [{ characterId: 5, actionId, sequenceId }, { actionId: foe }],
      });
      const shape = pressureReward(0, { rawChargeAttempt: 0.07, uncoveredCharge: 0.1 });
      const start = state(0, 0, 0),
        active = state(id, seq, 0),
        end = state(0, 0, 50);
      shape.frame(start, active, false);
      shape.event({ side: 0, kind: 'comboHit', actionId: id, amount: 100 });
      shape.frame(active, end, true);
      assert.equal(shape.take(), seq ? -0.07 : 0);
    }
});

for (const [id, attack, wrongGuard] of [
  [302, 24, 10],
  [304, 26, 8],
]) {
  test(`charged ${id} uses the override only on its own instant crush`, () => {
    for (const bonus of [undefined, 0, 0.25]) {
      const shape = pressureReward(0, { guardCrush: 2, chargedGuardCrush: bonus });
      const counts = behaviorTotals(),
        observer = new BehaviorObserver(counts, 0, true);
      observer.begin();
      let state = startMatch(data);
      state.players[0].positionX = 1180;
      state.players[1].positionX = 1235;
      for (let tick = 0; tick < 65; tick++) {
        const next = advance(state, attack, wrongGuard, data, {
          stats: {
            event(e) {
              shape.event(e);
              observer.event(e, state);
            },
          },
        });
        shape.frame(state, next, false);
        observer.frame(state, next, false);
        state = next;
      }
      assert.equal(shape.totals.chargedGuardCrush, 1);
      assert.equal(shape.take(), bonus ?? 2);
      for (const key of [
        'chargedGuardCrush',
        id === 302 ? 'charged6ATotal' : 'charged3ATotal',
        id === 302 ? 'uncoveredCharged6A' : 'uncoveredCharged3A',
      ])
        assert.equal(counts[counterKeys.indexOf(key)], 1);
      const charged = {
        ...state,
        players: [{ ...state.players[0], actionId: id, sequenceId: 1 }, state.players[1]],
      };
      for (let i = 0; i < 3; i++) {
        shape.event({ side: 1, kind: 'guardCrush' });
        shape.event({
          side: 1,
          kind: 'blockedContact',
          actionId: 801,
          object: { manager: 0, handle: 42 },
        });
        shape.frame(charged, charged, false);
      }
      assert.equal(shape.totals.ordinaryGuardCrush, 3);
      assert.equal(shape.take(), 4); // One shared budget of three, including the charged contact.
    }
  });
}

test('limit waste uses the positive attack spend and the defender at frame start', () => {
  const counts = behaviorTotals(),
    observer = new BehaviorObserver(counts, 0, true);
  const shape = pressureReward(0, { limit100SpiritWaste: 0.3 }, undefined, observer);
  observer.begin();
  observer.discount = 1;
  for (const [move, limit, stun, amount, expected] of [
    [415, 100, 98, 100, true],
    [510, 110, 50, 100, true],
    [560, 100, 95, 200, true],
    [603, 100, 98, 100, false],
    [699, 100, 98, 100, false],
    [214, 100, 98, 100, false],
    [412, 99, 98, 100, false],
    [411, 100, 150, 100, false],
    [411, 100, 98, 0, false],
  ]) {
    const state = (realLimit, actionId) => ({
      players: [
        { characterId: 5, actionId: move },
        { realLimit, actionId },
      ],
    });
    const before = state(limit, stun),
      after = state(100, 98);
    const event = { kind: 'spiritSpent', side: 0, actionId: move, amount };
    shape.event(event);
    observer.event(event, before);
    shape.frame(before, after, false);
    observer.frame(before, after, false);
    assert.equal(shape.take(), expected ? -0.3 : 0);
  }
  assert.equal(counts[counterKeys.indexOf('limit100SpiritWaste')], 3);
});

test('Remilia rebound pays once on a clean hit or charges a reachable passive miss', () => {
  for (const [mode, expected] of [
    ['hit', 0.5],
    ['idle', -0.25],
    ['back', -0.25],
    ['attempt', 0],
    ['trade', 0],
    ['far', 0],
    ['otherChar', 0],
    ['truncated', 0],
    ['startup', 0],
    ['landing', -0.25],
  ]) {
    const counts = behaviorTotals(),
      observer = new BehaviorObserver(counts, 0, true);
    const shape = pressureReward(0, { remiliaReboundPunish: 0.5, remiliaReboundMiss: 0.25 });
    observer.begin();
    const move = mode === 'landing' || mode === 'startup' ? 560 : 564;
    const state = (self, opp) => ({
      players: [
        { characterId: 5, actionId: self, positionX: 100, positionY: 0 },
        {
          characterId: mode === 'otherChar' ? 0 : 6,
          actionId: opp,
          sequenceId: mode === 'landing' ? 5 : 0,
          positionX: mode === 'far' ? 910 : 230,
          positionY: 0,
        },
      ],
    });
    const action = mode === 'back' ? 5 : ['attempt', 'hit', 'trade'].includes(mode) ? 300 : 0;
    const step = (before, after, terminal = false) => {
      shape.frame(before, after, terminal);
      observer.frame(before, after, terminal);
    };
    step(state(0, 560), state(action, move));
    if (mode === 'hit' || mode === 'trade') {
      const events = [
        { side: 0, kind: 'hit', actionId: move },
        { side: 0, kind: 'comboHit', amount: 100 },
      ];
      if (mode === 'trade') events.push({ side: 1, kind: 'comboHit', amount: 100 });
      for (const e of events) {
        shape.event(e);
        observer.event(e);
      }
    }
    step(state(action, move), state(action, mode === 'truncated' ? move : 0), true);
    assert.equal(shape.take(), expected, mode);
    assert.equal(counts[counterKeys.indexOf('remiliaReboundPunish')], Number(expected > 0));
    assert.equal(counts[counterKeys.indexOf('remiliaReboundMiss')], Number(expected < 0));
  }
});

function trial(distance, side, coefficients, initial = structuredClone(base)) {
  let state = initial;
  state.players[0].positionX = 140;
  state.players[1].positionX = 140 + distance;
  const shaping = pressureReward(side, coefficients, data),
    events = [];
  let reward = 0;
  return {
    shaping,
    events,
    get reward() {
      return reward;
    },
    get state() {
      return state;
    },
    step(p1, p2) {
      const next = advance(state, p1, p2, data, {
        stats: {
          event(e) {
            events.push(e);
            shaping.event(e);
          },
        },
      });
      shaping.frame(state, next, next.matchState !== fighting);
      reward += shaping.take();
      state = next;
    },
  };
}

test('melee blocking earns credit while repeatedly blocking projectiles earns zero', () => {
  const melee = trial(55, 1, { block: 0.25 });
  const bullets = trial(200, 1, { block: 0.25 });
  for (let i = 0; i < 100; i++) {
    melee.step(i === 0 ? 18 : 0, 10);
    bullets.step(i % 2 ? 0 : 32, 8);
  }
  assert.equal(melee.shaping.totals.block, 1);
  assert.equal(melee.reward, 0.25);
  assert.ok(bullets.events.filter((e) => e.kind === 'projectileBlocked').length > 1);
  assert.equal(bullets.shaping.totals.block, 0);
  assert.equal(bullets.reward, 0);
});

test('a real projectile graze earns credit and an empty forward dash earns zero', () => {
  for (const shoot of [false, true]) {
    const run = trial(230, 1, { graze: 0.125 });
    for (let i = 0; i < 55; i++) run.step(shoot && i === 0 ? 40 : 0, i >= 12 ? 132 : 0);
    assert.equal(
      run.events.some((e) => e.kind === 'projectileGrazed' && e.side === 1),
      shoot,
    );
    const handles = new Set(
      run.events
        .filter((e) => e.kind === 'projectileGrazed' && e.side === 1)
        .map((e) => e.object.handle),
    );
    assert.equal(run.shaping.totals.graze, handles.size);
    assert.equal(run.reward, handles.size * 0.125);
  }
});

for (const spell of [202, 203, 204, 205])
  for (const result of ['whiff', 'hit', 'guard']) {
    if (spell === 205 && result !== 'whiff') continue;
    test(`real ${spell + 400} cast finishing with ${result}`, () => {
      const match = startYoumuDeckMatch(data, 7);
      const run = trial(result === 'whiff' ? 1000 : 43, 0, { wastedSpell: 5 }, match);
      const guard = result === 'guard' ? 8 : 0;
      const cost = data.cardTable(5).get(spell).cost;
      const player = run.state.players[0];
      const inDeck = player.deck.indexOf(spell);
      if (inDeck >= 0) player.deck.splice(inDeck, 1);
      player.deck.unshift(spell);
      for (let slot = 0; slot < cost; slot++) assert.ok(drawCard(context(match, data, {}), player));
      if (spell === 202 && result !== 'whiff') {
        // 602 is a setup spell. Leave the remaining 6B knives live for its cast.
        match.players[0].positionX = 400;
        match.players[1].positionX = 443;
        for (let frame = 0; frame < 22; frame++) run.step(frame === 0 ? 40 : 0, guard);
        const caster = run.state.players[0];
        if (caster.actionId === 401 && !caster.hitstop && !caster.collisionType) {
          setAction(context(run.state, data, {}), caster, 0);
        }
      }
      for (let frame = 0; frame < 12 && run.state.players[0].actionId !== spell + 400; frame++) {
        run.step(frame % 2 ? 0 : 512, guard);
      }
      assert.equal(run.state.players[0].actionId, spell + 400);
      const hp = run.state.players[1].hp;
      const castStart = run.events.length;
      let frames = 0;
      const casting = () =>
        run.state.players[0].actionId === spell + 400 && run.state.matchState === fighting;
      while (casting() && frames++ < 600) run.step(0, guard);
      assert.ok(!casting());
      if (result === 'hit') assert.ok(run.state.players[1].hp < hp);
      if (result === 'guard')
        assert.ok(
          run.events.slice(castStart).some((e) => e.kind === 'blockedContact' && e.side === 1),
        );
      if (result === 'whiff') {
        assert.equal(run.state.players[1].hp, 10000);
        assert.ok(!run.events.some((e) => e.kind === 'blockedContact' && e.side === 1));
      }
      const crushed = run.events
        .slice(castStart)
        .some((e) => e.kind === 'guardCrush' && e.side === 1);
      const scale =
        [202, 205].includes(spell) || result === 'hit' || crushed
          ? 0
          : result === 'guard'
            ? 0.65
            : 1;
      assert.equal(run.shaping.totals.wastedSpell, Number(scale > 0));
      assert.equal(run.reward, scale ? -cost * scale : 0);
    });
  }

test('pressure shaping caps distinct grazes and cost-scaled whiffs across rounds', () => {
  const shaping = pressureReward(0, { graze: 1, wastedSpell: 1 });
  for (let handle = 0; handle < 26; handle++) {
    const graze = { side: 0, kind: 'projectileGrazed', object: { manager: 1, handle } };
    shaping.event(graze);
    shaping.event(graze);
  }
  shaping.event({ side: 0, kind: 'projectileGrazed', object: { manager: 0, handle: 100 } });
  assert.equal(shaping.totals.graze, 26);
  assert.equal(shaping.take(), 25);
  const state = (actionId, cards = []) => ({
    players: [{ characterId: 5, actionId, hand: { cards } }, { hp: 10000 }],
  });
  for (let i = 0; i < 7; i++) shaping.frame(state(0, [{ id: 203, cost: 2 }]), state(603), true);
  shaping.frame(state(0), state(690), true); // System action outside the spell range.
  assert.equal(shaping.totals.wastedSpell, 7);
  assert.ok(Math.abs(shaping.take() + 2.4) < 1e-12);
});

test('offensive spells distinguish whiff, blocked chip, crush and real hitstun', () => {
  for (const actionId of [603, 604, 620])
    for (const knockdown of [89, 95, 96, 97, 98]) {
      const state = (move, hp = 10000, defender = 0) => ({
        players: [
          { characterId: 5, actionId: move, hand: { cards: [{ id: actionId - 400, cost: 4 }] } },
          { actionId: defender, hp },
        ],
      });
      for (const [events, hp, defender, scale] of [
        [[], 10000, 0, 1],
        [['blockedContact'], 10000, 150, 0.65],
        [['blockedContact', 'guardCrush'], 10000, 145, 0],
        [['blockedContact', 'chip'], 9999, 150, 0.65],
        [['comboHit'], 9999, knockdown, 0],
      ]) {
        const shaping = pressureReward(0, { wastedSpell: 5 });
        shaping.frame(state(304), state(actionId), false);
        for (const kind of events)
          shaping.event({
            kind,
            actionId,
            amount: 1,
            side: ['comboHit', 'chip'].includes(kind) ? 0 : 1,
          });
        shaping.frame(state(actionId), state(0, hp, defender), false);
        assert.equal(shaping.take(), scale ? -4 * scale : 0);
      }
    }
});
