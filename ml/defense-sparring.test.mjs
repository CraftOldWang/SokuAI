import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { isolateLua, trainingOpponents } from '../battle/god-ai.mjs';
import { top10 } from '../analysis/pressure/training-snapshot-pool.mjs';
import { makeRng } from './policy-runtime.mjs';
import { createDefenseSparringAgent } from './defense-sparring.mjs';
import { pressureReward } from './pressure-reward.mjs';
import { specialistDrill } from './specialist-drill.mjs';
import { Eb as context, sa as setAction, ua as drawCard } from '../battle/game-rules.mjs';
import { startYoumuDeckMatch } from './youmu-decks.mjs';

const characters = [...top10, 13];
const data = await loadMatchData(characters);
function start(id, distance = 55) {
  const state = startMatch(data, 5, 7, 14, id);
  state.players[0].positionX = 500;
  state.players[1].positionX = 500 + distance;
  return state;
}
function agent(id, profile) {
  return createDefenseSparringAgent({ side: 1, charId: id, data, rng: makeRng(37), profile });
}

function groundedGuardFixture(char = 7, mirrored = false) {
  let state = start(char);
  state.players[0].positionX = mirrored ? 50 : 1230;
  state.players[1].positionX = mirrored ? 105 : 1175;
  const guardWord = mirrored ? 10 : 6;
  for (let i = 0; i < 40; i++) {
    state = advance(state, i === 0 ? 18 : 0, guardWord, data, {});
    if (state.players[1].actionId >= 150 && state.players[1].actionId <= 157) return state;
  }
  assert.fail('2A failed to enter grounded guard');
}

test('normal styles dispatch literal 2DD and motion-28 in both facings, then release offense', () => {
  for (const mirrored of [true, false])
    for (const [profile, id] of [
      ['be_2dd_escaper', 220],
      ['hj_28_escaper', 208],
    ]) {
      let state = groundedGuardFixture(7, mirrored),
        callbacks = 0,
        escapeAt = null;
      const words = [],
        events = [];
      const normalPolicy = {
        word(s) {
          callbacks++;
          return s.players[1].prevWord & 16 ? 0 : 16;
        },
      };
      const bot = createDefenseSparringAgent({
        side: 1,
        charId: 7,
        data,
        rng: () => 0.1,
        profile,
        normalPolicy,
      });
      for (let i = 0; i < 120; i++) {
        const w = bot.word(state);
        words.push(w);
        state = advance(state, 0, w, data, {
          stats: {
            event(e) {
              bot.event(e);
              events.push(e);
            },
          },
        });
        if (state.players[1].actionId === id && escapeAt === null) escapeAt = i;
        if (escapeAt !== null && callbacks > 0) break;
      }
      assert.ok(escapeAt !== null, profile + ' movement was not accepted');
      if (id === 220) {
        assert.ok(events.some((e) => e.side === 1 && e.kind === 'borderEscape'));
        assert.deepEqual(words.slice(escapeAt - 2, escapeAt + 1), [130, 2, 130]);
      } else {
        assert.deepEqual(words.slice(escapeAt - 1, escapeAt + 1), [2, 1]);
        assert.ok(!words.slice(0, escapeAt + 1).some((w) => w & 128));
      }
      assert.ok(callbacks > 0);
    }
});

test('masher counterpokes after a guard exit and patient waits on the same safe opening', () => {
  for (const style of ['masher', 'patient_punisher']) {
    let state = groundedGuardFixture(7, true),
      jab = false;
    const bot = createDefenseSparringAgent({
      side: 1,
      charId: 7,
      data,
      rng: () => 0.4,
      profile: style,
      normalPolicy: { word: () => 0 },
    });
    const held = state.players[1].actionId;
    // Isolate a neutral frame following the guard exit from the attacker's recovery.
    setAction(context(state, data, {}), state.players[0], 0);
    assert.equal(state.players[1].actionId, held);
    for (let i = 0; i < 90; i++) {
      state = advance(state, 0, bot.word(state), data, {
        stats: {
          event(e) {
            bot.event(e);
          },
        },
      });
      jab ||= state.players[1].actionId >= 300 && state.players[1].actionId < 400;
    }
    assert.equal(jab, style === 'masher');
  }
});

test('2DD escaper retains guard on wrong block and 28 escaper keeps D released', () => {
  for (const profile of ['be_2dd_escaper', 'hj_28_escaper']) {
    const state = start(7, 55),
      bot = createDefenseSparringAgent({ side: 1, charId: 7, data, rng: () => 0.1, profile });
    setAction(context(state, data, {}), state.players[1], 159);
    const word = bot.word(state);
    assert.equal(word & 128, 0);
    assert.ok(word & 8);
  }
});

test('patient waits for both 623C blocks, punishes recovery, then returns the confirmed string', () => {
  let state = start(13),
    returned = false,
    blocks = 0,
    punish = 0;
  const bot = createDefenseSparringAgent({
    side: 1,
    charId: 13,
    data,
    rng: () => 0.4,
    profile: 'patient_punisher',
    normalPolicy: {
      word(s) {
        if (s.players[0].actionId >= 50 && s.players[0].actionId <= 99) returned = true;
        return 0;
      },
    },
  });
  for (let i = 0; i < 170; i++) {
    state = advance(state, [8, 2, 74][i] ?? 0, bot.word(state), data, {
      stats: {
        event(e) {
          bot.event(e);
          if (e.side === 1 && e.kind === 'blockedContact' && e.actionId === 521) blocks++;
          if (e.side === 1 && e.kind === 'hit' && e.actionId === 521) punish++;
        },
      },
    });
  }
  assert.equal(blocks, 2);
  assert.equal(punish, 1);
  assert.ok(returned);
});

test('adaptive style switches once after getting caught, reports the frame, and resets reproducibly', () => {
  const switches = [];
  const bot = createDefenseSparringAgent({
    side: 1,
    charId: 7,
    data,
    rng: () => 0.1,
    profile: 'adaptive_switcher',
    onStyleSwitch: (s) => switches.push(s),
    normalPolicy: { word: () => 0 },
  });
  let state = start(7);
  assert.equal(bot.currentStyle(), 'masher');
  for (let i = 0; i < 120; i++) {
    const word = bot.word(state);
    state = advance(state, i % 2 === 0 && i < 12 ? 16 : 0, i < 18 ? 0 : word, data, {
      stats: {
        event(e) {
          bot.event(e);
        },
      },
    });
  }
  assert.equal(switches.length, 1);
  assert.equal(switches[0].reason, 'caught');
  assert.equal(switches[0].from, 'masher');
  assert.equal(switches[0].to, bot.currentStyle());
  assert.ok(switches[0].frame > 0);
  bot.reset(() => 0.1);
  assert.equal(bot.currentStyle(), 'masher');
});

test('wakeup mix commits to a forward roll, back roll, neutral guard or wakeup attack', () => {
  for (const [choice, expected] of [
    [0, 197],
    [1, 198],
    [2, 199],
    [3, 301],
    [4, 311],
    [5, 521],
  ]) {
    let state = start(5, 160);
    setAction(context(state, data, {}), state.players[1], 98);
    const bot = createDefenseSparringAgent({
      side: 1,
      charId: 5,
      data,
      rng: () => (choice + 0.5) / 6,
      profile: { wakeupMix: true, mash: 0 },
    });
    const actions = new Set();
    for (let tick = 0; tick < 120; tick++) {
      state = advance(state, 0, bot.word(state), data, {});
      actions.add(state.players[1].actionId);
    }
    assert.ok(actions.has(expected), `wakeup ${choice}: ${[...actions]}`);
    if (choice >= 2) assert.ok(actions.has(199));
    if (choice === 2) assert.ok(![...actions].some((id) => id >= 300));
  }
});

test('optional pressure punish dashes into far 2A recovery and interrupts 66A startup', () => {
  for (const [move, distance] of [
    [311, 195],
    [305, 55],
  ])
    for (const enabled of [true, false]) {
      let state = start(5, distance);
      setAction(context(state, data, {}), state.players[0], move);
      const bot = agent(5, { accuracy: 1, mash: 0, punish: 0, escape: 0, whiffPunish: enabled });
      let hit = false,
        dash = false;
      for (let tick = 0; tick < 36; tick++) {
        state = advance(state, 0, bot.word(state), data, {
          stats: {
            event(e) {
              if (e.kind === 'hit' && e.side === 1 && e.actionId === move) hit = true;
            },
          },
        });
        dash ||= state.players[1].actionId === 200;
      }
      assert.equal(hit, enabled, `move ${move}, enabled ${enabled}`);
      if (move === 311) assert.equal(dash, enabled);
    }
});
for (const id of characters)
  test('character ' + id + ' approaches and lands a gap jab', () => {
    const bot = agent(id, { mash: 1, escape: 0 });
    let state = start(id, 320);
    assert.equal(bot.word(state), 4);
    state = start(id);
    bot.reset(makeRng(19));
    for (let t = 0; t < 30 && state.players[0].hp === 10000; t++)
      state = advance(state, 0, bot.word(state), data, {});
    assert.ok(state.players[0].hp < 10000);
  });

// The first guard is scripted to isolate the branch. After contact the
// defender plays live inputs, and every cancel uses the real input parser.
function pressureTrial({
  char = 5,
  x = 1165,
  distance,
  first = 0,
  guard = 8,
  motion,
  air = false,
  seed,
  spirit,
  profile = {},
}) {
  let state = start(char, distance);
  state.players[0].positionX = air ? 500 : x;
  state.players[1].positionX = Math.min(1240, state.players[0].positionX + distance);
  if (spirit !== undefined) state.players[1].spirit = spirit;
  if (motion[2] === 72 || motion[2] === 40) state.players[0].mem[1740] = 1; // learned alternate 236 skill, card 108
  const bot = createDefenseSparringAgent({
    side: 1,
    charId: char,
    data,
    rng: makeRng(seed * 7919),
    profile: { accuracy: 1, mash: 0, escape: 0, ...profile },
  });
  const actions = new Set(),
    events = [];
  let contact = -1,
    guardAction,
    guardExit = -1,
    followupBlock = -1;
  for (let tick = 0; tick < 155; tick++) {
    let attack = motion[tick] ?? 0;
    if (first)
      attack =
        air && tick === 0
          ? 1
          : tick === (air ? 16 : 0)
            ? first
            : contact >= 0
              ? (motion[tick - contact - 1] ?? 0)
              : 0;
    const word = bot.word(state);
    const previous = state.players[1].actionId;
    state = advance(
      state,
      attack,
      first && contact < 0 ? (air && tick === 0 ? 1 : guard) : word,
      data,
      {
        stats: {
          event(e) {
            bot.event(e);
            events.push(e);
            if (contact < 0 && e.side === 1 && e.kind === 'blockedContact') contact = tick;
            if (e.side === 1 && e.kind === 'projectileBlocked' && followupBlock < 0)
              followupBlock = tick;
          },
        },
      },
    );
    if (contact === tick) guardAction = state.players[1].actionId;
    if (
      contact >= 0 &&
      guardExit < 0 &&
      previous >= 150 &&
      previous <= 166 &&
      (state.players[1].actionId < 150 || state.players[1].actionId > 166)
    )
      guardExit = tick;
    actions.add(state.players[1].actionId);
    if (
      contact >= 0 &&
      tick - contact > 10 &&
      state.players[0].actionId === 0 &&
      state.players[1].actionId < 6
    )
      break;
  }
  return { actions, events, guardAction, guardExit, followupBlock };
}

const hitMove = (result, id) =>
  result.events.some((e) => e.kind === 'hit' && e.side === 1 && e.actionId === id);
const grazed = (result) => result.events.some((e) => e.side === 1 && e.kind === 'projectileGrazed');

function aaaBulletTrial(char, seed, handSize = 0, cardId = 101) {
  let state = handSize ? startYoumuDeckMatch(data, seed, {}, char) : start(char);
  const defender = state.players[1];
  Object.assign(state.players[0], { positionX: 1040 });
  Object.assign(defender, { positionX: 1095 });
  if (handSize) {
    defender.deck = [cardId, ...Array(19).fill(12)];
    for (let slot = 0; slot < handSize; slot++)
      assert.ok(drawCard(context(state, data, {}), defender));
  }
  const bot = createDefenseSparringAgent({
    side: 1,
    charId: char,
    data,
    rng: makeRng(seed * 7919),
    profile: { mash: 0, escape: 0, accuracy: 1 },
  });
  const events = [],
    actions = new Set(),
    attackerActions = new Set();
  let card = false,
    used = false;
  for (let tick = 0; tick < 130; tick++) {
    const attacker = state.players[0];
    const bullet = attacker.actionId === 321 && attacker.collisionType !== 0;
    const attack = bullet ? 40 : !attackerActions.has(401) && tick % 2 === 0 ? 16 : 0;
    const word = bot.word(state);
    card ||= word === 512;
    state = advance(state, attack, attackerActions.has(401) ? word : 8, data, {
      stats: {
        event(e) {
          bot.event(e);
          events.push(e);
        },
      },
    });
    actions.add(state.players[1].actionId);
    attackerActions.add(state.players[0].actionId);
    used ||= actions.has(520) || actions.has(607);
  }
  assert.ok(
    [300, 320, 321, 401].every((action) => attackerActions.has(action)),
    [...attackerActions].join(','),
  );
  return { events, actions, card, used };
}

test('AAA into 6B is answered with forward graze or Youmu 623C', (t) => {
  let dash = 0,
    dp = 0,
    punish = 0;
  for (let seed = 1; seed <= 30; seed++) {
    const iku = aaaBulletTrial(13, seed),
      mirror = aaaBulletTrial(5, seed);
    dash += Number(iku.actions.has(200));
    dp += Number(mirror.actions.has(521));
    punish += Number(hitMove(iku, 401) || hitMove(mirror, 401));
  }
  t.diagnostic(`${dash}/30 Iku dashes, ${dp}/30 mirror DPs, ${punish}/30 seeds with a punish`);
  assert.ok(dash >= 22 && dp >= 7 && punish >= 15);
});

test('affordable slot-zero reversal card is used at a realistic rate', (t) => {
  let attempts = 0,
    used = 0;
  for (let seed = 1; seed <= 50; seed++) {
    const affordable = aaaBulletTrial(5, seed, 1);
    attempts += Number(affordable.card);
    used += Number(affordable.card && affordable.used);
    assert.equal(aaaBulletTrial(5, seed, 3, 207).card, false);
  }
  t.diagnostic(`${attempts}/50 activation attempts, ${used}/50 skill actions`);
  assert.ok(attempts >= 12 && attempts <= 30 && used === attempts);
  let ikuCasts = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const iku = aaaBulletTrial(13, seed, 4, 207);
    ikuCasts += Number(iku.card && iku.actions.has(607));
  }
  assert.ok(ikuCasts >= 2);
});

test('every sparring character can punish and land two follow-ups after 623C', () => {
  for (const char of characters) {
    const result = pressureTrial({
      char,
      distance: 55,
      motion: [8, 2, 74],
      seed: 1,
      profile: { punish: 1 },
    });
    assert.ok(hitMove(result, 521), `character ${char} recovery punish`);
    assert.equal(
      result.events.filter((e) => e.kind === 'comboHit' && e.side === 1).length,
      3,
      `character ${char} conversion`,
    );
  }
});

for (const char of [5, 13])
  test(`blocked 623C recovery gives character ${char} a full jab conversion`, (t) => {
    let punished = 0,
      chains = 0;
    for (let seed = 1; seed <= 24; seed++) {
      const result = pressureTrial({ char, distance: 55, motion: [8, 2, 74], seed });
      assert.equal(
        result.events.filter(
          (e) => e.kind === 'blockedContact' && e.side === 1 && e.actionId === 521,
        ).length,
        2,
      );
      punished += Number(hitMove(result, 521));
      chains += Number(
        result.events.filter((e) => e.kind === 'comboHit' && e.side === 1).length >= 3,
      );
    }
    t.diagnostic(`${punished}/24 recovery punishes, ${chains}/24 with at least three hits`);
    assert.ok(punished >= 22 && chains >= 22);
  });

test('236C is grazed across real guard exits and held on continuous guard', (t) => {
  let dash = 0,
    punish = 0,
    graze = 0;
  for (let seed = 1; seed <= 24; seed++) {
    const result = pressureTrial({
      x: 1140,
      distance: 95,
      first: 18,
      guard: 10,
      motion: [2, 10, 72],
      seed,
    });
    assert.equal(result.guardAction, 155);
    dash += Number(result.actions.has(200));
    punish += Number(hitMove(result, 511));
    graze += Number(grazed(result));
  }
  t.diagnostic(`${dash}/24 forward dashes, ${graze}/24 grazes, ${punish}/24 recovery punishes`);
  assert.ok(dash >= 22 && punish >= 20 && graze >= 20);
  let tight = 0;
  for (const [first, guard, distance] of [
    [18, 8, 60],
    [26, 8, 60],
    [24, 10, 95],
  ]) {
    const result = pressureTrial({ x: 1140, distance, first, guard, motion: [2, 10, 72], seed: 1 });
    assert.ok(result.guardAction >= 159);
    if (
      result.followupBlock >= 0 &&
      (result.guardExit < 0 || result.followupBlock <= result.guardExit)
    ) {
      tight++;
      assert.ok(
        !result.actions.has(200) && !result.events.some((e) => e.kind === 'hit' && e.side === 0),
      );
    } else assert.ok(result.guardExit >= 0 && (grazed(result) || hitMove(result, 511)));
  }
  assert.ok(tight > 0);
});

test('236B is consistently checked when far 2A leaves a guard exit gap', (t) => {
  let checks = 0;
  for (let seed = 1; seed <= 24; seed++) {
    const result = pressureTrial({
      x: 1140,
      distance: 95,
      first: 18,
      guard: 10,
      motion: [2, 10, 40],
      seed,
    });
    assert.equal(result.guardAction, 155);
    checks += Number(result.actions.has(200));
  }
  t.diagnostic(`${checks}/24 forward dashes`);
  assert.ok(checks >= 22);
});

test('236B stays on guard when a wrong-block 3A connects without a gap', () => {
  const result = pressureTrial({
    x: 1140,
    distance: 60,
    first: 26,
    guard: 8,
    motion: [2, 10, 40],
    seed: 1,
  });
  assert.ok(result.guardAction >= 159 && result.followupBlock > 0);
  assert.ok(result.guardExit > result.followupBlock);
  assert.ok(!result.actions.has(200) && !grazed(result));
});

test('22B after a correct normal or projectile guard is escaped and punished', (t) => {
  for (const [first, distance, guard] of [
    [18, 70, 10],
    [32, 115, 8],
  ]) {
    let escaped = 0,
      punished = 0;
    for (let seed = 1; seed <= 24; seed++) {
      const result = pressureTrial({ distance, first, guard, motion: [2, 0, 34], seed });
      assert.ok(result.guardAction >= 150 && result.guardAction <= 157);
      escaped += Number(
        result.actions.has(200) || result.actions.has(223) || result.actions.has(224),
      );
      punished += Number(hitMove(result, 560));
    }
    t.diagnostic(`opening ${first}: ${escaped}/24 escapes, ${punished}/24 recovery punishes`);
    assert.ok(escaped >= 17 && escaped <= 22 && punished >= 16);
  }
  const wrong = pressureTrial({
    x: 1140,
    distance: 65,
    first: 18,
    guard: 8,
    motion: [2, 0, 34],
    seed: 1,
    profile: { graze: 1 },
  });
  assert.ok(wrong.guardAction >= 159);
  assert.ok(
    wrong.events.some((e) => e.side === 1 && e.kind === 'blockedContact' && e.actionId === 899),
  );
  assert.ok(![200, 223, 224].some((id) => wrong.actions.has(id)));
  const crush = pressureTrial({
    x: 1140,
    distance: 65,
    first: 18,
    guard: 8,
    motion: [2, 0, 34],
    seed: 1,
    spirit: 250,
    profile: { graze: 1 },
  });
  assert.ok(crush.actions.has(143));
  assert.ok(crush.events.some((e) => e.side === 1 && e.kind === 'guardCrush'));
});

test('air guard into j.6C gets a graze escape after guard exits', (t) => {
  let escaped = 0,
    punished = 0;
  for (let seed = 1; seed <= 24; seed++) {
    const result = pressureTrial({ distance: 85, first: 24, motion: [72], air: true, seed });
    assert.equal(result.guardAction, 158);
    escaped += Number([202, 203, 214, 225, 226].some((id) => result.actions.has(id)));
    assert.ok(result.guardExit > 0);
    punished += Number(
      grazed(result) ||
        result.events.some((e) => e.kind === 'comboHit' && e.side === 1 && e.actionId === 306),
    );
  }
  t.diagnostic(`${escaped}/24 airborne escapes, ${punished}/24 grazes or damaging j.A counters`);
  assert.ok(escaped >= 22 && punished >= 22);
});

test('seeded mixup reads produce real correct guards and wrong-block events', (t) => {
  const bot = agent(5, { mash: 0, escape: 0, punish: 0 });
  const base = start(5);
  function trials() {
    bot.reset(makeRng(12345));
    const result = [];
    for (let i = 0; i < 100; i++) {
      let state = base,
        wrong = false;
      bot.reset();
      const opts = {
        stats: {
          event(e) {
            if (e.side === 1 && e.kind === 'wrongblock') wrong = true;
          },
        },
      };
      for (let tick = 0; tick < 35; tick++) {
        state = advance(state, tick === 0 ? [18, 26, 24][i % 3] : 0, bot.word(state), data, opts);
        if (state.players[1].actionId >= 150 && state.players[1].actionId <= 166) break;
      }
      assert.ok(state.players[1].actionId >= 150 && state.players[1].actionId <= 166);
      result.push(wrong);
    }
    return result;
  }
  const results = trials();
  assert.deepEqual(results, trials());
  const wrong = results.filter(Boolean).length;
  assert.ok(wrong >= 6 && wrong <= 18, 'wrong blocks: ' + wrong);
  t.diagnostic(wrong + ' wrong blocks in 100 seeded mixups');
});

test('a whiffed 6A is punished on recovery with ordinary gap mashing disabled', () => {
  const bot = agent(5, { mash: 0, punish: 1, escape: 0 });
  let state = start(5, 280),
    active = false,
    punished = false;
  for (let tick = 0; tick < 65 && !punished; tick++) {
    const p = state.players[0];
    const poses = data.actionSequences(5, p.actionId).sequences[p.sequenceId].poses;
    const box = p.actionId === 302 && poses[p.framePoseId ?? p.poseId].hitBoxes.length > 0;
    // Move into jab range just after the whiff, isolating the recovery read.
    if (active && !box && p.actionId === 302) state.players[1].positionX = p.positionX + 55;
    active ||= box;
    state = advance(state, tick === 0 ? 24 : 0, bot.word(state), data, {
      stats: {
        event(e) {
          if (e.side === 1 && e.kind === 'hit' && e.actionId === 302) punished = true;
        },
      },
    });
  }
  assert.ok(punished);
});

test('after blocked 2A the same jab loses to a frame trap and stuffs a delayed 6A', () => {
  let blocked = start(7);
  blocked.players[0].positionX = 1185;
  blocked.players[1].positionX = 1235;
  for (let f = 0; f < 30 && blocked.players[1].actionId < 150; f++) {
    blocked = advance(blocked, f === 0 ? 18 : 0, 10, data, {});
  }
  assert.ok(blocked.players[1].actionId >= 150);
  for (const [delay, attacker, victimMove] of [
    [1, 0, 303],
    [18, 1, 302],
  ]) {
    const bot = agent(7, { mash: 1, punish: 1, escape: 0, accuracy: 1 });
    let state = blocked;
    const counters = [];
    const stats = {
      event(e) {
        if (e.kind === 'counterHit') counters.push([e.side, e.actionId]);
      },
    };
    for (let f = 1; f < 50 && !counters.length; f++) {
      state = advance(state, f === delay ? 24 : 0, bot.word(state), data, { stats });
    }
    assert.deepEqual(counters, [[attacker, victimMove]]);
  }
});

test('low spirit enters high jump from neutral and border escape from guardstun', () => {
  for (const block of [false, true]) {
    let state = start(7);
    if (block) {
      for (let f = 0; f < 20 && state.players[1].actionId < 150; f++)
        state = advance(state, f ? 0 : 18, 10, data, {});
      assert.ok(state.players[1].actionId >= 150);
    }
    state.players[1].spirit = 350;
    const bot = agent(7, { escape: 1 });
    let activated = false;
    for (let f = 0; f < 50 && !activated; f++) {
      state = advance(state, 0, bot.word(state), data, {});
      const id = state.players[1].actionId;
      activated = block ? id === 220 || id === 224 : id >= 208 && id <= 212;
    }
    assert.ok(activated, 'escape from ' + (block ? 'guard' : 'neutral'));
  }
});

test('Lua step failure is quarantined once for either VM error path', () => {
  assert.ok(!trainingOpponents.some((o) => o.id === '00_reimuEX1_main'));
  for (const throws of [true, false]) {
    let calls = 0;
    const errors = [],
      warnings = [];
    const safe = isolateLua(
      {
        errors,
        word() {
          calls++;
          if (throws) throw new RangeError('Maximum call stack size exceeded');
          errors.push('Lua runtime error');
          return 16;
        },
      },
      1,
      'test',
      (message) => warnings.push(message),
    );
    const state = start(5);
    assert.equal(safe.word(state), 10);
    state.players[1].positionX = 300;
    assert.equal(safe.word(state), 6);
    assert.equal(calls, 1);
    assert.equal(safe.warningCount, 1);
    assert.equal(warnings.length, 1);
  }
});

test('pressure rewards count the correct side and cap episode credit', () => {
  const r = pressureReward(1, {
    guardCrush: 1,
    spiritDamage: 0.001,
    escapeCatch: 2,
    counterHit: 0.25,
  });
  r.event({ side: 1, kind: 'spiritBlocked', amount: 500 });
  r.event({ side: 0, kind: 'spiritBlocked', amount: 1500 });
  r.event({ side: 0, kind: 'guardCrush' });
  r.event({ side: 1, kind: 'counterHit' });
  r.event({ side: 1, kind: 'hit', actionId: 209 });
  assert.equal(r.take(), 4.25);
  r.event({ side: 0, kind: 'spiritBlocked', amount: 200 });
  assert.equal(r.take(), 0);
});

test('iron turtle guards low/high mixups and stays put at range', (t) => {
  const bot = agent(5, 'iron_turtle'),
    base = start(5);
  assert.equal(bot.word(start(5, 400)), 8);
  let wrong = 0,
    guards = 0;
  for (let i = 0; i < 200; i++) {
    bot.reset();
    let state = base;
    const stats = {
      event(e) {
        if (e.side === 1 && e.kind === 'wrongblock') wrong++;
      },
    };
    for (let f = 0; f < 35; f++) {
      state = advance(state, f === 0 ? [18, 26, 24][i % 3] : 0, bot.word(state), data, { stats });
      if (state.players[1].actionId >= 150 && state.players[1].actionId <= 166) {
        guards++;
        break;
      }
    }
  }
  assert.ok(guards - wrong >= 192 && wrong > 0, JSON.stringify({ guards, wrong }));
  t.diagnostic(guards - wrong + ' correct guards, ' + wrong + ' wrong blocks in 200 seeded mixups');
});

test('tech reactive takes the first legal air tech and selects all three responses', () => {
  const outcomes = new Set(),
    directions = new Set();
  const base = start(5);
  for (let seed = 1; seed < 100; seed++) {
    const bot = createDefenseSparringAgent({
      side: 1,
      charId: 5,
      data,
      rng: makeRng(seed * 7919),
      profile: 'tech_reactive',
    });
    let state = structuredClone(base);
    const q = state.players[1];
    q.positionY = 220;
    setAction(context(state, data, {}), q, 71);
    q.untech = 1;
    q.realLimit = 45;
    state = advance(state, 0, bot.word(state), data, {});
    assert.equal(state.players[1].untech, 0);
    assert.equal(state.players[1].actionId, 71);
    state = advance(state, 0, bot.word(state), data, {});
    directions.add(state.players[1].actionId);
    let attacked = false;
    for (let t = 0; t < 45 && state.players[1].positionY > 0; t++) {
      const word = bot.word(state);
      state = advance(state, 0, word, data, {});
      const id = state.players[1].actionId;
      if (id === 306 || id === 404 || id === 414) {
        outcomes.add(id === 306 ? 'A' : 'bullet');
        attacked = true;
        break;
      }
      if (word === 8 || word === 4) {
        outcomes.add('guard');
        attacked = true;
        break;
      }
    }
    assert.ok(attacked);
  }
  assert.deepEqual(directions, new Set([180, 181]));
  assert.deepEqual(outcomes, new Set(['A', 'bullet', 'guard']));
});

test('blocked 5B volleys grind through iron turtle spirit and trigger a guard crush', () => {
  const bot = agent(2, 'iron_turtle'),
    reward = pressureReward(0, { guardCrush: 2 });
  let state = start(2);
  state.players[0].positionX = 1150;
  state.players[1].positionX = 1235;
  state.players[1].spirit = 250;
  for (let f = 0; f < 150 && !reward.totals.guardCrush; f++) {
    state = advance(state, f % 2 ? 0 : 32, bot.word(state), data, { stats: reward });
  }
  assert.ok(reward.totals.spiritDamage >= 250);
  assert.equal(reward.totals.guardCrush, 1);
  assert.equal(reward.take(), 2);
});

test('specialist bonuses require a real tech or an untraded hit on original recovery', () => {
  const state = (frame, id) => ({
    frame,
    players: [
      {},
      { actionId: id, currentFrame: frame, positionY: 90, realLimit: 40, untech: 0, hp: 5000 },
    ],
  });
  const hit = (drill, id, side = 0) => {
    drill.event({ kind: 'hit', side, actionId: id });
    drill.event({ kind: 'comboHit', side, amount: 250 });
  };
  for (const age of [1, 45, 46]) {
    const drill = specialistDrill(state(0, 71), 0, 'tech_catch', { techCatchBonus: 3 });
    drill.tick(state(0, 71), state(1, 181));
    hit(drill, 306);
    assert.equal(drill.tick(state(age, 306), state(age + 1, 71)), age <= 45 ? 3 : 0);
    hit(drill, 71);
    assert.equal(drill.tick(state(age + 1, 71), state(age + 2, 71)), 0);
  }
  for (const [age, trade, expected] of [
    [35, false, 2],
    [36, false, 0],
    [1, true, 0],
  ]) {
    const drill = specialistDrill(state(0, 302), 0, 'whiff_punish', { punishBonus: 2 });
    hit(drill, 302);
    if (trade) hit(drill, 300, 1);
    assert.equal(drill.tick(state(age - 1, 302), state(age, 71)), expected);
  }
  const drill = specialistDrill(state(0, 302), 0, 'whiff_punish', { punishBonus: 2 });
  drill.tick(state(0, 302), state(1, 0));
  hit(drill, 302);
  assert.equal(drill.tick(state(1, 0), state(2, 71)), 0);
});
