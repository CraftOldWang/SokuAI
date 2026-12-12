// 验证陪练的防守、蓄力和擦弹行为，以及双方伤害和压制奖励的结算。
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { forensicExtension } from '../../ml/eval/audits/forensic-extension.ts';
import { sha256, verifyGrpoRows } from '../../scenarios/snapshots/provenance.ts';
import { extractOkizeme } from '../../ml/datasets/snapshots/extract-okizeme-snapshots.ts';
import { createEpisodeSampler } from '../../env/reset/sampler.ts';
import { loadTrainingPool } from '../../ml/datasets/snapshots/training-snapshot-pool.ts';
import { drillWitness } from '../../ml/datasets/snapshots/drill-witness.ts';
import { remilia22bOpponent } from '../../scenarios/drills/specialist-drill.ts';
import { readShort as short } from '../../battle/queries/replay.ts';
import { createComboDrill } from '../../scenarios/drills/combo-drill.ts';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';
import { drillIndex, retainedDrills } from '../helpers/drill-index.mjs';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../../battle/engine.ts';
import { isolateLua, trainingOpponents } from '../../agents/lua/god-ai.ts';
import { top10 } from '../../ml/datasets/snapshots/training-snapshot-pool.ts';
import { makeRng } from '../../agents/neural/policy.ts';
import { createDefenseSparringAgent } from '../../agents/scripted/defense-sparring.ts';
import { workerShaping } from '../../ml/train/rewards/worker-shaping.ts';
import { normalMatchReward, normalRewardTable } from '../../ml/train/rewards/normal-match.ts';
import { specialistDrill } from '../../scenarios/drills/specialist-drill.ts';
import { context, setAction, drawCard, fighting } from '../../battle/queries/replay.ts';
import { startYoumuDeckMatch } from '../../scenarios/decks/index.ts';
import { hasCoverShot } from '../../macro/mechanics/myon.ts';
import {
  BehaviorObserver,
  behaviorTotals,
  counterKeys,
  rewardIndex,
} from '../../ml/analyzers/index.ts';

{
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
  const grazed = (result) =>
    result.events.some((e) => e.side === 1 && e.kind === 'projectileGrazed');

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
      const result = pressureTrial({
        x: 1140,
        distance,
        first,
        guard,
        motion: [2, 10, 72],
        seed: 1,
      });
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
    const r = workerShaping(1, {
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
    t.diagnostic(
      guards - wrong + ' correct guards, ' + wrong + ' wrong blocks in 200 seeded mixups',
    );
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
      reward = workerShaping(0, { guardCrush: 2 });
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
}

{
  const data = await loadMatchData([5, 7]);
  const profiles = [
    ['iron_turtle', 'iron_turtle'],
    ['defense-sparring', { mash: 0, punish: 0, escape: 1 }],
  ];

  function start() {
    const state = startMatch(data, 5, 7, 14, 7);
    state.players[0].positionX = 500;
    state.players[1].positionX = 555;
    return state;
  }

  function agent(profile) {
    return createDefenseSparringAgent({ side: 1, charId: 7, data, rng: () => 0.5, profile });
  }

  function activeHitbox(object) {
    const poses = data.actionSequences(5, object.actionId).sequences[object.sequenceId]?.poses;
    return !!poses?.[object.framePoseId ?? object.poseId]?.hitBoxes.length;
  }

  for (const [name, input, actionId] of [
    ['6A', 24, 302],
    ['3A', 26, 304],
  ]) {
    for (const [profileName, profile] of profiles) {
      test(`${profileName} interrupts naked charged ${name} before the active hitbox`, () => {
        const bot = agent(profile);
        let state = start();
        const counters = [];
        const stats = {
          event(e) {
            if (e.kind === 'counterHit') counters.push([e.side, e.actionId]);
          },
        };
        for (let frame = 0; frame < 20 && !counters.length; frame++) {
          assert.equal(activeHitbox(state.players[0]), false);
          state = advance(state, input, bot.word(state), data, { stats });
        }
        assert.deepEqual(counters, [[1, actionId]]);
      });

      test(`${profileName} guards charged ${name} under live 2C cover at low spirit`, () => {
        let state = start();
        for (let frame = 0; frame < 31; frame++) {
          state = advance(state, frame === 0 ? 66 : 0, 0, data, {});
        }
        // Isolate the pressure decision while the engine's 2C bullets are still live.
        setAction(context(state, data, {}), state.players[0], 0);
        for (let frame = 0; frame < 2; frame++) state = advance(state, input, 8, data, {});
        const [attacker, defender] = state.players;
        defender.spirit = 200;
        assert.equal(attacker.actionId, actionId);
        assert.equal(attacker.mem[2036], 1);
        assert.equal(activeHitbox(attacker), false);
        assert.ok(defender.actionId <= 5);
        assert.ok(
          state.objectManagers[0].slots.some(
            (object) =>
              object?.actionId === 801 &&
              object.sequenceId === 0 &&
              object.collisionLimit > 0 &&
              object.collisionType === 0 &&
              activeHitbox(object) &&
              Math.abs(object.positionX - defender.positionX) <= 155 &&
              Math.abs(object.positionY - defender.positionY) <= 150,
          ),
        );
        assert.equal(agent(profile).word(state) & ~2, 8);
      });
    }
  }

  test('iron_turtle high jumps away from a naked charge at low spirit', () => {
    let state = start();
    for (let frame = 0; frame < 2; frame++) state = advance(state, 24, 0, data, {});
    state.players[1].spirit = 200;
    const bot = agent('iron_turtle');
    assert.equal(bot.word(state), 2);
    state = advance(state, 24, 2, data, {});
    state = advance(state, 24, bot.word(state), data, {});
    assert.equal(state.players[1].actionId, 208);
  });

  test('iron_turtle uses down border escape against a naked charge in guardstun', () => {
    let state = start();
    for (let frame = 0; frame < 20 && state.players[1].actionId < 150; frame++) {
      state = advance(state, frame === 0 ? 18 : 0, 10, data, {});
    }
    while (state.players[0].hitstop || state.players[1].hitstop) {
      state = advance(state, 0, 10, data, {});
    }
    setAction(context(state, data, {}), state.players[0], 0);
    for (let frame = 0; frame < 2; frame++) state = advance(state, 26, 8, data, {});
    assert.equal(state.players[0].actionId, 304);
    assert.equal(state.players[1].actionId, 154);
    const bot = agent('iron_turtle');
    for (const expected of [130, 2, 130]) {
      const word = bot.word(state);
      assert.equal(word, expected);
      state = advance(state, 26, word, data, {});
    }
    assert.equal(state.players[1].actionId, 220);
  });

  for (const [input, actionId, correction] of [
    [26, 304, 10],
    [24, 302, 8],
  ]) {
    test(`covered charge ${actionId} corrects an initial bad read and blocks for zero spirit damage`, () => {
      let state = start();
      for (let tick = 0; tick < 31; tick++)
        state = advance(state, tick === 0 ? 66 : 0, 8, data, {});
      setAction(context(state, data, {}), state.players[0], 0);
      assert.ok(hasCoverShot(state, 0));
      const bot = agent({ accuracy: 0, mash: 0, escape: 0 });
      let earlyRead = false,
        reacted = false,
        blocked = false,
        spiritDamage = 0;
      for (let tick = 0; tick < 75 && !blocked; tick++) {
        const word = bot.word(state);
        const p = state.players[0];
        if (
          tick >= 12 &&
          tick < 18 &&
          p.actionId === actionId &&
          p.sequenceId === 1 &&
          hasCoverShot(state, 0)
        ) {
          earlyRead ||= word !== correction;
        }
        if (tick >= 19 && p.actionId === actionId && p.sequenceId === 1 && hasCoverShot(state, 0)) {
          reacted = true;
          assert.equal(word, correction);
        }
        state = advance(state, input, word, data, {
          stats: {
            event(e) {
              bot.event(e);
              if (e.side === 1 && e.actionId === actionId) {
                blocked ||= e.kind === 'blockedContact';
                if (e.kind === 'spiritBlocked') spiritDamage += e.amount;
              }
            },
          },
        });
      }
      assert.ok(earlyRead && reacted && blocked);
      assert.equal(spiritDamage, 0);
    });
  }
}

{
  const data = await loadMatchData(5, 5);
  const agent = () =>
    createDefenseSparringAgent({
      side: 1,
      charId: 5,
      data,
      rng: () => 0.5,
      profile: { mash: 0, punish: 0, graze: 1, escape: 0, accuracy: 1 },
    });

  test('sparring blocks j.6A, dashes through a gapped j.6C and jabs recovery', () => {
    let state = startMatch(data);
    state.players[0].positionX = 500;
    state.players[0].positionY = 65;
    state.players[0].speedY = -2;
    state.players[1].positionX = 630;
    setAction(context(state, data, {}), state.players[0], 307);
    const bot = agent(),
      contacts = [];
    const stats = {
      event(e) {
        contacts.push(e);
      },
    };
    let canceled = false,
      dashed = false,
      jabbed = false;
    for (let i = 0; i < 80; i++) {
      const attacker = state.players[0];
      const cancel = !canceled && attacker.actionId === 307 && attacker.collisionType !== 0;
      canceled ||= cancel;
      state = advance(state, cancel ? 72 : 0, bot.word(state), data, { stats });
      dashed ||= state.players[0].actionId === 415 && state.players[1].actionId === 200;
      jabbed ||= dashed && state.players[1].actionId === 300;
      if (contacts.some((e) => e.kind === 'hit' && e.side === 1 && e.actionId === 415)) break;
    }
    assert.ok(canceled && dashed && jabbed);
    const block = contacts.findIndex(
      (e) => e.kind === 'blockedContact' && e.side === 1 && e.actionId === 307,
    );
    const graze = contacts.findIndex(
      (e) => e.kind === 'projectileGrazed' && e.side === 1 && e.actionId === 899,
    );
    const punish = contacts.findIndex(
      (e) => e.kind === 'hit' && e.side === 1 && e.actionId === 415,
    );
    assert.ok(block >= 0 && block < graze && graze < punish);
    assert.equal(state.players[1].hp, 10000);
  });

  test('sparring guards an immediately overlapping 2C projectile during j.6C startup', () => {
    let state = startMatch(data);
    state.players[0].positionX = 500;
    state.players[1].positionX = 800;
    for (let i = 0; i < 39; i++) state = advance(state, i === 0 ? 66 : 0, 0, data, {});
    // Move the defender into the path of a real 2C bullet to isolate its cover.
    Object.assign(state.players[0], { positionY: 65, direction: -1 });
    Object.assign(state.players[1], { positionX: 407, direction: 1 });
    setAction(context(state, data, {}), state.players[0], 415);
    assert.equal(state.players[1].actionId, 0);
    const bot = agent(),
      contacts = [];
    const stats = {
      event(e) {
        if (e.kind === 'projectileBlocked') contacts.push(e);
      },
    };
    for (let i = 0; i < 8; i++) {
      const word = bot.word(state);
      assert.equal(word, 4);
      state = advance(state, 0, word, data, { stats });
    }
    assert.ok(contacts.some((e) => e.side === 1 && e.actionId === 801));
  });
}

{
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
        const shape = workerShaping(0, { rawAttackSpell: 0.4 });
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
    const moves = {
      actionSequences: () => ({ sequences: [{ poses }] }),
      cardTable: () => new Map(),
    };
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
      const shape = workerShaping(0, { wastedSpell: 1, rawAttackSpell: coef }, moves);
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
        const shape = workerShaping(0, { rawChargeAttempt: 0.07, uncoveredCharge: 0.1 });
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
        const shape = workerShaping(0, { guardCrush: 2, chargedGuardCrush: bonus });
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
    const shape = workerShaping(0, { limit100SpiritWaste: 0.3 }, undefined, observer);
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
      const shape = workerShaping(0, { remiliaReboundPunish: 0.5, remiliaReboundMiss: 0.25 });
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
    const shaping = workerShaping(side, coefficients, data),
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
        for (let slot = 0; slot < cost; slot++)
          assert.ok(drawCard(context(match, data, {}), player));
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
    const shaping = workerShaping(0, { graze: 1, wastedSpell: 1 });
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
          const shaping = workerShaping(0, { wastedSpell: 5 });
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
}

{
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
  const shape = (
    s = state(),
    side = 0,
    profile = rival,
    snapshot = null,
    obs = null,
    data = null,
  ) => normalMatchReward(profile, side, data, s, snapshot, obs);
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
        q.event(
          { side: 0, kind: 'spawn', actionId: 603, object: { manager: 0, handle: 16 } },
          cast,
        );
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
    const legacy = workerShaping(0, { graze: 0.8 });
    legacy.event({ side: 0, kind: 'projectileGrazed', object: { manager: 1, handle: 7 } });
    near(legacy.take(), 0.8);
    assert.equal(normalRewardTable.rawSpellWhiff[0], -0.25);
  });

  test('owned engine scores exactly one Iku return punish after both Youmu 623C block contacts', async () => {
    const { startMatch, loadMatchData } = await import('../../battle/engine.ts');
    const { replayStepper } = await import('../../battle/engine.ts');
    const { createDefenseSparringAgent } =
      await import('../../agents/scripted/defense-sparring.ts');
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
}

test('a verified Remilia rebound rewards the punish and detects idle after forced air-guard landing', async () => {
  const pool = await retainedDrills();
  const initial = pool.rows
    .filter((row) => row.category === 'remilia_22b')
    .map((row) => pool.restore(row).state)
    .find((s) => s.players[0].actionId === 158 && s.players[1].actionId === 564);
  const data = await loadMatchData(5, 6);
  const witness = drillWitness(initial, 'remilia_564_punish', data);
  for (const [words, expected] of [
    [witness.words, 0.5],
    [Array(135).fill(0), -0.25],
  ]) {
    let state = initial;
    const shape = workerShaping(0, { remiliaReboundPunish: 0.5, remiliaReboundMiss: 0.25 });
    for (const word of words) {
      const next = advance(state, word, remilia22bOpponent(state, 1), data, { stats: shape });
      shape.frame(state, next, false);
      state = next;
      if (state.players[1].actionId !== 564) break;
    }
    assert.equal(shape.take(), expected);
  }
});

test('okizeme filters held identities, sizes, hashes and ratings before reading and restores both reset modes', async (t) => {
  const { index, pins } = await drillIndex();
  const pinned = index.rows.get(pins[0].id);
  const good = [...index.rows.values()].find(
    (row) => index.eligible(row) && row.ratings.every((r) => r >= 2300),
  );
  const rows = [
    pinned,
    { ...good, id: 'set-alias', set: pinned.set },
    { ...good, id: 'size-alias', bytes: pinned.bytes },
    { ...good, id: 'hash-alias', sha256: pins[0].sha256 },
    { ...good, id: 'low-rating', ratings: [2299, 2500] },
    good,
  ];
  const reads = [];
  const pool = await extractOkizeme({
    limit: 1,
    index: {
      ...index,
      rows: new Map(rows.map((row) => [row.id, row])),
      read(id) {
        reads.push(id);
        return index.read(id);
      },
    },
  });
  assert.deepEqual(reads, [good.id]);
  const [row] = pool.snapshots;
  assert.equal(row.tag, 'okizeme');
  assert.deepEqual((await verifyGrpoRows([row], index)).pressure, {
    set: 0,
    replayId: 0,
    sha256: 0,
  });
  assert.deepEqual(pool.audit.combo, { set: 0, replayId: 0, sha256: 0 });
  const folder = await mkdtemp(join(tmpdir(), 'okizeme-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const path = join(folder, 'pool.json');
  await writeFile(path, JSON.stringify(pool));
  const digest = sha256(JSON.stringify(pool));
  const sample = createEpisodeSampler(false, false, (path, options) =>
    loadTrainingPool(path, { ...options, verifiedSha256: digest }),
  );
  for (const config of [
    { grpoPool: path, grpoIndex: 0, grpoChar: 5 },
    { snapshotPool: path, oppChars: [row.opponent] },
  ]) {
    const { snapshot, opponent } = await sample({ ...config, seed: 42 });
    assert.equal(opponent.type, 'defense-sparring');
    assert.equal(opponent.wakeupMix, true);
    const [p, q] = [snapshot.state.players[row.side], snapshot.state.players[1 - row.side]];
    assert.equal(q.actionId, 98);
    assert.ok(Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY) <= 350);
  }
});

function player(actionId, timer = 0, hp = 10000, sequenceId = 0) {
  return {
    actionId,
    characterId: 5,
    hp,
    sequenceId,
    currentFrame: 2,
    mem: { 2262: timer & 255, 2263: timer >> 8 },
  };
}
function frame(frame, p, q, slots = []) {
  return { frame, players: [p, q], objectManagers: [{ slots }, { slots: [] }] };
}

test('j.6A → j.6C counts persistent Myon hits and blocks without a spawn', () => {
  for (const { hit, gap, sequenceId, manager, handle, expected, delivered = true } of [
    { hit: false, gap: false, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: false, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: true, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: true, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 0, delivered: false },
    { hit: false, gap: true, sequenceId: 5, manager: 0, handle: 42, expected: 0 },
    { hit: true, gap: true, sequenceId: 3, manager: 1, handle: 42, expected: 0 },
    { hit: false, gap: true, sequenceId: 3, manager: 0, handle: 43, expected: 0 },
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    const myon = { actionId: 899, sequenceId: 0, manager: 0, handle: 42, customData: [0, 0, 0] };
    const state = (tick, id, guard) => frame(tick, player(id), player(guard), [myon]);
    observer.begin();
    observer.event({ kind: 'blockedContact', side: 1, actionId: 307 });
    observer.frame(state(0, 307, 0), state(1, 307, 158), false);
    observer.frame(state(1, 307, 158), state(2, 415, 158), false);
    if (delivered) observer.event({ kind: 'spiritSpent', side: 0, actionId: 415 });
    myon.sequenceId = sequenceId;
    const event = {
      kind: hit ? 'comboHit' : 'blockedContact',
      side: hit ? 0 : 1,
      actionId: 899,
      amount: 100,
      object: { manager, handle },
    };
    for (let tick = 3; tick <= 4; tick++) {
      const before = state(tick - 1, 415, 158);
      if (gap && tick === 3) observer.event({ kind: 'guardExited', side: 1, actionId: 158 });
      observer.event(event, before);
      observer.frame(before, state(tick, 415, hit ? 50 : 158), false);
    }
    assert.equal(totals[counterKeys.indexOf('airJ6cContacts')], expected);
    assert.equal(totals[counterKeys.indexOf('airJ6cGapCount')], gap ? expected : 0);
  }
});

test('exact clone windows follow the real 602 and 605 engine timer', async () => {
  const data = await loadMatchData([5]);
  for (const [spell, duration, cost] of [
    [602, 240, 2],
    [605, 600, 5],
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    let state = startMatch(data);
    state.players[0].positionX = 100;
    state.players[1].positionX = 1100;
    state.players[0].deck = [spell - 400, ...Array(19).fill(0)];
    for (let i = 0; i < cost; i++) assert.ok(drawCard(context(state, data, {}), state.players[0]));
    observer.begin();
    let maxTimer = 0;
    for (let tick = 0; tick < duration + 90; tick++) {
      const next = advance(state, tick === 0 ? 512 : 0, 0, data, {
        stats: { event: (e) => observer.event(e, state) },
      });
      observer.frame(state, next, false);
      maxTimer = Math.max(maxTimer, short(next.players[0], 2262));
      state = next;
    }
    assert.equal(maxTimer, duration);
    const read = (field) => totals[counterKeys.indexOf(field)];
    assert.equal(read(`clone${spell}Casts`), 1);
    assert.equal(read(`clone${spell}ActiveFrames`), duration);
    assert.equal(read(`clone${spell}Damage`), 0);
    assert.equal(read(`clone${spell}GuardCrushes`), 0);
    assert.equal(read('spell603_604Total'), 0);
  }
});

test('clone window damage and crush credit stop at timer clear and round boundary', () => {
  const totals = behaviorTotals(),
    observer = new BehaviorObserver(totals, 0, true);
  const audit = forensicExtension();
  observer.begin();
  const states = [
    frame(0, player(0), player(0)),
    frame(1, player(602, 240), player(0)),
    frame(2, player(602, 239), player(143, 0, 9900)),
    frame(3, player(0), player(90, 0, 9800)),
    frame(4, player(605, 600), player(0, 0, 9800)),
    frame(5, player(605, 599), player(0, 0, 9600)),
    frame(6, player(0), player(0, 0, 9500)),
  ];
  for (let i = 1; i < states.length; i++) {
    if (i === 2) {
      const event = { kind: 'guardCrush', side: 1 };
      observer.event(event);
      audit.event(event, undefined, i, 0, states[i].players);
    }
    observer.frame(states[i - 1], states[i], i === 6);
    audit.frame(states[i - 1], states[i], i === 6);
  }
  const [result] = audit.collect(
    [{ side: 0, spells: [{ id: 602 }, { id: 605 }], strings: [] }],
    [5, 5],
  );
  assert.deepEqual(result.clones, {
    602: { casts: 1, activeFrames: 2, damage: 100, guardCrushes: 1 },
    605: { casts: 1, activeFrames: 2, damage: 200, guardCrushes: 0 },
  });
  assert.equal(result.spells.length, 0);
  for (const [id, fields] of Object.entries(result.clones))
    for (const [field, value] of Object.entries(fields)) {
      const key = `clone${id}${field[0].toUpperCase()}${field.slice(1)}`;
      assert.equal(totals[counterKeys.indexOf(key)], value, key);
    }
});

test('attack spell windows separate prior confirmation from hitstun, armor, block and crush', () => {
  for (const [prior, after, kind, confirmed, trueHit, crushed] of [
    [50, 55, 'comboHit', 1, 1, 0],
    [143, 150, 'blockedContact', 1, 0, 0],
    [0, 0, 'comboHit', 0, 0, 0],
    [0, 55, 'comboHit', 0, 1, 0],
    [0, 143, 'guardCrush', 0, 0, 1],
  ]) {
    const totals = behaviorTotals(),
      obs = new BehaviorObserver(totals, 0, true);
    const a = frame(1, player(0), player(prior)),
      b = frame(2, player(603), player(after));
    obs.begin();
    if (kind === 'guardCrush') obs.event({ kind: 'blockedContact', side: 1, actionId: 603 }, a);
    obs.event({ kind, side: kind === 'comboHit' ? 0 : 1, actionId: 603, amount: 100 }, a);
    obs.frame(a, b, true);
    for (const [key, value] of Object.entries({
      Confirmed: confirmed,
      TrueHit: trueHit,
      GuardCrush: crushed,
    }))
      assert.equal(totals[counterKeys.indexOf('spell603_604' + key)], value);
  }
});

test('spell projectiles can land after recovery and blocked chip remains ineffective', () => {
  for (const hit of [false, true]) {
    const shape = workerShaping(0, { wastedSpell: 1 });
    const from = frame(1, player(0), player(0));
    const object = { manager: 0, handle: 42 };
    const cast = frame(2, player(604), player(0), [object]);
    shape.event({ kind: 'spawn', side: 0, actionId: 604, object });
    shape.frame(from, cast, false);
    const recovery = frame(3, player(0), player(0), [object]);
    shape.frame(cast, recovery, false);
    assert.equal(shape.take(), 0);
    shape.event({ kind: hit ? 'comboHit' : 'chip', side: 0, actionId: 899, amount: 100, object });
    shape.frame(recovery, frame(4, player(0), player(hit ? 50 : 150, 0, 9900)), false);
    assert.equal(shape.take(), hit ? 0 : -0.65);
  }
});

test('shaping leads to exact additive shares and exempts successful uncovered charges', () => {
  for (const [type, id, hit, expected] of [
    ['charge', 304, false, -0.13],
    ['charge', 304, true, 0],
    ['charge', 302, false, -0.13],
    ['charge', 302, true, 0],
    ['tight', 510, false, 0.071],
    ['gap', 510, false, -0.19],
    ['gap', 511, false, -0.19],
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    const shape = workerShaping(
      0,
      { uncoveredCharge: 0.13, gapless236b: 0.071, gapped236: 0.19 },
      undefined,
      observer,
    );
    const initial = frame(0, player(0), player(0));
    observer.begin();
    observer.discount = 0.997;
    let raw = 0;
    function step(before, after, ...events) {
      events.forEach((event) => shape.event(event));
      shape.frame(before, after, false);
      raw += observer.discount * shape.take();
    }
    if (type === 'charge') {
      const charging = frame(1, player(id, 0, 10000, 1), player(0));
      step(initial, charging);
      step(
        charging,
        frame(2, player(0), player(hit ? 50 : 0)),
        ...(hit ? [{ side: 0, kind: 'comboHit', actionId: id }] : []),
      );
    } else {
      const normal = frame(1, player(303), player(155));
      const special = frame(2, player(id), player(type === 'tight' ? 155 : 0));
      step(initial, normal, { side: 1, kind: 'blockedContact', actionId: 303 });
      step(normal, special);
      step(special, frame(3, player(id), player(type === 'tight' ? 155 : 200)), {
        side: 1,
        actionId: id,
        kind: type === 'tight' ? 'blockedContact' : 'projectileGrazed',
      });
    }
    assert.ok(Math.abs(raw - expected * observer.discount) < 1e-12);
    observer.finish(1, false, raw);
    assert.ok(Math.abs(observer.rewards.reduce((sum, x) => sum + x, 0) - raw) < 1e-9);
  }
});

test('forensics distinguishes a j.2A → 2C conversion from a direct 2C opener', () => {
  const audit = forensicExtension(),
    a = { id: 0, characterId: 5, actionId: 560 },
    b = { id: 1, characterId: 5, actionId: 143 };
  const crush = (tick) => {
    audit.event({ kind: 'guardCrush', side: 1 }, undefined, tick, 0, [a, b]);
    audit.block(a, b, { id: 560, frame: tick - 10 }, tick, 0);
  };
  const hit = (tick, id, damage, comboCount) => {
    audit.event(
      { kind: 'comboHit', side: 0, amount: damage, hits: 1, actionId: id },
      { id, frame: tick - 4 },
      tick,
      0,
      [{ ...a, comboCount }, b],
    );
  };
  crush(100);
  hit(140, 308, 700, 1);
  hit(180, 412, 240, 2);
  crush(230);
  hit(261, 412, 300, 1);
  const [result] = audit.collect([{ side: 0, spells: [], strings: [] }], [5, 5]);
  assert.deepEqual(
    result.crushes.map((row) => [row.route, row.damage]),
    [
      ['j2a_2c', 940],
      ['direct_2c', 300],
    ],
  );
});

test('GRPO rejects excluded identifiers before reading and validates replay and simulation descriptors', async () => {
  const { index, pins, comboPin } = await drillIndex();
  for (const pin of [...pins, comboPin])
    await assert.rejects(index.read(pin.id), /before payload read/);
  assert.equal(index.reads.size, 0);
  const pool = await retainedDrills();
  const replay = pool.rows.find((row) => row.category === 'combo_confirm');
  const remilia = pool.rows.find((row) => row.category === 'remilia_22b');
  const rival = {
    ...remilia,
    targetChar: 2,
    opponent: 5,
    replay: 'v4-3-counterplay-2-1',
    set: 'v4-3-counterplay-2-1',
    category: 'air_gap',
    sha256: sha256('rival'),
  };
  const result = await verifyGrpoRows([replay, remilia, rival], index);
  assert.deepEqual(result.pressure, { set: 0, replayId: 0, sha256: 0 });
  assert.deepEqual(result.combo, { set: 0, replayId: 0, sha256: 0 });
  assert.equal(result.heldComboSnapshots, 60);
  for (const pin of [pins[0], comboPin]) {
    for (const alias of [{ set: pin.set }, { replay: pin.id }, { sha256: pin.sha256 }])
      await assert.rejects(verifyGrpoRows([{ ...replay, ...alias }], index));
  }
  await assert.rejects(verifyGrpoRows([rival, rival], index), /Duplicate GRPO/);
  await assert.rejects(verifyGrpoRows([{ ...rival, targetChar: 5 }], index), /Invalid simulation/);
});

test('crush conversion waits for recovery and pays the real replay Limit-100 once', async () => {
  const pool = await retainedDrills();
  const row = pool.rows.find(
    (row) => row.replay === '20261017-meiling-youmu-124' && row.frame === 4764,
  );
  const { index } = await drillIndex();
  const { payload, digest } = await index.read(row.replay);
  assert.equal(digest, row.sha256);
  const replay = parseReplayBinary(payload);
  const data = await loadMatchData([row.opponent, 5]);
  let { state } = pool.restore(row);
  const side = row.side,
    hp = state.players[1 - side].hp;
  const drill = createComboDrill(state, side, { limit100Bonus: 7, comboDropPenalty: 2 });
  assert.equal(drill.tick(state, false), 0);
  assert.equal(drill.done, false);
  assert.equal(drill.stats.comboDamage, 0);
  let reward = 0;
  for (let tick = 0; tick < 600 && !drill.done; tick++) {
    const frame = state.inputIndex;
    state = advance(
      state,
      replay.player1.inputWords[frame],
      replay.player2.inputWords[frame],
      data,
      {},
    );
    reward += drill.tick(state, false);
  }
  assert.equal(drill.stats.comboDamage, hp - state.players[1 - side].hp);
  assert.ok(drill.stats.comboDamage > 0 && drill.stats.comboMaxHits > 0);
  assert.ok(drill.done && drill.stats.comboLimit100 && !drill.stats.comboDropped);
  assert.equal(reward, 7);
});

test('Remilia drills block 22B, follow the rebound and credit exactly one punish', async () => {
  const data = await loadMatchData(5, 6),
    opening = startMatch(data, 5, 7, 14, 6);
  opening.players[0].positionX = 500;
  opening.players[1].positionX = 530;
  setAction(context(opening, data, {}), opening.players[1], 560);
  let state = opening;
  for (let tick = 0; tick < 48; tick++)
    state = advance(state, 4, remilia22bOpponent(state, 1), data, {});
  for (const category of ['remilia_22b_defense', 'remilia_564_punish']) {
    const witness = drillWitness(state, category, data);
    assert.ok(witness, category);
    const drill = specialistDrill(state, 0, category, { punishBonus: 3 });
    let blockFrame,
      damage = 0,
      reward = 0,
      rebound;
    const words = [...witness.words, ...(witness.followup?.words ?? [])];
    for (const [tick, word] of words.entries()) {
      const next = advance(state, word, remilia22bOpponent(state, 1), data, {
        stats: {
          event(e) {
            drill.event(e);
            if (e.kind === 'blockedContact' && e.side === 0 && e.actionId === 560)
              blockFrame = tick;
            if (e.kind === 'comboHit' && e.side === 0) damage += e.amount;
          },
        },
      });
      reward += drill.tick(state, next);
      state = next;
      if (!rebound && next.players[1].actionId === 564) rebound = next;
    }
    if (category === 'remilia_22b_defense') {
      assert.ok(blockFrame >= 8 && blockFrame <= 15);
      assert.ok(rebound);
      state = rebound;
    }
    assert.ok(damage > 0);
    assert.equal(reward, 3);
    assert.equal(drill.stats.cleanPunishes, 1);
  }
});
