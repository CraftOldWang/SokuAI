import { migratedActor } from '../helpers/migrated-actor.ts';
// 验证宏动作能按指令执行，并在实战回放中逐帧核对可选动作、取消时机和输入。
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import test from 'node:test';
import { advance, copy, loadMatchData, startMatch } from '../../battle/engine.ts';
import { cloneYoumuTrainingFrame, replayStepper } from '../../battle/engine.ts';
import {
  context,
  fighting,
  timeStop,
  weatherOffset as weather,
  setAction,
  drawCard,
  initialize,
} from '../../battle/queries/replay.ts';
import { loadYoumuDriver } from '../../agents/lua/youmu-ai.ts';
import { startYoumuDeckMatch } from '../../scenarios/decks/index.ts';
import {
  createMacroExecutor,
  extractMacroMasks,
  extractMacroExtraFeatures,
  MACRO_NAMES,
  MACRO_COUNT,
  MACRO_EXTRA_DIM,
  DELAY_BUCKETS,
  DELAY_COUNT,
  DEFAULT_HOLD_CADENCE,
  BASIC_HOLD_CADENCE,
  hasMacroDecision,
  createCancelClock,
} from '../../features/youmu.ts';
import { benchmarkSets } from '../../ml/datasets/replay-sets.ts';
import { tkTrial } from '../../ml/eval/benchmarks/tk-exam.ts';
import { coverShots, myonBusyFrames, persistentMyon } from '../../macro/mechanics/myon.ts';
import { macroEnvFeatures, MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM } from '../../features/frame.ts';
import { readFile } from 'node:fs/promises';
import {
  MACRO_NAMES as GENERIC_MACRO_NAMES,
  DELAY_BUCKETS as GENERIC_DELAY_BUCKETS,
  genericMoveTable,
  createMacroExecutor as createGenericExecutor,
  extractMacroMasks as extractGenericMasks,
  extractGenericMacroExtraFeatures,
  labelGenericEvent,
  resolveGenericTopCard,
  createLazyPlanSession,
  plansFor as genericPlans,
  hasMacroDecision as hasGenericDecision,
  isKnownForcedTick,
} from '../../features/generic.ts';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';
import {
  extractMacroMasks as genericOracle,
  plansFor as oraclePlans,
} from '../helpers/generic-macros-oracle.mjs';

{
  const data = await loadMatchData(5, 5);
  const base = startYoumuDeckMatch(data, 1);

  function fixture(distance = 65, side = 0) {
    const state = copy(base);
    state.players[side].positionX = side ? 500 : 200;
    state.players[1 - side].positionX =
      state.players[side].positionX + (side ? -distance : distance);
    return state;
  }

  function tick(state, word = 0, opponent = 0, side = 0) {
    return side
      ? advance(state, opponent, word, data, {})
      : advance(state, word, opponent, data, {});
  }

  function waitUntil(state, predicate, step = tick, limit = 90) {
    for (let age = 0; age <= limit; age++) {
      if (predicate(state)) return state;
      if (age < limit) state = step(state);
    }
    assert.fail(
      `Wait expired at frame ${state.frame}, actions ${state.players.map((p) => p.actionId)}`,
    );
  }

  function masks(state, side = 0) {
    return extractMacroMasks(state, side, { data });
  }

  function run(
    state,
    macro,
    { side = 0, delay = 0, step = (s, w) => tick(s, w, 0, side), expect, actionable = false } = {},
  ) {
    const controller = createMacroExecutor({ side, data, actionable });
    const bit = 1 << DELAY_BUCKETS.indexOf(delay);
    assert.ok(
      extractMacroMasks(state, side, { data, actionable }).delayMask[macro] & bit,
      `${MACRO_NAMES[macro]} +${delay} masked on ${state.players[side].actionId}`,
    );
    controller.startMacro(state, macro, delay);
    const words = [];
    let active = 0;
    while (!controller.needsDecision(state) && words.length < 180) {
      const word = controller.nextWord(state);
      assert.equal(
        controller.nextWord(state),
        word,
        'a second read of a tick yields the same word',
      );
      assert.ok(Number.isInteger(word) && word >= 0 && word <= 1023);
      if (!state.players[side].hitstop && !get16(state.players[1 - side], timeStop)) active++;
      words.push(word);
      state = step(state, word);
    }
    assert.equal(controller.status().active, false, `macro ${macro} stalled`);
    const outcome = controller.lastOutcome();
    assert.equal(outcome.elapsedFrames, words.length);
    assert.equal(outcome.interrupted, false, `${MACRO_NAMES[macro]} ${JSON.stringify(outcome)}`);
    assert.equal(outcome.committed, true, MACRO_NAMES[macro]);
    if (expect !== undefined)
      assert.equal(state.players[side].actionId, expect, MACRO_NAMES[macro]);
    return { state, words, active };
  }

  function get16(p, offset) {
    return new DataView(p.mem.buffer, p.mem.byteOffset).getInt16(offset, true);
  }

  function put16(p, offset, value) {
    new DataView(p.mem.buffer, p.mem.byteOffset).setInt16(offset, value, true);
  }

  function setWeather(state, id) {
    state.weather.active = id;
    state.weather.displayed = id;
    state.weather.timer = 999;
    for (const p of state.players) put16(p, weather, id);
  }

  function withCards(state, side, top, count = 1) {
    const p = state.players[side];
    const index = p.deck.indexOf(top);
    assert.notEqual(index, -1, `test card ${top} must come from the default deck`);
    p.deck.unshift(...p.deck.splice(index, 1));
    for (let i = 0; i < count; i++) assert.equal(drawCard(context(state, data, {}), p), true);
    assert.equal(p.hand.cards[0].id, top);
    return state;
  }

  function forceAction(state, id, airborne = false) {
    if (airborne) state.players[0].positionY = 180;
    setAction(context(state, data, {}), state.players[0], id);
    return state;
  }

  function highAir(side = 0) {
    const launch = run(fixture(210, side), 8, { side, expect: 208 }).state;
    return waitUntil(
      launch,
      (s) => s.players[side].positionY > 140 && s.players[side].poseCancellable,
      (s) => tick(s, 0, 0, side),
    );
  }

  function ready(state, action, macro, step = tick) {
    return waitUntil(
      state,
      (s) => {
        assert.equal(s.players[0].actionId, action, `source changed before ${MACRO_NAMES[macro]}`);
        return masks(s).macroMask[macro] !== 0;
      },
      step,
    );
  }

  function verifyMask(state, { macroMask, delayMask, isCancelContext }) {
    assert.equal(macroMask.length, MACRO_COUNT);
    assert.equal(delayMask.length, MACRO_COUNT);
    assert.equal(macroMask[0], 1);
    for (let id = 0; id < MACRO_COUNT; id++) {
      assert.equal(macroMask[id], delayMask[id] & 1);
      assert.equal(delayMask[id] >> DELAY_COUNT, 0);
      if (!isCancelContext) assert.ok(delayMask[id] <= 1);
    }
    assert.equal(extractMacroExtraFeatures(state, 0).length, MACRO_EXTRA_DIM);
  }

  test('the opt-in training clone preserves standard engine trajectories and isolated input rings', () => {
    const options = { cloneFrame: cloneYoumuTrainingFrame };
    let standard = fixture(),
      training = copy(standard);
    for (let frame = 0; frame < 160; frame++) {
      const p1 = [136, 24, 0, 2, 8, 74, 129, 0][Math.floor(frame / 5) % 8];
      const p2 = [4, 0, 20, 132, 0, 34, 0][Math.floor(frame / 7) % 7];
      const previous = training;
      training = advance(training, p1, p2, data, options);
      standard = advance(standard, p1, p2, data, {});
      assert.deepEqual(training, standard);
      for (const side of [0, 1]) {
        assert.notEqual(training.players[side].history, previous.players[side].history);
        assert.notEqual(
          training.players[side].inputData.commandInputBuffer,
          previous.players[side].inputData.commandInputBuffer,
        );
      }
    }
  });

  test('actionable masks recover buffered dial A, flight release and the last tick of guard recovery', () => {
    let jab = run(fixture(60), 28, { expect: 300 }).state;
    jab = waitUntil(jab, (s) => s.players[0].collisionType === 1 && s.players[0].hitstop <= 4);
    assert.ok(jab.players[0].hitstop >= 3);
    jab = waitUntil(
      jab,
      (s) => s.players[0].hitstop === 0,
      (s) => tick(s, 16),
    );
    assert.ok(jab.players[0].inputManager.a > 1);
    assert.equal(tick(jab, 16).players[0].actionId, 320);
    const dial = run(jab, 28, { expect: 320, actionable: true });
    assert.equal(dial.words.length, 1);

    const flight = run(highAir(), 17, { expect: 214 }).state;
    const released = waitUntil(
      flight,
      (s) =>
        s.players[0].actionId === 214 &&
        get16(s.players[0], 2006) >= 10 &&
        tick(s, 16).players[0].actionId === 306,
      (s) => tick(s, 136),
      30,
    );
    assert.equal(run(released, 28, { expect: 306, actionable: true }).words.length, 1);

    const recovering = waitUntil(
      forceAction(fixture(), 156),
      (s) => s.players[0].actionId === 156 && tick(s, 136).players[0].actionId === 200,
    );
    assert.equal(masks(recovering).macroMask[11], 0);
    assert.equal(run(recovering, 11, { expect: 200, actionable: true }).words.length, 1);
  });

  test('actionable scheduling distinguishes charge branches and coalesces isolated card cycling', () => {
    const ordinary = run(fixture(), 34, { expect: 400 }).state;
    const charge = run(fixture(), 32, { expect: 302 }).state;
    assert.equal(extractMacroMasks(ordinary, 0, { data, actionable: true }).macroMask[53], 0);
    assert.equal(extractMacroExtraFeatures(ordinary, 0, { actionable: true })[10], 0);
    assert.equal(extractMacroMasks(charge, 0, { data, actionable: true }).macroMask[53], 1);

    const locked = tick(tick(withCards(forceAction(fixture(250), 521), 0, 108, 2)));
    const choices = extractMacroMasks(locked, 0, { data, actionable: true });
    assert.equal(choices.macroMask[52], 1);
    assert.equal(choices.legalMacroCount, 2);
    assert.equal(hasMacroDecision(locked, 0, choices), false);
  });

  test('IDs, mask buffers and finite features are stable and the mask leaves the engine state intact', () => {
    assert.equal(MACRO_NAMES.length, MACRO_COUNT);
    assert.equal(new Set(MACRO_NAMES).size, MACRO_COUNT);
    assert.deepEqual(DELAY_BUCKETS, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    assert.equal(DEFAULT_HOLD_CADENCE, 4);
    assert.deepEqual(
      base.players.map((p) => p.deck.length),
      [20, 20],
    );
    const macroMask = new Uint8Array(55),
      delayMask = new Uint16Array(55);
    const state = fixture();
    const before = copy(state);
    const actual = extractMacroMasks(state, 0, { data, macroMask, delayMask });
    assert.equal(actual.macroMask, macroMask);
    assert.equal(actual.delayMask, delayMask);
    verifyMask(state, actual);
    assert.deepEqual(state, before);
    assert.deepEqual(extractMacroExtraFeatures(state, 0), extractMacroExtraFeatures(state, 0));
    assert.ok(extractMacroExtraFeatures(state, 0).every(Number.isFinite));
    const controller = createMacroExecutor({ side: 0, data });
    assert.ok(controller.needsDecision(state));
    assert.throws(() => controller.startMacro(state, 44), /Illegal macro/);
    assert.throws(() => controller.startMacro(state, 28, 4), /Illegal macro/);
    state.matchState = 5;
    assert.equal(
      masks(state).macroMask.reduce((n, bit) => n + bit, 0),
      1,
    );
  });

  test('ground locomotion, directional jumps and dash continuation use real engine states on both sides', () => {
    const cases = [
      [0, 0],
      [1, 4],
      [2, 5],
      [3, 1],
      [4, 1],
      [5, 6],
      [6, 7],
      [7, 8],
      [8, 208],
      [9, 209],
      [10, 210],
      [11, 200],
      [12, 201],
    ];
    for (const side of [0, 1]) {
      for (const [macro, action] of cases) {
        const { words } = run(fixture(65, side), macro, { side, expect: action });
        if (macro <= 4) assert.equal(words.length, BASIC_HOLD_CADENCE);
      }
      const dash = run(fixture(100, side), 11, { side, expect: 200 }).state;
      const held = run(dash, 11, { side, expect: 200 });
      assert.deepEqual(held.words, [side ? 4 : 8]);
      const fromDash = waitUntil(
        held.state,
        (s) => masks(s, side).macroMask[9],
        (s) => tick(s, side ? 4 : 8, 0, side),
      );
      run(fromDash, 9, { side, expect: 212 });
    }
  });

  test('air dash and eight flight directions, steering, altitude and Tempest restrictions', () => {
    for (const side of [0, 1]) {
      const air = highAir(side);
      for (const id of [11, 12]) run(air, id, { side, expect: 202 + id - 11 });
      for (const [index, heading] of [-135, -90, -45, 180, 0, 135, 90, 45].entries()) {
        const launched = run(air, 13 + index, { side, expect: 214 });
        assert.equal(launched.state.players[side].airDashCount, 1);
        const p = launched.state.players[side];
        assert.equal(new DataView(p.mem.buffer, p.mem.byteOffset).getFloat32(2016, true), heading);
      }
      let steer = run(air, 17, { side, expect: 214 }).state;
      for (let i = 0; i < 3; i++) steer = run(steer, 19, { side, expect: 214 }).state;
      assert.equal(get16(steer.players[side], 2002), 90);
      assert.equal(steer.players[side].airDashCount, 1);
    }
    const air = highAir();
    air.players[0].airDashCount = 2;
    assert.equal(masks(air).macroMask[11], 0);
    assert.equal(masks(air).macroMask[17], 0);
    setWeather(air, 10);
    assert.equal(masks(air).macroMask[11], 1);
    assert.equal(run(air, 17, { expect: 214 }).state.players[0].airDashCount, 3);
    air.players[0].positionY = 80;
    assert.ok(air.players[0].speedY > 0);
    assert.equal(masks(air).macroMask[11], 0);
    assert.equal(masks(air).macroMask[17], 0);
  });

  test('ground and air normals, far normals, dash attacks and charge', () => {
    const ground = [
      [28, 300],
      [29, 330],
      [30, 303],
      [31, 304],
      [32, 302],
      [34, 400],
      [35, 402],
      [36, 401],
      [37, 410],
      [38, 412],
      [39, 411],
      [40, 305],
      [41, 408],
      [42, 418],
    ];
    const air = [
      [28, 306],
      [30, 308],
      [32, 307],
      [33, 309],
      [34, 404],
      [35, 406],
      [37, 414],
      [38, 416],
      [39, 415],
    ];
    for (const side of [0, 1]) {
      for (const [macro, action] of ground) run(fixture(65, side), macro, { side, expect: action });
      const airborne = highAir(side);
      for (const [macro, action] of air) run(airborne, macro, { side, expect: action });
    }
    run(fixture(230), 28, { expect: 301 });
    run(fixture(230), 30, { expect: 311 });
    const dash = run(fixture(), 11, { expect: 200 }).state;
    for (const [macro, action] of [
      [40, 305],
      [41, 408],
      [42, 418],
    ]) {
      assert.equal(run(dash, macro, { expect: action }).words.length, 1);
    }
    const charge = run(fixture(), 34, { expect: 400 }).state;
    assert.equal(extractMacroExtraFeatures(charge, 0)[10], 1);
    assert.deepEqual(run(charge, 53, { expect: 400 }).words, [32, 32, 32, 32]);
    const empty = fixture();
    empty.players[0].spirit = 199;
    assert.equal(masks(empty).macroMask[34], 0);
    assert.equal(masks(empty).macroMask[46], 0);
  });

  test('special families, real skill upgrades, and history suffix reuse', () => {
    for (const side of [0, 1]) {
      for (const [macro, action] of [
        [43, 500],
        [45, 520],
        [46, 521],
        [47, 540],
        [48, 541],
        [49, 560],
        [50, 561],
      ]) {
        run(fixture(175, side), macro, { side, expect: action });
      }
    }
    assert.equal(masks(fixture()).macroMask[44], 0, 'default 236 has a canonical button');
    for (const [card, b, first] of [
      [108, 43, 510],
      [101, 45, 520],
    ]) {
      const upgraded = run(withCards(fixture(), 0, card), 54, { expect: 690 }).state;
      const free = waitUntil(upgraded, (s) => s.players[0].actionId === 0);
      assert.equal(extractMacroExtraFeatures(free, 0)[card === 108 ? 4 : 5], 0.25);
      run(free, b, { expect: first });
      run(free, b + 1, { expect: first + 1 });
    }
    const prefixed = tick(tick(fixture(), 8), 2);
    assert.deepEqual(run(prefixed, 46, { expect: 521 }).words, [74]);
    const flipped = copy(prefixed);
    flipped.players[0].direction = -1;
    flipped.players[0].positionX = 400;
    assert.ok(run(flipped, 46, { expect: 521 }).words.length > 1);
  });

  test('movement priority and in-tick spirit debit are reflected in the legal mask', () => {
    const crouching = tick(fixture(170), 2);
    assert.equal(masks(crouching).macroMask[5], 0, 'the down-up history would turn it into HJ');
    const jump = run(crouching, 8, { expect: 208 });
    assert.deepEqual(jump.words, [1], 'the HJ macro reuses the down-up history');
    const startup = tick(tick(tick(tick(jump.state))));
    assert.equal(startup.players[0].positionY, 0);
    assert.equal(
      masks(startup).macroMask[28],
      0,
      'jump physics can change stance before the next dispatch',
    );

    let air = highAir();
    air.players[0].airDashCount = 2;
    air = tick(tick(tick(air, 4), 0), 4);
    assert.equal(air.players[0].actionId, 208);
    assert.ok(air.players[0].inputData.movementCombination & 2);
    air.players[0].airDashCount = 1;
    assert.equal(masks(air).macroMask[16], 0, 'a recognized backdash wins over flight');

    const starting = fixture(500);
    starting.players[0].spirit = 200;
    const cast = run(starting, 38, { expect: 412 }).state;
    assert.equal(masks(cast).macroMask[46], 0, '2C spends spirit before dispatching the follow-up');
    run(ready(cast, 412, 8), 8, { expect: 208 });
  });

  test('dial A hits, 2C hits into fastest 623C, 6B into 214B, and 66A into 22B into HJ', () => {
    let state = run(fixture(60), 28, { expect: 300 }).state;
    state = run(ready(state, 300, 28), 28, { expect: 320 }).state;
    state = run(ready(state, 320, 28), 28, { expect: 321 }).state;
    assert.ok(state.players[1].hp < 10000);

    const twoC = run(fixture(150), 38, { expect: 412 }).state;
    const hit = waitUntil(twoC, (s) => s.players[0].actionId === 412 && s.players[1].hp < 10000);
    assert.ok(hit.players[1].actionId >= 50 && hit.players[1].actionId < 150);
    assert.deepEqual(run(hit, 46, { expect: 521 }).words, [8, 2, 74]);
    const primed = tick(tick(hit, 8), 2);
    assert.equal(primed.players[0].actionId, 412);
    assert.deepEqual(run(primed, 46, { expect: 521 }).words, [74]);

    state = run(fixture(80), 36, { expect: 401 }).state;
    run(ready(state, 401, 47), 47, { expect: 540 });
    state = run(fixture(), 40, { expect: 305 }).state;
    state = run(ready(state, 305, 49), 49, { expect: 560 }).state;
    state = waitUntil(
      state,
      (s) => s.players[0].actionId === 560 && s.players[0].collisionType === 1,
    );
    run(ready(state, 560, 8), 8, { expect: 208 });
  });

  test('2C to neutral HJ into a real j.A, j.6A, j.6C air chain', () => {
    let frame = 0;
    const step = (state, word = 0) => tick(state, word, frame++ === 0 ? 1 : 0);
    let state = run(fixture(49), 38, { step, expect: 412 }).state;
    state = run(ready(state, 412, 8, step), 8, { step, expect: 208 }).state;
    state = run(ready(state, 208, 28, step), 28, { step, expect: 306 }).state;
    state = run(ready(state, 306, 32, step), 32, { step, expect: 307 }).state;
    state = run(ready(state, 307, 39, step), 39, { step, expect: 415 }).state;
    assert.ok(state.players[1].hp < 9000);
  });

  test('blockstring delay offsets count active ticks and mask the end of the window', () => {
    const block = (s, w = 0) => tick(s, w, 8);
    const jab = run(fixture(60), 28, { step: block, expect: 300 }).state;
    const stopped = waitUntil(jab, (s) => s.players[0].collisionType === 2, block);
    assert.ok(stopped.players[0].hitstop > 0);
    assert.equal(masks(stopped).isCancelContext, true);
    assert.equal(
      masks(stopped).delayMask[28] & (1 << 14),
      0,
      '14 active frames exceeds the dial A window',
    );
    const results = [0, 4, 8].map((delay) => run(stopped, 28, { delay, step: block, expect: 320 }));
    assert.deepEqual(
      results.map((r) => r.active),
      [1, 5, 9],
    );
    assert.deepEqual(
      results.map((r) => r.words.length),
      [0, 4, 8].map((d) => stopped.players[0].hitstop + 1 + d),
    );

    // Spell time stop uses a separate clock and can overlap remaining hitstop.
    const stoppedAgain = copy(stopped);
    put16(stoppedAgain.players[1], timeStop, 3);
    const result = run(stoppedAgain, 28, { delay: 4, step: block, expect: 320 });
    assert.equal(result.active, 5);
    assert.equal(result.words.length, stopped.players[0].hitstop + 7);

    const dashHit = ready(run(fixture(), 40, { expect: 305 }).state, 305, 49);
    const fastest = run(dashHit, 49, { expect: 560 });
    const delayed = run(dashHit, 49, { delay: 14, expect: 560 });
    assert.equal(delayed.active - fastest.active, 14);
  });

  test('stand block, crouch block, real hit interruption, and cross-up guard direction', () => {
    const high = (s, w = 0) => tick(s, w, s.frame === base.frame ? 16 : 0);
    const low = (s, w = 0) => tick(s, w, s.frame === base.frame ? 18 : 0);
    const guarded = (macro, step) => {
      let s = fixture();
      const ex = createMacroExecutor({ side: 0, data });
      return waitUntil(
        s,
        (x) => x.players[0].actionId >= 150,
        (x) => {
          if (ex.needsDecision(x)) ex.startMacro(x, macro);
          return step(x, ex.nextWord(x));
        },
      );
    };
    assert.equal(guarded(2, high).players[0].actionId, 150);
    assert.equal(guarded(4, low).players[0].actionId, 154);
    assert.equal(guarded(2, low).players[0].actionId, 159);

    let state = fixture(80);
    const hold = createMacroExecutor({ side: 0, data });
    hold.startMacro(state, 4);
    assert.equal(hold.nextWord(state), 6);
    state = tick(state, 6);
    state.players[1].positionX = state.players[0].positionX - 40;
    assert.equal(state.players[0].direction, 1);
    assert.ok(hold.needsDecision(state));
    hold.startMacro(state, 4);
    assert.equal(hold.nextWord(state), 10);

    const jab = tick(fixture(55), 0, 16);
    const approach = waitUntil(jab, (s) => s.players[1].currentFrame === 5);
    const wait = createMacroExecutor({ side: 0, data });
    wait.startMacro(approach, 0);
    const struck = tick(approach, wait.nextWord(approach));
    assert.ok(wait.needsDecision(struck));
    assert.equal(wait.lastOutcome().interruptReason, 'hitstun');
  });

  test('ground and air border escapes and all available wake-up directions', () => {
    for (const [id, expected] of [
      [21, 220],
      [22, 222],
      [23, 223],
      [24, 224],
    ]) {
      const guarded = forceAction(fixture(), 151);
      const result = run(guarded, id, { expect: expected });
      assert.equal(result.state.players[0].maxSpirit, 800);
      assert.equal(result.words[0], 128);
    }
    for (const [id, expected] of [
      [23, 226],
      [24, 225],
    ]) {
      const guard = forceAction(fixture(), 158, true);
      run(guard, id, { expect: expected });
    }
    const guard = forceAction(fixture(), 151);
    guard.players[0].maxSpirit = 100;
    assert.equal(masks(guard).macroMask[21], 0);
    setWeather(guard, 0);
    assert.equal(run(guard, 21, { expect: 220 }).state.players[0].maxSpirit, 100);
    assert.equal(masks(forceAction(fixture(), 159)).macroMask[21], 0);

    for (const [macro, action] of [
      [25, 197],
      [26, 198],
      [27, 199],
    ]) {
      run(forceAction(fixture(), 98), macro, { expect: action });
    }
    for (const [macro, action] of [
      [25, 180],
      [26, 181],
    ]) {
      const hit = forceAction(fixture(), 71, true);
      hit.players[0].untech = 1;
      assert.equal(masks(hit).macroMask[macro], 0);
      hit.players[0].untech = 0;
      hit.players[0].realLimit = 100;
      assert.equal(masks(hit).macroMask[macro], 0);
      hit.players[0].realLimit = 0;
      run(hit, macro, { expect: action });
      hit.players[0].direction = -1;
      assert.deepEqual(run(hit, macro, { expect: action }).words, [macro === 25 ? 24 : 20]);
    }
  });

  test('both air-tech directions recover on the first tick after holding A', () => {
    for (const [macro, expected] of [
      [25, 180],
      [26, 181],
    ]) {
      const state = forceAction(tick(fixture(), 16), 71, true);
      assert.ok(state.players[0].prevWord & 16);
      state.players[0].untech = 0;
      const executor = createMacroExecutor({ side: 0, data, v3: true, actionable: true });
      executor.startMacro(state, macro);
      const word = executor.nextWord(state);
      assert.equal(word & 240, 32);
      assert.equal(tick(state, word).players[0].actionId, expected);
    }
  });

  test('cards use hand costs, cycle and use receipts, weather exceptions and A Penny Saved', () => {
    const hand = withCards(fixture(), 0, 108, 2);
    const ids = hand.players[0].hand.cards.map((card) => card.id);
    const cycled = run(hand, 52).state;
    assert.deepEqual(
      cycled.players[0].hand.cards.map((card) => card.id),
      [ids[1], ids[0]],
    );

    for (const [card, cost, side] of [
      [201, 3, 1],
      [202, 2, 0],
      [203, 5, 0],
      [204, 4, 0],
      [205, 5, 0],
    ]) {
      const ready = withCards(fixture(180, side), side, card, cost);
      assert.equal(ready.players[side].hand.cards[0].cost, cost);
      const cast = run(ready, 51, { side, expect: 400 + card }).state;
      const spent = waitUntil(cast, (s) => s.players[side].hand.used.includes(card));
      assert.equal(spent.players[side].hand.cards.length, 0);
      assert.equal(
        masks(withCards(fixture(180, side), side, card, cost - 1), side).macroMask[51],
        0,
      );
    }
    const cloudy = withCards(fixture(), 0, 204, 3);
    setWeather(cloudy, 2);
    run(cloudy, 51, { expect: 604 });
    const vapor = withCards(fixture(), 0, 203);
    setWeather(vapor, 11);
    assert.equal(masks(vapor).macroMask[51], 0, 'the opening weather tick shuffles the hand');
    const vaporHand = tick(vapor);
    const vaporCard = vaporHand.players[0].hand.cards[0];
    assert.ok(vaporCard.cost > 1);
    run(vaporHand, 51, { expect: 400 + vaporCard.id });
    run(withCards(fixture(), 0, 14), 51, { expect: 691 });
    run(withCards(fixture(), 0, 108), 51, { expect: 510 });
    run(withCards(fixture(), 0, 101), 51, { expect: 520 });
    const penny = withCards(fixture(), 0, 12);
    assert.equal(masks(penny).macroMask[51], 0);
    forceAction(penny, 151);
    const spentPenny = run(penny, 51, { expect: 151 }).state.players[0];
    assert.equal(spentPenny.spirit, 800);
    assert.equal(spentPenny.hand.cards[0].id, 12);
  });

  test('600 seeded decisions against normal Lua exercise masks and executor at engine speed', (t) => {
    return stress(t);
  });

  async function stress(t) {
    const options = {
      data,
      macroMask: new Uint8Array(MACRO_COUNT),
      delayMask: new Uint16Array(MACRO_COUNT),
    };
    let seed = 123;
    function pick(n) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed >>> 8) % n;
    }
    let state = copy(base);
    let driver = await loadYoumuDriver(data, { side: 1, seed: 99, difficulty: 'normal' });
    let executor = createMacroExecutor({ side: 0, data });
    let frames = 0,
      decisions = 0,
      rounds = 1,
      committed = 0,
      interrupted = 0,
      maskMs = 0;
    const started = performance.now();
    while (frames < 16000) {
      if (state.matchState !== fighting) {
        assert.deepEqual(driver.status().errors, []);
        state = startYoumuDeckMatch(data, ++rounds);
        executor = createMacroExecutor({ side: 0, data });
        driver = await loadYoumuDriver(data, { side: 1, seed: 99 + rounds, difficulty: 'normal' });
      }
      if (executor.needsDecision(state)) {
        const last = executor.lastOutcome();
        committed += +last.committed;
        interrupted += +last.interrupted;
        assert.notEqual(last.interruptReason, 'command-rejected', JSON.stringify(last));
        if (decisions === 600) break;
        const beforeMask = performance.now();
        const choices = extractMacroMasks(state, 0, options);
        maskMs += performance.now() - beforeMask;
        verifyMask(state, choices);
        const legal = [];
        for (let id = 0; id < MACRO_COUNT; id++) if (choices.macroMask[id]) legal.push(id);
        const macro = legal[pick(legal.length)];
        const allowed = DELAY_BUCKETS.filter((_, index) => choices.delayMask[macro] & (1 << index));
        executor.startMacro(state, macro, allowed[pick(allowed.length)]);
        decisions++;
      }
      assert.ok(extractMacroExtraFeatures(state, 0).every(Number.isFinite));
      state = tick(state, executor.nextWord(state), driver.word(state));
      frames++;
    }
    assert.equal(decisions, 600);
    assert.ok(committed > 400);
    assert.deepEqual(driver.status().errors, []);
    const ms = performance.now() - started;
    t.diagnostic(
      `${decisions} decisions, ${frames} engine frames, ${committed} committed, ${interrupted} interrupted, ` +
        `${((frames / ms) * 1000).toFixed(1)} mask + Lua + step FPS, ${((decisions / maskMs) * 1000).toFixed(0)} masks/s`,
    );
  }
}

{
  const stop = timeStop;
  const data = await loadMatchData(5, 0);
  const seed = startMatch(data, 5, 7, 14, 0);
  const opts = { data, actionable: true, v3: true };
  const tick = (s, w = 0) => advance(s, w, 0, data, {});
  const tape = [seed];
  for (let f = 1; f <= 103; f++) tape.push(tick(tape.at(-1), f === 1 ? 66 : 0));

  test('executor inputs reach 307 on F7, and blocked 4A/2A resets on F34/F36', () => {
    for (const [normal, jump, attack] of [
      [0, 1, 7],
      [29, 28, 34],
      [30, 30, 36],
    ]) {
      const trial = tkTrial(data, { normal });
      assert.deepEqual([trial.jump, trial.attack, trial.height], [jump, attack, 17.5]);
    }
    assert.equal(tkTrial(data, { distance: 110 }).advantage, 2);
    assert.equal(tkTrial(data, { distance: 185, low: true }).advantage, 8);
    for (const [low, guard, adv] of [
      [false, 152, 1],
      [true, 165, 7],
    ]) {
      const t = tkTrial(data, { low });
      assert.deepEqual([t.guard, t.advantage], [guard, adv]);
    }
  });

  test('each mailbox write at F102 drops and at F103 is delivered, including motion prefixes', () => {
    for (const [macro, word, start, seq] of [
      [49, [2, 0, 34], 85, 8],
      [39, [72], 82, 3],
      [38, [66], 92, 5],
      [37, [64], 86, 2],
      [50, [2, 0, 66], 78, 8],
    ]) {
      for (const delta of [0, 1]) {
        let state = tape[start - 1 + delta];
        assert.equal(extractMacroMasks(state, 0, { data, actionable: true }).delayMask[macro], 1);
        assert.equal(extractMacroMasks(state, 0, opts).delayMask[macro], delta);
        const executor = createMacroExecutor({ ...opts, side: 0 });
        if (delta) executor.startMacro(state, macro);
        else assert.throws(() => executor.startMacro(state, macro), /Illegal macro/);
        let spent = 0;
        const stats = {
          event(e) {
            if (e.side === 0 && e.kind === 'spiritSpent') spent += e.amount;
          },
        };
        for (let f = start + delta; f <= 102 + delta; f++)
          state = advance(state, word[f - start - delta] ?? 0, 0, data, { stats });
        assert.equal(persistentMyon(state, 0).sequenceId, delta ? seq : 0);
        assert.equal(spent, 200);
      }
    }
  });

  test('busy duration follows 6C bounds and 22B speed decay with busy byte clear', () => {
    for (const [words, seq] of [
      [[72], 3],
      [[2, 0, 34], 8],
    ]) {
      let state = seed,
        ticks = 0;
      do {
        state = tick(state, words[ticks++] ?? 0);
      } while (persistentMyon(state, 0).sequenceId !== seq && ticks < 40);
      assert.equal(state.players[0].mem[2257], 0);
      const predicted = myonBusyFrames(state, 0, data);
      let branch = state;
      for (let i = 1; i <= predicted; i++) {
        branch = tick(branch);
        assert.equal(persistentMyon(branch, 0).sequenceId, i === predicted ? 0 : seq);
      }
      // Put the owner in neutral while keeping the verified busy object.
      setAction(context(state, data, {}), state.players[0], 0);
      assert.equal(extractMacroMasks(state, 0, opts).macroMask[38], 0);
    }
  });

  test('V3 preserves prefixes, measures persistent Myon, active cover, guard poses and BE', () => {
    const state = structuredClone(tape[25]),
      q = state.players[1],
      m = persistentMyon(state, 0);
    const extra = extractMacroExtraFeatures(state, 0, { ...opts, cancelContactAge: 6 });
    assert.equal(61 + extra.length, MACRO_V3_SELF_DIM);
    assert.deepEqual(
      extra.slice(0, 16),
      extractMacroExtraFeatures(state, 0, { data, actionable: true }),
    );
    assert.ok(extra.every(Number.isFinite));
    assert.equal(extra[16], 1);
    assert.equal(extra[26], 1);
    assert.equal(extra[30], Math.fround((91 - m.currentFrame) / 90));
    assert.ok(coverShots(state, 0).length > 0);
    assert.equal(extra[33], coverShots(state, 0).length / 4);
    assert.equal(extra.at(-1), Math.fround(0.2));
    for (const [id, index] of [
      [152, 93],
      [154, 94],
      [158, 95],
      [161, 96],
      [165, 97],
      [143, 98],
    ]) {
      setAction(context(state, data, {}), q, id);
      q.positionX = 1200;
      q.positionY = id === 158 ? 100 : 0;
      q.hitstop = 3;
      q.poseFrame = 1;
      const env = macroEnvFeatures(state, 0, MACRO_V3_ENV_DIM, data);
      assert.deepEqual(env.slice(0, 91), macroEnvFeatures(state, 0, 91));
      assert.ok(env.every(Number.isFinite));
      assert.equal(env[index], 1);
      assert.equal(env[92], 1);
      const sum = data
        .actionSequences(0, id)
        .sequences[0].poses.reduce((n, p) => n + p.duration, 0);
      assert.equal(env[99], id === 143 ? 0 : Math.fround((sum + 2) / 40));
      assert.equal(env[100], +(id <= 158 && id >= 150));
    }
    const clock = createCancelClock(),
      p = state.players[0];
    p.poseCancellable = true;
    p.collisionType = 2;
    p.hitstop = 0;
    assert.equal(clock(state, 0), 0);
    state.frame++;
    assert.equal(clock(state, 0), 1);
    state.frame++;
    p.hitstop = 2;
    clock(state, 0);
    state.frame++;
    assert.equal(clock(state, 0), 2);
    p.actionId = 0;
    state.frame++;
    assert.equal(clock(state, 0), 0);
  });

  test('gate separates owner hitstop from object time and honors spell freeze', () => {
    for (const spell of [false, true]) {
      const state = structuredClone(tape[90]);
      if (spell) state.players[1].mem[stop] = 4;
      else state.players[0].hitstop = 4;
      const masks = extractMacroMasks(state, 0, opts);
      assert.equal(masks.macroMask[38], spell ? 0 : 1);
    }
  });

  test('a Myon cancel can keep later buckets when delay zero drops', () => {
    let state = structuredClone(tape[83]);
    const p = state.players[0];
    setAction(context(state, data, {}), p, 330);
    p.collisionType = 2;
    const masks = extractMacroMasks(state, 0, opts);
    assert.equal(masks.macroMask[38], 1);
    assert.equal(masks.delayMask[38], 0x0ff0);
    const executor = createMacroExecutor({ side: 0, ...opts });
    assert.throws(() => executor.startMacro(state, 38, 2), /Illegal macro/);
    executor.startMacro(state, 38, 4);
    for (let f = 84; f <= 103; f++) state = tick(state, executor.nextWord(state));
    assert.equal(persistentMyon(state, 0).sequenceId, 5);
  });

  test('set holdout is stable across ordering, repeated rounds and mirror perspectives', () => {
    const rows = Array.from({ length: 32 }, (_, i) => ({ oppId: i % 4, set: String(i) }));
    const held = benchmarkSets(rows);
    assert.equal(held.size, 8);
    assert.deepEqual(benchmarkSets([...rows, ...rows].reverse()), held);
    for (const char of [0, 1, 2, 3])
      assert.equal(rows.filter((r) => r.oppId === char && held.has(r.set)).length, 2);
  });

  test('5C shots do not count as ground 2C cover, and spell lock follows 602', () => {
    let state = tick(seed, 64);
    for (let i = 0; i < 35; i++) state = tick(state);
    assert.ok(state.objectManagers[0].slots.some((o) => o?.actionId === 801 && o.sequenceId === 0));
    assert.equal(coverShots(state, 0).length, 0);
    setAction(context(state, data, {}), state.players[0], 602);
    state = tick(state);
    assert.equal(persistentMyon(state, 0).sequenceId, 6);
    const duration = myonBusyFrames(state, 0, data);
    assert.ok(duration > 1 && duration < 600);
    for (let i = 0; i < duration - 1; i++) state = tick(state);
    assert.notEqual(persistentMyon(state, 0).sequenceId, 0);
    assert.equal(persistentMyon(tick(state), 0).sequenceId, 0);
  });
}

{
  const MACRO_NAMES = GENERIC_MACRO_NAMES;
  const DELAY_BUCKETS = GENERIC_DELAY_BUCKETS;
  const createMacroExecutor = createGenericExecutor;
  const extractMacroMasks = extractGenericMasks;
  const specials = {
    0: [
      [500, 560, 520, 0],
      [502, 0, 522, 0],
    ],
    2: [
      [540, 500, 520, 560],
      [542, 502, 0, 0],
    ],
    6: [
      [500, 540, 520, 560],
      [0, 0, 0, 560],
    ],
    7: [
      [520, 560, 500, 0],
      [522, 0, 502, 0],
    ],
  };
  for (const charId of [0, 2, 6, 7])
    test('live commands, aliases and cards for character ' + charId, async () => {
      const data = await loadMatchData(charId, charId),
        options = { data, charId, side: 0 };
      const seed = startMatch(data, charId, 17, 14, charId);
      function fixture(id = 0, air = false) {
        const s = copy(seed),
          p = s.players[0];
        p.positionX = 350;
        s.players[1].positionX = 400;
        if (air) p.positionY = 190;
        setAction(context(s, data, {}), p, id);
        return s;
      }
      function execute(s, name, expected, { hold = false, delay = 0, label = true } = {}) {
        const m = MACRO_NAMES.indexOf(name);
        const masks = extractMacroMasks(s, 0, options);
        if (expected === null) {
          assert.equal(masks.macroMask[m], 0, name + ' alias/unavailable');
          return;
        }
        assert.ok(
          masks.delayMask[m] & (1 << DELAY_BUCKETS.indexOf(delay)),
          name + ' masked on ' + s.players[0].actionId,
        );
        const exec = createMacroExecutor(options);
        exec.startMacro(s, m, delay);
        let old, word;
        for (let i = 0; i < 154 && !exec.needsDecision(s); i++) {
          old = s.players[0];
          word = exec.nextWord(s);
          assert.equal(word, exec.nextWord(s));
          s = advance(s, word, 0, data, {});
        }
        assert.ok(exec.lastOutcome().committed, name + ' rejected');
        if (hold) assert.equal(word, expected, name);
        else {
          assert.equal(s.players[0].actionId, expected, name);
          if (label)
            assert.equal(
              labelGenericEvent(old, s.players[0], options)?.macro,
              m,
              name + ' replay label',
            );
        }
        return s;
      }
      const ground = fixture(),
        air = fixture(9, true);
      const table = genericMoveTable(seed, 0, options);
      assert.equal(MACRO_NAMES.length, 55);
      assert.deepEqual(DELAY_BUCKETS, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
      for (const [i, s] of [ground, air].entries()) {
        const normals = i
          ? [
              306,
              null,
              308,
              null,
              307,
              309,
              404,
              406,
              null,
              414,
              416,
              [2, 7].includes(charId) ? 415 : null,
            ]
          : [
              300,
              330,
              303,
              304,
              302,
              null,
              400,
              402,
              charId === 7 ? null : 401,
              410,
              412,
              [2, 7].includes(charId) ? 411 : null,
            ];
        normals.forEach((id, j) => execute(s, MACRO_NAMES[28 + j], id));
        for (let slot = 0; slot < 4; slot++)
          for (let button = 0; button < 2; button++) {
            const first = specials[charId][i][slot];
            execute(s, MACRO_NAMES[43 + 2 * slot + button], first ? first + button : null);
          }
        for (const [j, id] of [305, 408, 418].entries())
          execute(s, MACRO_NAMES[40 + j], i || charId === 6 ? null : id);
        const features = extractGenericMacroExtraFeatures(s, 0, options);
        assert.ok(features.length === 16 && features.every(Number.isFinite));
        assert.throws(() => extractMacroMasks(s, 0, { data, charId: 19 }), /mismatch/);
      }
      assert.ok(table.ground.A.includes(301));
      execute(ground, 'BACK_HIGH_GUARD', 4, { hold: true });
      execute(ground, 'LOW_GUARD', 6, { hold: true });
      for (const [macro, attack] of [
        [2, 16],
        [4, 18],
      ]) {
        let state = fixture();
        const defender = createMacroExecutor(options);
        for (let frame = 0; frame < 40; frame++) {
          if (defender.needsDecision(state)) defender.startMacro(state, macro);
          state = advance(state, defender.nextWord(state), frame === 0 ? attack : 0, data, {});
          if (state.players[0].actionId >= 150 && state.players[0].actionId <= 166) break;
        }
        assert.ok(
          state.players[0].actionId >= 150 && state.players[0].actionId <= 166,
          'live guard ' + MACRO_NAMES[macro],
        );
        assert.equal(state.players[0].hp, ground.players[0].hp);
      }
      execute(air, 'FLY_9', 214);
      execute(fixture(151), 'BORDER_ESCAPE_FORWARD', 223);
      for (const [m, id] of [
        [25, 180],
        [26, 181],
      ]) {
        const s = fixture(71, true);
        s.players[0].untech = 0;
        execute(s, MACRO_NAMES[m], id);
      }
      for (const [m, id] of [
        [25, 197],
        [26, 198],
        [27, 199],
      ])
        execute(fixture(98), MACRO_NAMES[m], id);
      function withCard(card) {
        const s = fixture(),
          p = s.players[0],
          ctx = context(s, data, {});
        p.deck = [card, 0, 0, 0, 0];
        for (let i = 0; i < 5; i++) assert.ok(drawCard(ctx, p));
        return s;
      }
      const spell = [...data.cardTable(charId).keys()].find((id) => id >= 200 && id < 300);
      for (const card of [0, spell, ...Array.from({ length: 12 }, (_, i) => 100 + i)]) {
        if (card >= 100 && !data.cardTable(charId).has(card)) continue;
        const s = withCard(card),
          raw = advance(s, 512, 0, data, {}).players[0];
        const resolved = resolveGenericTopCard(s, 0, options);
        assert.equal(resolved.activate, raw.actionId);
        if (card >= 100 && card <= 111) {
          assert.equal(resolved.slot, (card - 100) % 4);
          assert.equal(resolved.variant, Math.floor((card - 100) / 4));
          assert.equal(resolved.upgrade, 690);
        }
        assert.ok(raw.actionId >= 300, 'card ' + card + ' raw dispatch');
        const result = execute(s, 'ACTIVATE_TOP_CARD', raw.actionId);
        if (card >= 100 && card < 200) {
          execute(s, 'UPGRADE_TOP_SKILL', 690);
          assert.ok(result.players[0].mem[1700 + card - 100] >= 1, 'skill card installed');
          const updated = genericMoveTable(result, 0, options);
          const ready = fixture();
          for (const offset of [1700, 1732])
            ready.players[0].mem.set(result.players[0].mem.subarray(offset, offset + 16), offset);
          for (const [name, ids] of Object.entries(updated.ground)) {
            if (!/^(236|623|214|22)[BC]$/.test(name)) continue;
            execute(ready, name, ids[0]);
          }
        }
      }
    });
  test('computed coverage matches the verified decision counts from five distinct replays per character', async () => {
    const { audit } = await import('../../ml/eval/audits/audit-generic-macros.ts');
    const report = await audit();
    assert.deepEqual(
      report.groups.map((g) => g.charId),
      [0, 2, 6, 7],
    );
    for (const g of report.groups) {
      assert.equal(new Set(g.rows.map((r) => r.file)).size, 5);
      assert.equal(
        g.decisions,
        g.rows.reduce((n, r) => n + r.decisions, 0),
      );
      assert.equal(
        g.valid,
        g.rows.reduce((n, r) => n + r.valid, 0),
      );
      for (const row of g.rows)
        assert.equal(
          row.decisions - row.valid,
          Object.values(row.failures).reduce((a, b) => a + b, 0),
        );
      assert.equal(g.percent, (100 * g.valid) / g.decisions);
      assert.ok(g.commands > 0 && g.valid <= g.decisions);
    }
  });

  test('generic export, tagged rival loading, and P1 worker IPC', async (t) => {
    const { spawnSync } = await import('node:child_process');
    const { mkdtemp, mkdir, rm, writeFile } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { parseReplayBinary } = await import('../../ml/datasets/replay-io.ts');
    const dir = await mkdtemp(join(tmpdir(), 'generic-macro-test-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const run = (args, input) => {
      const r = spawnSync(process.execPath, ['--single-threaded', ...args], {
        input,
        windowsHide: true,
      });
      // The 250-frame export is too short to exercise the core observation columns.
      assert.equal(r.status, 1, r.stderr.toString());
      assert.match(r.stderr.toString(), /health gate #1 failed/);
      return r.stdout;
    };
    const corpus = new URL('../../data/web-collect-rep/soku-top10-high/', import.meta.url);
    const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
    const row = manifest.replays.find((r) => r.characters[1] === 2 && r.characters[0] !== 2);
    const raw = await readFile(new URL(row.file, corpus)),
      parsed = parseReplayBinary(raw);
    const header = raw.length - parsed.frameCount * 4,
      frames = 250;
    const prefix = raw.subarray(0, header + frames * 4);
    prefix.writeUInt32LE(frames * 2, header - 4);
    await mkdir(join(dir, 'inputs'));
    await writeFile(join(dir, 'inputs', 'sample.rep'), prefix);
    run([
      'ml/datasets/export-macro-dataset.ts',
      '--generic-macro',
      '--target-char',
      '2',
      '--replays',
      join(dir, 'inputs'),
      '--out',
      join(dir, 'data'),
    ]);
    const meta = JSON.parse(await readFile(join(dir, 'data', 'meta.json')));
    const health = JSON.parse(await readFile(join(dir, 'data', 'health.json')));
    assert.equal(health.passed, false);
    assert.equal(health.invalid_token_count, 0);
    assert.ok(health.checks.unexpected_constant_columns.value.length > 0);
    assert.deepEqual(
      [meta.macroMode, meta.charId, meta.selfDim, meta.envDim, meta.episodes[0].side],
      ['generic', 2, 77, 91, 1],
    );
    assert.ok(meta.valid > 0);
    const path = 'models/sakuya_ppo_macro_v3_4_normal_final.json';
    const { loadModel, createAgent, makeRng } = await import('../../agents/neural/policy.ts');
    const { singleStep } = await import('../helpers/worker-step.ts');
    const policy = await loadModel(migratedActor(path));
    assert.equal(policy.charId, 2);
    const data = await loadMatchData(6, 2);
    const rival = createAgent(policy, { side: 1, data, rng: makeRng(7) });
    const result = await singleStep(
      data,
      { kind: 'match', characters: [6, 2], seed: 7 },
      {
        id: 'rival',
        reset() {},
        step({ state }) {
          return rival.word(state, 0);
        },
      },
    );
    assert.equal(result.durationFrames, 1);
    assert.ok(result.truncated);
  });

  test('all sixteen delays cancel a live Sakuya 5B on the selected active tick', async () => {
    const data = await loadMatchData(2, 2),
      options = { data, charId: 2, side: 0 };
    let base = startMatch(data, 2, 7, 14, 2);
    base = advance(base, 32, 0, data, {});
    for (let i = 0; i < 26; i++) base = advance(base, 0, 0, data, {});
    assert.equal(base.players[0].actionId, 400);
    assert.equal(extractMacroMasks(base, 0, options).delayMask[8], 65535);
    for (const delay of DELAY_BUCKETS) {
      let state = base;
      const executor = createMacroExecutor(options);
      executor.startMacro(state, 8, delay);
      for (let i = 0; i <= delay; i++) {
        assert.equal(executor.needsDecision(state), false);
        state = advance(state, executor.nextWord(state), 0, data, {});
        assert.equal(state.players[0].actionId, i < delay ? 400 : 208);
      }
      assert.ok(executor.needsDecision(state) && executor.lastOutcome().committed);
    }
  });

  // Sample only oracle decisions, so an optimized mask cannot hide a missing row.
  // The replay advances with both recorded inputs. Counterfactual commands use
  // both the neutral opponent assumed by plansFor and the recorded opponent.
  test('high-Elo replay masks, delay buckets and live words match the step oracle', async (t) => {
    const oracle = await import('../helpers/generic-macros-oracle.mjs');
    const { parseReplayBinary } = await import('../../ml/datasets/replay-io.ts');
    const { initialize, fighting } = await import('../../battle/queries/replay.ts');
    const { replayStepper } = await import('../../battle/engine.ts');
    const { genericAdvanceOptions } = await import('../../macro/timeline/generic.ts');
    const corpus = new URL('../../data/web-collect-rep/soku-top10-high/', import.meta.url);
    const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
    const excluded = benchmarkSets(manifest.replays);
    const totals = {
      frames: 0,
      entries: 0,
      cancelFrames: 0,
      cancelLegal: 0,
      plans: 0,
      words: 0,
      committed: 0,
      oracleMs: 0,
      optimizedMs: 0,
      inheritedInterrupts: {},
      replayWords: 0,
      replayCommitted: 0,
    };
    for (const charId of [2, 6, 7, 0]) {
      const ranked = manifest.replays
        .filter(
          (r) => r.verified?.ok && !excluded.has(String(r.set)) && r.characters.includes(charId),
        )
        .sort(
          (a, b) =>
            b.ratings[b.characters.indexOf(charId)] - a.ratings[a.characters.indexOf(charId)],
        );
      const sets = new Set();
      for (const row of ranked) {
        if (sets.has(row.set)) continue;
        sets.add(row.set);
        const side = row.characters.indexOf(charId);
        const replay = parseReplayBinary(await readFile(new URL(row.file, corpus)));
        const data = await loadMatchData(row.characters),
          options = { data, charId, side };
        const state = initialize(replay, data, {}),
          tick = replayStepper(state, data);
        let sampled = 0;
        while (sampled < 52 && state.inputIndex < replay.frameCount && state.matchState !== 5) {
          const index = state.inputIndex;
          if (
            state.matchState === fighting &&
            index >= Math.floor((sampled * replay.frameCount) / 62)
          ) {
            const start = copy(state);
            const mark = performance.now();
            const expected = oracle.extractMacroMasks(start, side, options);
            const oldMs = performance.now() - mark;
            if (oracle.hasMacroDecision(start, side, expected)) {
              const begin = performance.now();
              const actual = extractMacroMasks(start, side, options);
              const newMs = performance.now() - begin;
              const at = [charId, row.file, index, state.players[side].actionId].join('/');
              const p1 = replay.player1.inputWords[index],
                p2 = replay.player2.inputWords[index];
              assert.deepEqual(
                advance(start, p1, p2, data, genericAdvanceOptions),
                advance(state, p1, p2, data, {}),
                at + ' live worker step',
              );
              assert.deepEqual(start, state, at + ' forecast changed the replay state');
              assert.deepEqual(actual.macroMask, expected.macroMask, at);
              assert.deepEqual(actual.delayMask, expected.delayMask, at);
              assert.equal(actual.isCancelContext, expected.isCancelContext, at);
              assert.equal(actual.legalMacroCount, expected.legalMacroCount, at);
              // Exclude both implementations' one-time character setup from timing.
              if (sampled > 0) {
                totals.oracleMs += oldMs;
                totals.optimizedMs += newMs;
              }
              sampled++;
              totals.frames++;
              totals.entries += MACRO_NAMES.length;
              totals.cancelFrames += Number(expected.isCancelContext);
              for (let m = 0; m < MACRO_NAMES.length; m++) {
                const bits = expected.delayMask[m];
                if (expected.isCancelContext && bits) totals.cancelLegal++;
                for (let b = 0; b < DELAY_BUCKETS.length; b++) {
                  if (!(bits & (1 << b))) continue;
                  for (const recordedOpponent of [false, true]) {
                    const ref = oracle.createMacroExecutor(options),
                      live = createMacroExecutor(options);
                    let branch = start,
                      frames = 0;
                    ref.startMacro(branch, m, DELAY_BUCKETS[b]);
                    live.startMacro(branch, m, DELAY_BUCKETS[b]);
                    while (!ref.needsDecision(branch) && ref.status().active) {
                      assert.ok(++frames <= 360, at);
                      const word = ref.nextWord(branch);
                      assert.equal(live.nextWord(branch), word, at);
                      const tape = side ? replay.player1 : replay.player2;
                      const other = recordedOpponent
                        ? (tape.inputWords[branch.inputIndex] ?? 0)
                        : 0;
                      branch = advance(branch, side ? other : word, side ? word : other, data, {});
                      live.needsDecision(branch);
                    }
                    const outcome = live.lastOutcome();
                    assert.deepEqual(outcome, ref.lastOutcome(), at);
                    assert.equal(live.status().active, false, at);
                    if (recordedOpponent) {
                      totals.replayWords += frames;
                      totals.replayCommitted += Number(outcome.committed);
                    } else {
                      if (!outcome.committed) {
                        const key = [charId, m, outcome.interruptReason].join('/');
                        totals.inheritedInterrupts[key] =
                          (totals.inheritedInterrupts[key] ?? 0) + 1;
                      }
                      totals.plans++;
                      totals.words += frames;
                      totals.committed += Number(outcome.committed);
                    }
                  }
                }
              }
            }
          }
          tick(replay.player1.inputWords[index], replay.player2.inputWords[index]);
        }
        assert.equal(sampled, 52);
        if (sets.size === 2) break;
      }
      assert.equal(sets.size, 2);
    }
    assert.equal(totals.frames, 416);
    t.diagnostic(JSON.stringify(totals));
  });
}

{
  const youmuMasks = extractMacroMasks;
  const genericMasks = extractGenericMasks;
  const hasMacroDecision = hasGenericDecision;
  const root = new URL('../../data/web-collect-rep/', import.meta.url);
  // The Youmu planner uses the original immutable engine probe with this option.
  // The generic oracle independently walks every counterfactual with advance().
  const immutableProbe = { cloneFrame: structuredClone };
  const replayCount = 3;
  const samplesPerReplay = 180;

  async function replayRows(charId) {
    const corpus = new URL(charId === 13 ? 'soku-iku-high/' : 'soku-top10-high/', root);
    const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
    const excluded = benchmarkSets(manifest.replays);
    const rows = manifest.replays
      .filter(
        (row) =>
          row.verified?.ok &&
          !excluded.has(String(row.set)) &&
          row.characters.includes(5) &&
          row.characters.includes(charId),
      )
      .sort(
        (a, b) =>
          b.ratings[b.characters.indexOf(charId)] - a.ratings[a.characters.indexOf(charId)] ||
          a.file.localeCompare(b.file),
      );
    const uniqueSets = Map.groupBy(rows, (row) => row.set);
    return [...uniqueSets.values()].slice(0, replayCount).map(([row]) => new URL(row.file, corpus));
  }

  test('Youmu V4 and five generic rivals match immutable probes on real replay frames', async (t) => {
    let comparisons = 0;
    let genericPlanCount = 0,
      youmuLaunches = 0;
    const coverage = {};
    function record(label, condition) {
      if (condition) coverage[label] = (coverage[label] ?? 0) + 1;
    }
    for (const charId of [2, 7, 0, 6, 13]) {
      const files = await replayRows(charId);
      assert.equal(files.length, replayCount);
      const data = await loadMatchData(5, charId);
      for (const file of files) {
        const replay = parseReplayBinary(await readFile(file));
        const side = Number(replay.player2.character.id === charId);
        const state = initialize(replay, data, {});
        const tick = replayStepper(state, data);
        const options = { data, charId };
        const v4 = { data, v4: true };
        let sampled = 0;
        while (
          sampled < samplesPerReplay &&
          state.inputIndex < replay.frameCount &&
          state.matchState !== 5
        ) {
          if (
            state.matchState === fighting &&
            state.inputIndex >=
              Math.floor(((sampled + 1) * replay.frameCount) / (samplesPerReplay + 22))
          ) {
            const frame = copy(state);
            const info = `${charId}/${file.pathname.split('/').at(-1)}/${state.frame}`;
            const youmu = youmuMasks(frame, 1 - side, v4);
            assert.deepEqual(
              youmu,
              youmuMasks(frame, 1 - side, { ...v4, advanceOptions: immutableProbe }),
              'Youmu ' + info,
            );
            const masks = genericMasks(frame, side, options);
            assert.deepEqual(masks, genericOracle(frame, side, options), 'Generic ' + info);
            if (isKnownForcedTick(frame, side, charId, data)) {
              assert.equal(hasMacroDecision(frame, side, masks), false, 'Forced ' + info);
              record('known forced', true);
            }
            const plans = genericPlans(frame, side, options);
            const lazy = createLazyPlanSession(frame, side, options);
            assert.equal(
              lazy.hasDecision(),
              hasMacroDecision(frame, side, masks),
              'Lazy forced ' + info,
            );
            const expected = oraclePlans(frame, side, options);
            // Use a different recipe order at each frame to exercise checkpoint
            // reuse when the preceding probe was a different command.
            for (let i = 0; i < MACRO_COUNT; i++) {
              const macro = (state.frame + i * 17) % MACRO_COUNT;
              assert.equal(
                lazy.planSingleMacro(macro),
                Boolean(masks.macroMask[macro]),
                `Lazy macro ${info}/${macro}`,
              );
              if (!masks.macroMask[macro]) continue;
              const { bits, row } = lazy.completeMacro(macro);
              assert.equal(bits, masks.delayMask[macro], `Lazy delay mask ${info}/${macro}`);
              assert.deepEqual(row, plans.rows[macro], `Lazy plan ${info}/${macro}`);
              assert.equal(
                lazy.hasDecision(macro),
                hasMacroDecision(frame, side, masks),
                `Lazy decision ${info}/${macro}`,
              );
            }
            for (const [macro, row] of expected.entries()) {
              for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
                const plan = plans.rows[macro]?.[bucket];
                const oracle = row.get(delay);
                assert.deepEqual(
                  plan && { ids: undefined, ...plan },
                  oracle && { ids: undefined, ...oracle },
                  `Generic plan ${info}/${macro}/${delay}`,
                );
                if (plan) genericPlanCount++;
              }
            }
            for (let macro = 0; macro < MACRO_COUNT; macro++) {
              for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
                if (!(youmu.delayMask[macro] & (1 << bucket))) continue;
                const executor = createMacroExecutor({ ...v4, side: 1 - side });
                const oracle = createMacroExecutor({
                  ...v4,
                  side: 1 - side,
                  advanceOptions: immutableProbe,
                });
                executor.startMacro(frame, macro, delay);
                oracle.startMacro(frame, macro, delay);
                assert.equal(
                  executor.nextWord(frame),
                  oracle.nextWord(frame),
                  'Youmu executor word ' + info,
                );
                assert.deepEqual(
                  executor.status(),
                  oracle.status(),
                  'Youmu executor status ' + info,
                );
                youmuLaunches++;
              }
            }
            assert.deepEqual(frame, state, 'Probe mutated observation ' + info);
            comparisons += 2;
            sampled++;
            const myon = persistentMyon(frame, 1 - side);
            record('active Myon', myon?.sequenceId > 0);
            if (myon?.sequenceId > 0) {
              const ungated = youmuMasks(frame, 1 - side, { ...v4, myonDeliveryGate: false });
              record(
                'Myon gate rejected a delay bit',
                ungated.delayMask.some((bits, i) => bits & ~youmu.delayMask[i]),
              );
            }
            for (const p of frame.players) {
              const id = p.actionId,
                card = p.hand.cards[0]?.id;
              record(
                'recovery boundary',
                id > 3 && p.poseId + 1 >= p.sequenceLength && p.poseFrame + 1 >= p.poseDuration,
              );
              record('landing', p.positionY > 0 && p.positionY + p.speedY <= 0);
              record('flight release', id === 214 && p.sequenceId >= 5);
              record('guard', id >= 150 && id <= 166);
              record('hitstun', id >= 50 && id < 150);
              record('cancel window', id >= 300 && id < 600 && p.poseCancellable);
              record('skill cards', card >= 100 && card < 200);
              record('spell cards', card >= 200);
              record('system cards', card < 100);
              record('card cycling', p.hand.cards.length > 1);
              record('buffered buttons', Object.values(p.inputData.bufferedKeyInput).some(Boolean));
            }
          }
          const i = state.inputIndex;
          tick(replay.player1.inputWords[i], replay.player2.inputWords[i]);
        }
        assert.equal(sampled, samplesPerReplay, file.pathname);
      }
    }
    assert.equal(comparisons, 2 * 5 * replayCount * samplesPerReplay);
    for (const key of [
      'known forced',
      'active Myon',
      'Myon gate rejected a delay bit',
      'recovery boundary',
      'landing',
      'flight release',
      'guard',
      'hitstun',
      'cancel window',
      'skill cards',
      'spell cards',
      'system cards',
      'card cycling',
      'buffered buttons',
    ])
      assert.ok(coverage[key] > 0, 'Missing replay coverage: ' + key);
    t.diagnostic(
      JSON.stringify({
        comparisons,
        genericPlanCount,
        youmuLaunches,
        macroBits: comparisons * MACRO_COUNT,
        delayBits: comparisons * MACRO_COUNT * DELAY_BUCKETS.length,
        coverage,
      }),
    );
  });
}
