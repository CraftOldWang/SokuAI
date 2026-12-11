import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import test from 'node:test';
import { advance, copy, loadMatchData } from '../battle/engine.mjs';
import { cloneYoumuTrainingFrame } from '../battle/advance-frame.mjs';
import {
  Eb as context,
  Ha as fighting,
  W as timeStop,
  ba as weather,
  sa as setAction,
  ua as drawCard,
} from '../battle/game-rules.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import { startYoumuDeckMatch } from './youmu-decks.mjs';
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
  hasMacroDecision,
} from './macros.mjs';

const data = await loadMatchData(5, 5);
const base = startYoumuDeckMatch(data, 1);

function fixture(distance = 65, side = 0) {
  const state = copy(base);
  state.players[side].positionX = side ? 500 : 200;
  state.players[1 - side].positionX = state.players[side].positionX + (side ? -distance : distance);
  return state;
}

function tick(state, word = 0, opponent = 0, side = 0) {
  return side ? advance(state, opponent, word, data, {}) : advance(state, word, opponent, data, {});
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
    assert.equal(controller.nextWord(state), word, 'a second read of a tick yields the same word');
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
  if (expect !== undefined) assert.equal(state.players[side].actionId, expect, MACRO_NAMES[macro]);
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
  assert.deepEqual(DELAY_BUCKETS, [0, 1, 2, 4, 8, 14]);
  assert.equal(DEFAULT_HOLD_CADENCE, 4);
  assert.deepEqual(
    base.players.map((p) => p.deck.length),
    [20, 20],
  );
  const macroMask = new Uint8Array(55),
    delayMask = new Uint8Array(55);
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
      if (macro <= 4) assert.equal(words.length, DEFAULT_HOLD_CADENCE);
    }
    const dash = run(fixture(100, side), 11, { side, expect: 200 }).state;
    const held = run(dash, 11, { side, expect: 200 });
    assert.deepEqual(held.words, Array(4).fill(side ? 4 : 8));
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
    masks(stopped).delayMask[28] & (1 << 5),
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
    assert.equal(masks(withCards(fixture(180, side), side, card, cost - 1), side).macroMask[51], 0);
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
    delayMask: new Uint8Array(MACRO_COUNT),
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
