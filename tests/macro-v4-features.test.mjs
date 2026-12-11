import test from 'node:test';
import assert from 'node:assert/strict';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import {
  _K as managedObjects,
  Ip as objectAnimation,
  Eb as context,
  sa as setAction,
  D as writePlayerI16,
  ba as weatherOffset,
} from '../battle/game-rules.mjs';
import {
  B,
  C,
  D,
  RIGHT,
  CARD_EMBED_VOCAB,
  HAND_SLOTS,
  MACRO_V3_SELF_DIM,
  MACRO_V3_ENV_DIM,
  MACRO_V4_SELF_DIM,
  MACRO_V4_ENV_DIM,
  canScheduleCardCycle,
  extractHandCardTokens,
  extractSelfFeaturesV2,
  macroEnvFeatures,
} from '../ml/features.mjs';
import { extractMacroExtraFeatures } from '../ml/macros.mjs';

const YOUMU = 5,
  SAKUYA = 2,
  REIMU = 0;
const data = await loadMatchData([YOUMU, SAKUYA, REIMU]);
const match = (opponent) => startMatch(data, YOUMU, 7, 14, opponent);
const tick = (state, p1 = 0, p2 = 0) => advance(state, p1, p2, data, {});
const envV4 = (state, side = 0) => macroEnvFeatures(state, side, MACRO_V4_ENV_DIM, data);
const ownStart = MACRO_V3_ENV_DIM + 6 * 12;
const countFeature = (count) => Math.fround(Math.log1p(count) / Math.log1p(24));

test('V4 preserves feature prefixes and encodes ordered hand slots and readiness', () => {
  const state = match(SAKUYA);
  const player = state.players[0];
  player.hand.cards = [
    { id: 0, cost: 1 },
    { id: 100, cost: 1 },
    { id: 203, cost: 5 },
    { id: 202, cost: 4 },
  ];
  state.players[1].hand.cards = [null, { id: 255 }, { id: 256 }, { id: -1 }, { id: 100.5 }];
  const { selfCards, oppCards } = extractHandCardTokens(state, 0);
  assert.equal(CARD_EMBED_VOCAB, 257);
  assert.equal(HAND_SLOTS, 5);
  assert.deepEqual(selfCards, new Uint16Array([1, 101, 204, 203, 0]));
  assert.deepEqual(oppCards, new Uint16Array([0, 256, 0, 0, 0]));
  assert.deepEqual(extractHandCardTokens(state, 1), { selfCards: oppCards, oppCards: selfCards });

  const selfV3 = [
    ...extractSelfFeaturesV2(state, 0),
    ...extractMacroExtraFeatures(state, 0, { v3: true, data }),
  ];
  const selfV4 = () => [
    ...extractSelfFeaturesV2(state, 0),
    ...extractMacroExtraFeatures(state, 0, { v4: true, data }),
  ];
  const self = selfV4();
  assert.equal(self.length, MACRO_V4_SELF_DIM);
  assert.equal(self.length, 138);
  assert.deepEqual(self.slice(0, MACRO_V3_SELF_DIM), selfV3);
  assert.ok(self.every(Number.isFinite));
  assert.deepEqual(self.slice(100, 107), [1, Math.fround(0.2), 1, 0, 0, 1, 0]);
  assert.deepEqual(self.slice(107, 114), [1, Math.fround(0.2), 1, 0, 1, 0, 0.25]);
  assert.deepEqual(self.slice(114, 121), [1, 1, 0, 1, 0, 0, 0.5]);
  assert.deepEqual(self.slice(128, 135), [0, 0, 0, 0, 0, 0, 1]);
  assert.deepEqual(self.slice(135), [0, Math.fround(0.6), 1]);
  writePlayerI16(player, weatherOffset, 2);
  assert.deepEqual(selfV4().slice(135), [0, Math.fround(0.4), 1]);
  player.hitstop = 3;
  assert.ok(canScheduleCardCycle(state, 0));
  assert.equal(selfV4()[137], 0);
  player.mem[2102] = 1;
  assert.equal(canScheduleCardCycle(state, 0), false);

  const env = envV4(state);
  assert.equal(env.length, 190);
  assert.ok(env.every(Number.isFinite));
  assert.deepEqual(
    env.slice(0, MACRO_V3_ENV_DIM),
    macroEnvFeatures(state, 0, MACRO_V3_ENV_DIM, data),
  );
});

test('live Sakuya needles group by action and leave a slot for the higher priority C shots', () => {
  let state = match(SAKUYA);
  state.players[0].positionX = 100;
  state.players[1].positionX = 1180;
  for (let frame = 1; frame <= 79; frame++) {
    // Sakuya releases five waves of B needles, then starts 5C after recovery.
    state = tick(state, 0, frame === 1 ? B : frame >= 37 && frame % 2 === 1 ? C : 0);
  }
  const env = envV4(state);
  const cShot = env.slice(102, 114),
    bNeedles = env.slice(114, 126);
  assert.equal(cShot[0], 1);
  assert.equal(bNeedles[0], 1);
  assert.equal(cShot[1], countFeature(7));
  assert.equal(bNeedles[1], countFeature(12));
  assert.ok(bNeedles[2] < cShot[2]);
  assert.ok(bNeedles[4] < 0 && bNeedles[10] > 0);
  assert.ok(bNeedles[6] > 0);
  assert.equal(cShot[7], (20 + 1) / 32);
  assert.equal(bNeedles[7], (10 + 1) / 32);
  assert.equal(bNeedles[8], 0);
  assert.equal(bNeedles[9], Math.fround(100 / 1000));
  assert.ok(env.slice(126, ownStart).every((value) => value === 0));
  assert.ok(env.slice(ownStart).every((value) => value === 0));

  const own = envV4(state, 1).slice(ownStart);
  assert.equal(own[1], cShot[1]);
  assert.equal(own[9], bNeedles[1]);
  assert.equal(own[2], -cShot[2]);
  assert.equal(own[4], -cShot[4]);
  assert.equal(own[7], 1);
  assert.equal(own[15], 1);
});

test('spent needles disappear from V4 clusters on the frame they clash or are grazed', () => {
  for (const { word, frame, type, before, after } of [
    { word: B, frame: 35, type: 8, before: 15, after: 14 },
    { word: D | RIGHT, frame: 20, type: 6, before: 3, after: 0 },
  ]) {
    let state = match(SAKUYA);
    for (let i = 1; i < frame; i++)
      state = tick(state, i === 1 || type === 6 ? word : 0, i === 1 ? B : 0);
    assert.equal(envV4(state)[103], countFeature(before));
    state = tick(state, type === 6 ? word : 0);
    const spent = managedObjects(state.objectManagers[1]).filter(
      (o) => o.actionId === 800 && o.collisionType === type,
    );
    assert.equal(spent.length, before - after);
    assert.equal(envV4(state)[103], countFeature(after));
  }
});

test('ungrazeable projectile clusters read the currently active engine pose', () => {
  let state = match(REIMU);
  setAction(context(state, data, {}), state.players[1], 571);
  for (let i = 0; i < 38; i++) state = tick(state);
  const attack = managedObjects(state.objectManagers[1]).find((o) => o.actionId === 827);
  const { frame } = objectAnimation({ state, data }, attack);
  assert.ok(frame.attackBoxes.length > 0);
  assert.equal(frame.attackFlags.grazable, false);
  const env = envV4(state);
  assert.equal(env[102], 1);
  assert.equal(env[109], attack.collisionLimit / 32);
  assert.equal(env[110], 1);
  assert.equal(env[111], Math.fround(frame.traits.damage / 1000));
});
