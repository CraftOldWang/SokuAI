import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import {
  Eb as context,
  ua as drawCard,
  y as readPlayerI16,
  sa as setAction,
  _K as managedObjects,
  eB as remainingCollisions,
  Ip as objectAnimation,
} from '../battle/game-rules.mjs';
import {
  BC,
  extractSelfFeaturesV2,
  macroEnvFeatures,
  MACRO_V4_ENV_DIM,
  MACRO_V5_ENV_DIM,
  MACRO_V5_SELF_DIM,
} from './features.mjs';
import { extractMacroExtraFeatures } from './macros.mjs';

const data = await loadMatchData([0, 2, 5, 6]);
const tick = (s, word = 0) => advance(s, word, 0, data, {});
const env = (s, side = 0) => macroEnvFeatures(s, side, MACRO_V5_ENV_DIM, data);
function match(opponent = 5) {
  const state = startMatch(data, 5, 7, 14, opponent);
  state.players[0].positionX = 100;
  state.players[1].positionX = 1180;
  return state;
}

for (const [spell, duration, cost, locked] of [
  [602, 240, 2, 1],
  [605, 600, 5, 0],
]) {
  test(`V5 reads the full live clone countdown for spell ${spell}`, () => {
    let state = match();
    const p = state.players[0];
    p.deck = [spell - 400, ...Array(19).fill(0)];
    for (let i = 0; i < cost; i++) assert.ok(drawCard(context(state, data, {}), p));
    const countdown = [];
    let cast = false;
    for (let i = 0; i < duration + 90; i++) {
      state = tick(state, i === 0 ? BC : 0);
      const self = state.players[0],
        timer = readPlayerI16(self, 2262);
      cast ||= self.actionId === spell;
      const base = extractSelfFeaturesV2(state, 0);
      const v5 = [...base, ...extractMacroExtraFeatures(state, 0, { data, v5: true })];
      assert.equal(v5.length, MACRO_V5_SELF_DIM);
      assert.deepEqual(v5.slice(0, 138), [
        ...base,
        ...extractMacroExtraFeatures(state, 0, { data, v4: true }),
      ]);
      assert.deepEqual(v5.slice(138), [
        +(timer > 0),
        Math.fround(timer / 600),
        timer > 0 ? locked : 0,
        +(timer > 0 || !!self.mem[2257]),
      ]);
      if (timer > 0) countdown.push(timer);
    }
    assert.ok(cast);
    assert.deepEqual(
      countdown,
      Array.from({ length: duration }, (_, i) => duration - i),
    );
    state.players[0].mem[2257] = 1;
    assert.deepEqual(
      [...extractMacroExtraFeatures(state, 0, { data, v5: true }).slice(-4)],
      [0, 0, 0, 1],
    );
  });
}

test('V5 separates live projectile durability and priority on both sides', () => {
  for (const [opponent, action, shot, count, hits, priority] of [
    [0, 571, 827, 1, 4, 0],
    [2, 410, 803, 7, 1, 20],
  ]) {
    let state = match(opponent);
    setAction(context(state, data, {}), state.players[1], action);
    for (let i = 0; i < 38; i++) state = tick(state);
    const shots = managedObjects(state.objectManagers[1]).filter(
      (obj) =>
        obj.actionId === shot &&
        obj.collisionType === 0 &&
        objectAnimation({ state, data }, obj)?.frame.attackBoxes.length,
    );
    assert.equal(shots.length, count);
    for (const obj of shots) {
      assert.equal(remainingCollisions(obj), hits);
      const { sequence } = objectAnimation({ state, data }, obj);
      assert.equal(((sequence.actionLock || sequence.moveLock) << 16) >> 16, priority);
    }
    for (const side of [0, 1]) {
      const obs = env(state, side),
        old = macroEnvFeatures(state, side, MACRO_V4_ENV_DIM, data);
      assert.equal(obs.length, 215);
      assert.deepEqual(obs.slice(0, 102), old.slice(0, 102));
      for (let i = 0; i < 6; i++)
        assert.deepEqual(
          obs.slice(102 + i * 15, 114 + i * 15),
          old.slice(102 + i * 12, 114 + i * 12),
        );
      for (let i = 0; i < 2; i++)
        assert.deepEqual(
          obs.slice(192 + i * 10, 200 + i * 10),
          old.slice(174 + i * 8, 182 + i * 8),
        );
      const tier = Math.min(1, priority / 16);
      if (side === 0)
        assert.deepEqual(
          [...obs.slice(114, 117)],
          [hits / 16, Math.fround(Math.log1p(hits * count) / Math.log1p(64)), tier],
        );
      else assert.deepEqual([...obs.slice(200, 202)], [hits / 16, tier]);
    }
  }
});

test('V5 tracks ground bounce through wakeup, hit limit and uncancellable recovery', () => {
  let state = match(6);
  setAction(context(state, data, {}), state.players[1], 89);
  const seen = new Set();
  for (let i = 0; i < 240; i++) {
    const id = state.players[1].actionId;
    seen.add(id);
    assert.equal(env(state)[213], +(id !== 0), 'action ' + id);
    if (id === 0) break;
    state = tick(state);
  }
  for (const id of [89, 97, 98, 199, 0]) assert.ok(seen.has(id), 'missing action ' + id);
  const opp = state.players[1];
  for (const [id, limit, expected] of [
    [50, 99, [0, 0, 0]],
    [50, 100, [1, 0, 0]],
    [98, 100, [1, 1, 0]],
    [197, 100, [0, 1, 0]],
    [198, 100, [0, 1, 0]],
    [99, 100, [1, 0, 0]],
    [564, 0, [0, 0, 1]],
  ]) {
    setAction(context(state, data, {}), opp, id);
    opp.realLimit = limit;
    assert.deepEqual([...env(state).slice(212)], expected, 'action ' + id);
  }
  opp.poseCancellable = true;
  assert.equal(env(state)[214], 0);
  opp.poseCancellable = false;
  opp.collisionType = 1;
  assert.equal(env(state)[214], 0);
});
