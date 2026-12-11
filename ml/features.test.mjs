import assert from 'node:assert/strict';
import { test } from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Ga as intro, D as writePlayerI16, $ as grazeOffset } from '../battle/game-rules.mjs';
import {
  A,
  C,
  ENV_DIM_V2,
  SELF_DIM_V2,
  extractActionMaskV2,
  extractButtonSupervisionMaskV2,
  extractEnvFeaturesV2,
  extractSelfFeaturesV2,
  macroEnvFeatures,
} from './features.mjs';

const data = await loadMatchData(5, 5);

test('V2 allows a new press and supervises a buffered input during hitstop', () => {
  let state = advance(startMatch(data), A, 0, data);
  state.players[0].hitstop = 3;

  assert.equal(extractActionMaskV2(state, 0).btnMask, 0b111111);
  assert.equal(extractButtonSupervisionMaskV2(state, 0) & 0b000100, 0);

  state = advance(state, C, 0, data);
  state = advance(state, 0, 0, data);
  assert.equal(state.players[0].inputData.keyInput.c, 0);
  assert.equal(state.players[0].inputData.bufferedKeyInput.c, 1);
  assert.equal(extractButtonSupervisionMaskV2(state, 0) & 0b000100, 0b000100);

  state.matchState = intro;
  assert.equal(extractActionMaskV2(state, 0).btnMask, 0);
});

test('V2 observes both hands and differentiates contacts and timed defense', () => {
  const state = startMatch(data);
  const [self, enemy] = state.players;
  self.hand.cards.push({ id: 0, cost: 1 }, { id: 111, cost: 1 });
  enemy.hand.cards.push({ id: 212, cost: 5 });
  self.collisionType = 1;
  enemy.collisionType = 2;
  writePlayerI16(enemy, grazeOffset, 30);

  const selfFeatures = extractSelfFeaturesV2(state, 0);
  const envFeatures = extractEnvFeaturesV2(state, 0);
  assert.equal(selfFeatures.length, SELF_DIM_V2);
  assert.equal(envFeatures.length, ENV_DIM_V2);
  assert.deepEqual(Array.from(selfFeatures.subarray(35, 41)), [
    1,
    0,
    Math.fround(1 / 5),
    1,
    Math.fround(111 / 255),
    Math.fround(1 / 5),
  ]);
  assert.deepEqual(Array.from(envFeatures.subarray(45, 48)), [1, Math.fround(212 / 255), 1]);
  assert.deepEqual(Array.from(selfFeatures.subarray(50, 52)), [1, 0]);
  assert.deepEqual(Array.from(envFeatures.subarray(60, 65)), [0, 1, 0, 0, 0.5]);

  // A supplied previous input cannot leak into V2 observations.
  assert.deepEqual(extractSelfFeaturesV2(state, 0, 0x3ff), selfFeatures);
});

test('macro observations append the opposing character in either perspective', async () => {
  const state = startMatch(await loadMatchData(5, 19), 5, 7, 14, 19);
  for (const side of [0, 1]) {
    const legacy = macroEnvFeatures(state, side, 71);
    const extended = macroEnvFeatures(state, side, 91);
    assert.deepEqual(extended.slice(0, 71), legacy);
    assert.deepEqual(
      [...extended.slice(71)],
      Array.from({ length: 20 }, (_, i) => Number(i === (side ? 5 : 19))),
    );
  }
});
