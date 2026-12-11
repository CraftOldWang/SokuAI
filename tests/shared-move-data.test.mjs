import assert from 'node:assert/strict';
import test from 'node:test';
import { attachMatchData, loadMatchAssets, loadMatchData } from '../battle/engine.mjs';

test('shared move data reproduces legacy actions, effects and cards for the training rosters', async () => {
  const roster = [0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18];
  const [assets, legacy] = await Promise.all([
    loadMatchAssets(roster),
    loadMatchData(roster, { legacy: true }),
  ]);
  const shared = attachMatchData(structuredClone(assets));
  const common = assets.movePatterns.get(-1);
  function actionIds(pattern) {
    return [...pattern.byAction.keys(), ...pattern.clones.map((clone) => clone.actionId)];
  }
  assert.deepEqual(shared.cardTable('common'), legacy.cardTable('common'));
  for (const char of [-1, ...roster]) {
    const pattern = assets.movePatterns.get(char);
    assert.ok(pattern.packedBytes.buffer instanceof SharedArrayBuffer);
    assert.deepEqual(shared.cardTable(char), legacy.cardTable(char));
    for (const action of new Set([...actionIds(common), ...actionIds(pattern), 9999])) {
      assert.deepEqual(
        shared.actionData(char, action),
        legacy.actionData(char, action),
        `${char}/${action} poses`,
      );
      assert.deepEqual(
        shared.actionSequences(char, action),
        legacy.actionSequences(char, action),
        `${char}/${action} sequences`,
      );
    }
  }
  for (const [pattern, lookup] of [
    [assets.effectPattern, 'effectSequences'],
    [assets.weatherPattern, 'weatherEffectSequences'],
  ]) {
    assert.ok(pattern.packedBytes.buffer instanceof SharedArrayBuffer);
    for (const action of new Set([...actionIds(pattern), 9999])) {
      assert.deepEqual(shared[lookup](action), legacy[lookup](action));
    }
  }
});
