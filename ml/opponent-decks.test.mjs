import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { loadMatchData } from '../battle/engine.mjs';
import { godDeck } from '../battle/god-ai-decks.mjs';
import { MAINSTREAM_YOUMU_DECKS, getMainstreamOpponentDeck, hasMainstreamOpponentDeck } from './opponent-decks.mjs';
import { evaluationDecks, mainstreamDeck, trainingDecks } from './youmu-decks.mjs';

const chars = [0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18];

test('all 33 mainstream decks match the held-out safe corpus ranking and game card tables', async () => {
  const script = fileURLToPath(new URL('./audit-mainstream-decks.mjs', import.meta.url));
  const audit = JSON.parse(execFileSync(process.execPath, [script]));
  const data = await loadMatchData(chars);
  assert.deepEqual(Object.keys(audit.top3).map(Number), chars);
  for (const char of chars) {
    assert.ok(hasMainstreamOpponentDeck(char));
    for (const [index, row] of audit.top3[char].entries()) {
      const cards = getMainstreamOpponentDeck(char, index);
      assert.deepEqual(cards, row.deck);
      assert.equal(cards.length, 20);
      assert.ok(cards.every(id => data.cardTable('common').has(id) || data.cardTable(char).has(id)));
      assert.ok([...Map.groupBy(cards, id => id).values()].every(copies => copies.length <= 4));
    }
  }
});

test('God AI fallback wraps slots, and Youmu V4 and generic V3 use mainstream eval decks', async () => {
  const data = await loadMatchData([1, 5, 13]);
  assert.equal(hasMainstreamOpponentDeck(1), false);
  assert.notDeepEqual(godDeck(data, 1, 1), godDeck(data, 1, 0));
  for (let index = 0; index < 8; index++) assert.deepEqual(mainstreamDeck(data, 1, index), godDeck(data, 1, index % 4));
  const auto = {deck:'auto', mode:'full-match'};
  const v4 = {arch:'gru_macro', envDim:190, charId:5};
  assert.deepEqual(evaluationDecks(data, v4, auto, null, {charId:5}), Array(2).fill(MAINSTREAM_YOUMU_DECKS[0]));
  assert.deepEqual(trainingDecks(data, 190, {type:'neural', char:5}, {}, () => .5), Array(2).fill(MAINSTREAM_YOUMU_DECKS[1]));
  const v3 = {arch:'gru_macro', envDim:91, macroSchema:'generic-macro-v3', charId:13};
  const iku = getMainstreamOpponentDeck(13);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, v4), [iku, MAINSTREAM_YOUMU_DECKS[0]]);
  assert.deepEqual(evaluationDecks(data, {...v3, charId:5}, auto, null, v3), [MAINSTREAM_YOUMU_DECKS[0], iku]);
  assert.deepEqual(trainingDecks(data, 91, {char:13}, {}, () => 0, 5, true), [MAINSTREAM_YOUMU_DECKS[0], iku]);
});
