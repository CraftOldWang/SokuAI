import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { loadMatchData } from '../battle/engine.mjs';
import { godDeck } from '../battle/god-ai-decks.mjs';
import {
  MAINSTREAM_YOUMU_DECKS,
  getMainstreamOpponentDeck,
  getModernOpponentDeck,
  hasMainstreamOpponentDeck,
} from './opponent-decks.mjs';
import {
  evaluationDecks,
  mainstreamDeck,
  trainingDecks,
  verifySnapshotDecks,
} from './youmu-decks.mjs';

const chars = [0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18];

test('modern resets give both seats verified 20-card decks for every opponent and reject mixed snapshot cards', async () => {
  const roster = Array.from({ length: 20 }, (_, i) => i),
    data = await loadMatchData(roster);
  const config = { modernDecks: true };
  for (const char of roster)
    for (const index of [0, 1, 2]) {
      const expected = [getModernOpponentDeck(5, index), getModernOpponentDeck(char, index)];
      for (const type of ['lua', 'neural', 'defense-sparring']) {
        assert.deepEqual(
          trainingDecks(data, 215, { char, type }, config, () => index / 3),
          expected,
        );
      }
      for (const [side, cards] of expected.entries()) {
        const own = data.cardTable(side ? char : 5),
          common = data.cardTable('common');
        assert.equal(cards.length, 20);
        assert.ok(cards.every((id) => own.has(id) || common.has(id)));
        assert.ok(
          [...Map.groupBy(cards, (id) => id).values()].every((copies) => copies.length <= 4),
        );
      }
    }
  const decks = [getModernOpponentDeck(5), getModernOpponentDeck(13)];
  const players = decks.map((cards, side) => ({
    characterId: side ? 13 : 5,
    deck: cards.slice(4),
    hand: { cards: [{ id: cards[0] }], used: [cards[1]] },
    destroyedCards: [cards[2]],
  }));
  assert.deepEqual(verifySnapshotDecks(data, { players }, decks), decks);
  players[0].deck.push(65535);
  assert.throws(() => verifySnapshotDecks(data, { players }, decks), /disagree/);
  assert.throws(
    () => trainingDecks(data, 215, { char: 5 }, { ...config, p2DeckId: 0 }, () => 0),
    /overrides/,
  );
});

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
      assert.ok(
        cards.every((id) => data.cardTable('common').has(id) || data.cardTable(char).has(id)),
      );
      assert.ok([...Map.groupBy(cards, (id) => id).values()].every((copies) => copies.length <= 4));
    }
  }
});

test('God AI fallback wraps slots, and Youmu V4 and generic V3 use mainstream eval decks', async () => {
  const data = await loadMatchData([1, 5, 13]);
  assert.equal(hasMainstreamOpponentDeck(1), false);
  assert.notDeepEqual(godDeck(data, 1, 1), godDeck(data, 1, 0));
  for (let index = 0; index < 8; index++)
    assert.deepEqual(mainstreamDeck(data, 1, index), godDeck(data, 1, index % 4));
  const auto = { deck: 'auto', mode: 'full-match' };
  const v4 = { arch: 'gru_macro', envDim: 190, charId: 5 };
  assert.deepEqual(
    evaluationDecks(data, v4, auto, null, { charId: 5 }),
    Array(2).fill(MAINSTREAM_YOUMU_DECKS[0]),
  );
  assert.deepEqual(
    trainingDecks(data, 190, { type: 'neural', char: 5 }, {}, () => 0.5),
    Array(2).fill(MAINSTREAM_YOUMU_DECKS[1]),
  );
  const v3 = { arch: 'gru_macro', envDim: 91, macroSchema: 'generic-macro-v3', charId: 13 };
  const iku = getMainstreamOpponentDeck(13);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, v4), [iku, MAINSTREAM_YOUMU_DECKS[0]]);
  assert.deepEqual(evaluationDecks(data, { ...v3, charId: 5 }, auto, null, v3), [
    MAINSTREAM_YOUMU_DECKS[0],
    iku,
  ]);
  assert.deepEqual(
    trainingDecks(data, 91, { char: 13 }, {}, () => 0, 5, true),
    [MAINSTREAM_YOUMU_DECKS[0], iku],
  );
});
