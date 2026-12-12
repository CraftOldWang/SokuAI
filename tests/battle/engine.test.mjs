import { evaluationDecks } from '../../ml/eval/decks.ts';
// 验证战斗引擎逐帧推进、共享招式数据、角色牌组和 AI 对战结果。
import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, attachMatchData, loadMatchAssets } from '../../battle/engine.ts';
import { context, drawCard } from '../../battle/queries/replay.ts';
import { characterIds, godDeck } from '../../agents/lua/god-ai-decks.ts';
import { opponents, loadGodDriver } from '../../agents/lua/god-ai.ts';
import { createMacroExecutor, extractMacroMasks } from '../../features/youmu.ts';
import {
  startYoumuDeckMatch,
  mainstreamDeck,
  trainingDecks,
  verifySnapshotDecks,
} from '../../scenarios/decks/index.ts';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { auditMainstreamDecks } from '../../ml/eval/audits/audit-mainstream-decks.ts';
import { deckSamples } from '../helpers/deck-samples.mjs';
import {
  MAINSTREAM_YOUMU_DECKS,
  getMainstreamOpponentDeck,
  getModernOpponentDeck,
  hasMainstreamOpponentDeck,
} from '../../scenarios/decks/catalog.ts';

{
  const data = await loadMatchData(characterIds);
  test('profile decks and release registry cover every character', () => {
    assert.equal(opponents.length, 30);
    assert.equal(new Set(opponents.map((o) => o.id)).size, 30);
    for (const id of characterIds) {
      assert.ok(opponents.some((o) => o.charId === id));
      for (let i = 0; i < ([6, 18].includes(id) ? 5 : 4); i++) {
        const cards = godDeck(data, id, i);
        assert.equal(cards.length, 20);
        for (const card of cards) assert.ok(cards.filter((c) => c === card).length <= 4);
      }
    }
  });
  for (const entry of opponents)
    test(entry.id, async () => {
      const decks = [godDeck(data, 5), godDeck(data, entry.charId, entry.defaultDeck)];
      let state = startYoumuDeckMatch(data, 19, {}, entry.charId, decks);
      const first = state.players[0];
      const skill = first.deck.findIndex((card) => card >= 100 && card < 200);
      first.deck.unshift(...first.deck.splice(skill, 1));
      for (const player of state.players) {
        for (let i = 0; i < 5; i++) assert.equal(drawCard(context(state, data, {}), player), true);
      }
      const driver = await loadGodDriver(data, entry.id, { side: 1, seed: 19 });
      const executor = createMacroExecutor({ side: 0, data, actionable: true });
      let inputs = 0,
        ownInputs = 0;
      for (let frame = 0; frame < 300; frame++) {
        if (executor.needsDecision(state)) {
          const { macroMask } = extractMacroMasks(state, 0, { data, actionable: true });
          const choice = [54, 51, 34, 28, 1, 0].find((id) => macroMask[id]);
          executor.startMacro(state, choice);
        }
        const word = driver.word(state),
          own = executor.nextWord(state);
        inputs += Number(word !== 0);
        ownInputs += Number(own !== 0);
        state = advance(state, own, word, data, {});
      }
      assert.deepEqual(driver.errors, []);
      assert.ok(inputs && ownInputs);
      assert.ok(state.players[0].hand.used.length);
    });
}

{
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
}

{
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
            trainingDecks(data, 'mainstream', { char, type }, config, () => index / 3),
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
      () => trainingDecks(data, 'mainstream', { char: 5 }, { ...config, p2DeckId: 0 }, () => 0),
      /overrides/,
    );
  });

  test('all 33 mainstream decks preserve their audited rank and game card tables', async (t) => {
    const data = await loadMatchData(chars);
    const decks = chars.map((char) =>
      [0, 1, 2].map((rank) => getMainstreamOpponentDeck(char, rank)),
    );
    assert.equal(
      createHash('sha256').update(JSON.stringify(decks)).digest('hex'),
      'f9ae37ac665c61af3ada381126f8167affc175275fe0188c61209a53d827adf6',
    );
    const samples = await deckSamples(
      t,
      Object.fromEntries(chars.map((char, i) => [char, decks[i]])),
    );
    const { replays } = JSON.parse(await readFile(samples.manifest));
    const { snapshots } = JSON.parse(await readFile(samples.benchmarkReport));
    const base = replays.find((row) => row.id === 'deck-0-0-0');
    const exclusions = {
      sets: new Set(snapshots.map((row) => row.set)),
      heldIds: new Set(['excluded-id']),
      heldSizes: new Set([1]),
    };
    const rows = [
      { ...base, id: 'excluded-id', file: 'never-open.rep' },
      { ...base, bytes: 1, id: 'size-alias' },
      ...replays.toReversed(),
    ];
    const report = await auditMainstreamDecks([{ path: samples.manifest, rows }], exclusions);
    assert.equal(report.heldOutRows, 15);
    assert.equal(report.sameSizeRows, 1);
    assert.equal(report.duplicateRows, 1);
    assert.equal(report.eligibleReplays, 6 * chars.length);
    for (const char of chars) {
      assert.ok(hasMainstreamOpponentDeck(char));
      for (const index of [0, 1, 2]) {
        const cards = getMainstreamOpponentDeck(char, index);
        assert.deepEqual(report.top3[char][index], { deck: cards, count: 3 - index });
        assert.equal(cards.length, 20);
        assert.ok(
          cards.every((id) => data.cardTable('common').has(id) || data.cardTable(char).has(id)),
        );
        assert.ok(
          [...Map.groupBy(cards, (id) => id).values()].every((copies) => copies.length <= 4),
        );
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
    const v4 = { arch: 'gru_macro', featureVersion: 4, envDim: 190, charId: 5 };
    assert.deepEqual(
      evaluationDecks(data, v4, auto, null, { charId: 5 }),
      Array(2).fill(MAINSTREAM_YOUMU_DECKS[0]),
    );
    assert.deepEqual(
      trainingDecks(data, 'mainstream', { type: 'neural', char: 5 }, {}, () => 0.5),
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
      trainingDecks(data, 'god', { char: 13 }, {}, () => 0, 5, true),
      [MAINSTREAM_YOUMU_DECKS[0], iku],
    );
  });
}
