import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, copy, loadMatchData } from '../battle/engine.mjs';
import { Eb as context, ua as drawCard } from '../battle/game-rules.mjs';
import { realizedEvent } from '../ml/export-macro-dataset.mjs';
import { AB, BC, A, B, RIGHT } from '../ml/features.mjs';
import { inverse, tapeFor } from '../ml/macro-replay-labeler.mjs';
import {
  createMacroExecutor,
  didCycleHand,
  extractMacroMasks,
  hasMacroDecision,
} from '../ml/macros.mjs';
import { startYoumuDeckMatch } from '../ml/youmu-decks.mjs';

const data = await loadMatchData(5, 5);
const base = startYoumuDeckMatch(data, 1);
const options = { data, v4: true };
const USE_CARD = 51;
const CHANGE_CARD = 52;

function fixture(spell, distance) {
  const state = copy(base);
  const player = state.players[0];
  player.positionX = 200;
  state.players[1].positionX = 200 + distance;
  for (const id of [spell, 12])
    player.deck.unshift(...player.deck.splice(player.deck.indexOf(id), 1));
  for (let slot = 0; slot < (spell === 202 ? 2 : 5); slot++) {
    assert.equal(drawCard(context(state, data, {}), player), true);
  }
  return state;
}

function step(state, word = 0) {
  return advance(state, word, 0, data, {});
}

function waitUntil(state, predicate, maxFrames = 100) {
  for (let frame = 0; frame <= maxFrames; frame++) {
    if (predicate(state)) return state;
    state = step(state);
  }
  assert.fail('Expected engine state before the frame limit');
}

function execute(state, macro) {
  assert.equal(extractMacroMasks(state, 0, options).delayMask[macro] & 1, 1);
  const executor = createMacroExecutor({ ...options, side: 0 });
  executor.startMacro(state, macro);
  const words = [];
  while (!executor.needsDecision(state)) {
    assert.ok(words.length < 100, 'Macro did not return control');
    const word = executor.nextWord(state);
    words.push(word);
    state = step(state, word);
  }
  assert.equal(executor.lastOutcome().committed, true, JSON.stringify(executor.lastOutcome()));
  assert.equal(executor.lastOutcome().interrupted, false);
  return { state, words };
}

function firstHit(spell, distance, starter) {
  const { state } = execute(fixture(spell, distance), starter);
  return waitUntil(state, (current) => current.players[0].comboCount === 1);
}

test('V4 queues card cycling through hitstop and cancels 3A into a connecting 203', () => {
  const stopped = firstHit(203, 30, 31);
  const player = stopped.players[0];
  assert.ok(player.hitstop > 0);
  assert.equal(step(stopped, AB).players[0].hand.cards[0].id, 12);
  assert.ok(hasMacroDecision(stopped, 0, extractMacroMasks(stopped, 0, options)));

  const cycled = execute(stopped, CHANGE_CARD);
  assert.deepEqual(cycled.words, [...Array(player.hitstop).fill(0), AB]);
  assert.equal(cycled.state.players[0].actionId, player.actionId);
  assert.equal(cycled.state.players[0].comboCount, 1);
  assert.equal(cycled.state.players[0].hand.cards[0].id, 203);

  const cast = execute(cycled.state, USE_CARD);
  assert.deepEqual(cast.words, [BC]);
  assert.equal(cast.state.players[0].actionId, 603);
  const confirmed = waitUntil(cast.state, (state) => {
    assert.ok(
      state.players[1].actionId >= 50 && state.players[1].actionId < 150,
      'Opponent left hitstun',
    );
    return state.players[0].comboCount === 2;
  });
  assert.equal(confirmed.players[0].hand.used.at(-1), 203);
  assert.ok(confirmed.players[1].hp < stopped.players[1].hp);
});

test('V4 cancels into the 202 and 205 buffs while 6B projectiles continue the combo', () => {
  for (const spell of [202, 205]) {
    const contact = firstHit(spell, 42, 36);
    const cycled = execute(contact, CHANGE_CARD);
    assert.deepEqual(cycled.words, [AB]);
    assert.equal(cycled.state.players[0].actionId, 401);
    const cast = execute(cycled.state, USE_CARD);
    assert.deepEqual(cast.words, [BC]);
    assert.equal(cast.state.players[0].actionId, spell + 400);
    const confirmed = waitUntil(cast.state, (state) => {
      assert.ok(
        state.players[1].actionId >= 50 && state.players[1].actionId < 150,
        'Opponent left hitstun',
      );
      const player = state.players[0];
      return player.comboCount >= 2 && player.hand.used.includes(spell);
    });
    assert.ok(confirmed.players[1].hp < contact.players[1].hp);
  }
});

test('V4 exposes cycling in non-cancellable recovery and keeps the attack timeline', () => {
  const { state } = execute(fixture(203, 400), 32);
  const recovery = waitUntil(state, (current) => {
    const p = current.players[0];
    return p.actionId === 302 && p.poseId >= 4 && !p.poseCancellable;
  });
  const legacy = extractMacroMasks(recovery, 0, { data, v3: true });
  assert.equal(hasMacroDecision(recovery, 0, legacy), false);
  const masks = extractMacroMasks(recovery, 0, options);
  assert.equal(hasMacroDecision(recovery, 0, masks), true);
  assert.equal(masks.delayMask[CHANGE_CARD], 1);

  const cycled = execute(recovery, CHANGE_CARD);
  const p = cycled.state.players[0],
    unchanged = step(recovery).players[0];
  assert.deepEqual(cycled.words, [AB]);
  for (const key of ['actionId', 'sequenceId', 'currentFrame', 'poseId', 'poseFrame']) {
    assert.equal(p[key], unchanged[key]);
  }
  const cycledAgain = execute(cycled.state, CHANGE_CARD);
  assert.deepEqual(cycledAgain.words, [0, AB]);
  assert.equal(cycledAgain.state.players[0].hand.cards[0].id, p.hand.cards[1].id);
  cycledAgain.state.players[0].mem[2102] = 1;
  assert.equal(extractMacroMasks(cycledAgain.state, 0, options).macroMask[CHANGE_CARD], 0);
});

test('V4 replay inversion labels a physical A+B cycle during an ongoing combo', () => {
  const stopped = firstHit(203, 30, 31);
  stopped.players[0].simultaneousButtonsOff = 0;
  const start = stopped.inputIndex;
  const press = stopped.players[0].hitstop;
  const inputWords = new Uint16Array(start + press + 4);
  inputWords[start + press] = A | B;
  inputWords[start + press + 1] = BC;
  const replay = {
    frameCount: inputWords.length,
    player1: { inputWords },
    player2: { inputWords: new Uint16Array(inputWords.length) },
  };
  const tape = tapeFor(stopped, replay, data, 0, true, {
    ...options,
    executor: createMacroExecutor,
    labelEvent: (old, current) => realizedEvent(old, current, true, true),
  });

  assert.deepEqual(inverse(tape, 0, data, extractMacroMasks(stopped, 0, options), true), {
    macro: CHANGE_CARD,
    bucket: 0,
    dt: press + 1,
    reason: null,
    command: true,
  });
  const cycled = tape.get(press + 1).state;
  tape.consume(press + 1);
  assert.deepEqual(inverse(tape, 0, data, extractMacroMasks(cycled, 0, options), true), {
    macro: USE_CARD,
    bucket: 0,
    dt: 1,
    reason: null,
    command: true,
  });
});

test('V4 preserves held charge across a cycle and ignores the carried chord receipt', () => {
  let state = fixture(203, 400);
  state.players[0].simultaneousButtonsOff = 0;
  state = step(state, RIGHT | A);
  state = step(state, RIGHT | A);
  const cycled = execute(state, CHANGE_CARD);
  assert.deepEqual(cycled.words, [RIGHT | A | AB]);
  assert.equal(extractMacroMasks(cycled.state, 0, options).macroMask[53], 1);
  const held = step(cycled.state, RIGHT | A);
  assert.equal(held.players[0].inputData.keyInput.changeCard, 4);
  assert.equal(didCycleHand(cycled.state.players[0], held.players[0]), false);
});
