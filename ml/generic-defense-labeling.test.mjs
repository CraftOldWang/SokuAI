import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, sa as setAction, ua as drawCard } from '../battle/game-rules.mjs';
import { encodeMacroStep } from './export-macro-dataset.mjs';
import {
  GENERIC_MACRO_ENV_DIM,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
} from './features.mjs';
import {
  createLazyPlanSession,
  createMacroExecutor,
  DELAY_BUCKETS,
  extractMacroMasks,
  labelGenericDecision,
  labelGenericEvent,
  MACRO_COUNT,
} from './generic-macros.mjs';

const rivals = [0, 2, 6, 7, 13];
const matchData = loadMatchData(rivals);
const optionsFor = (data, charId, side = 0) => ({
  data,
  charId,
  side,
  macroSchema: GENERIC_MACRO_V3_SCHEMA,
});
const step = (state, { data, side }, word, other = 0) =>
  advance(state, side ? other : word, side ? word : other, data, {});

function label(state, { data, side }, words) {
  const input = Array(state.inputIndex).fill(0);
  return labelGenericDecision(
    state,
    {
      frameCount: input.length + words.length,
      player1: { inputWords: input.concat(side ? words.map(() => 0) : words) },
      player2: { inputWords: input.concat(side ? words : words.map(() => 0)) },
    },
    side,
    data,
  );
}

function assertCommand(result, macro, bucket, dt) {
  assert.deepEqual(result, { macro, bucket, dt, reason: null, command: true });
}

function execute(state, options, macro, bucket) {
  const session = createLazyPlanSession(state, options.side, options);
  assert.ok(session.planSingleMacro(macro));
  assert.ok(session.completeMacro(macro).bits & (1 << bucket));
  const executor = createMacroExecutor(options);
  executor.startMacro(state, macro, DELAY_BUCKETS[bucket]);
  const words = [];
  while (!executor.needsDecision(state)) {
    assert.ok(words.length < 35);
    const word = executor.nextWord(state);
    words.push(word);
    state = step(state, options, word);
  }
  assert.equal(executor.lastOutcome().committed, true);
  return { state, words };
}

test('a human second D press verifies all four grounded Border Escape directions on either side', async () => {
  const data = await matchData;
  for (const [index, charId] of rivals.entries()) {
    const side = index % 2,
      options = optionsFor(data, charId, side);
    let state = startMatch(data, charId, 7, 14, charId);
    setAction(context(state, data, {}), state.players[side], 151);
    const back = side ? 8 : 4,
      forward = side ? 4 : 8;
    state = step(step(state, options, 128 | back), options, back);
    const masks = extractMacroMasks(state, side, options);
    for (const [i, [word, action]] of [
      [130, 220],
      [130 | back, 222],
      [128 | forward, 223],
      [128 | back, 224],
    ].entries()) {
      const macro = 21 + i;
      assert.ok(masks.delayMask[macro] & 1);
      assert.equal(masks.isCancelContext, true);
      const result = execute(state, options, macro, 0);
      assert.deepEqual(result.words, [word]);
      assert.equal(result.state.players[side].actionId, action);
      assert.equal(result.state.players[side].maxSpirit, state.players[side].maxSpirit - 200);
      assertCommand(label(state, options, [word]), macro, 0, 1);
      let branch = result.state;
      for (let tick = 0; tick < 12; tick++) {
        const next = step(branch, options, 0);
        assert.ok(
          ![21, 22, 23, 24].includes(
            labelGenericEvent(branch.players[side], next.players[side], options)?.macro,
          ),
        );
        branch = next;
      }
    }
  }
});

test('air Border Escapes use their own receipts and wrong block cannot Border Escape', async () => {
  const data = await matchData,
    options = optionsFor(data, 2);
  let state = startMatch(data, 2, 7, 14, 2);
  state.players[0].positionY = 195;
  setAction(context(state, data, {}), state.players[0], 158);
  state = step(step(state, options, 132), options, 4);
  const { delayMask } = extractMacroMasks(state, 0, options);
  assert.deepEqual([...delayMask.slice(21, 23)], [0, 0]);
  for (const [macro, word, action] of [
    [23, 136, 226],
    [24, 132, 225],
  ]) {
    assert.ok(delayMask[macro] & 1);
    assertCommand(label(state, options, [word]), macro, 0, 1);
    assert.equal(execute(state, options, macro, 0).state.players[0].actionId, action);
  }
  const wrongBlock = startMatch(data, 2, 7, 14, 2);
  setAction(context(wrongBlock, data, {}), wrongBlock.players[0], 165);
  assert.deepEqual(
    [...extractMacroMasks(wrongBlock, 0, options).delayMask.slice(21, 25)],
    [0, 0, 0, 0],
  );
});

test('High Jump holds guard through hitstop and exits live blockstun on the first legal frame', async () => {
  const data = await matchData,
    options = optionsFor(data, 0);
  let block = startMatch(data, 0, 7, 14, 0);
  block.players[0].positionX = 300;
  block.players[1].positionX = 350;
  block = step(block, options, 4, 16);
  for (let i = 0; block.players[0].actionId !== 150 && i < 15; i++) block = step(block, options, 4);
  assert.equal(block.players[0].actionId, 150);
  assert.ok(block.players[0].hitstop > 0);

  const masks = extractMacroMasks(block, 0, options);
  assert.deepEqual([MACRO_COUNT, GENERIC_MACRO_V3_SELF_DIM, GENERIC_MACRO_ENV_DIM], [55, 115, 91]);
  assert.deepEqual([...masks.delayMask.slice(8, 11)], [16, 16, 16]);
  assert.equal(masks.isCancelContext, true);
  for (const [i, word] of [129, 137, 133].entries()) {
    const macro = 8 + i,
      action = 208 + i,
      bucket = 4;
    let reference = block,
      dt = 1;
    while (step(reference, options, word).players[0].actionId !== action && dt < 35) {
      reference = step(reference, options, 4);
      dt++;
    }
    assert.ok(dt > DELAY_BUCKETS[bucket] + block.players[0].hitstop + 1 && dt < 35);
    const result = execute(block, options, macro, bucket);
    assert.equal(result.state.players[0].actionId, action);
    assert.deepEqual(result.words, [...Array(dt - 1).fill(4), word]);
    const verified = label(block, options, result.words);
    assertCommand(verified, macro, bucket, dt);
    assert.equal(encodeMacroStep(verified, masks).flags, 3);
  }

  // The replay can use either the held D chord or the equivalent 28 motion.
  let recovery = block;
  while (step(recovery, options, 129).players[0].actionId !== 208)
    recovery = step(recovery, options, 4);
  const setup = Array(recovery.inputIndex - block.inputIndex).fill(4);
  setup[setup.length - 1] = 128;
  const held = setup.reduce((state, word) => step(state, options, word), block);
  assertCommand(label(held, options, [129]), 8, 0, 1);
  setup.splice(-2, 2, 0, 2);
  const motion = setup.reduce((state, word) => step(state, options, word), block);
  assertCommand(label(motion, options, [1]), 8, 0, 1);
});

function withCard(data, charId, id) {
  const state = startMatch(data, charId, 7, 14, charId);
  const p = state.players[0];
  p.deck = [id, 0, 0, 0, 0];
  const ctx = context(state, data, {});
  for (let i = 0; i < 5; i++) assert.ok(drawCard(ctx, p));
  return state;
}

test('skill declarations, direct skill use, system cards and spell cards give distinct receipts', async () => {
  const data = await matchData;
  for (const charId of rivals) {
    const options = optionsFor(data, charId);
    const skill = withCard(data, charId, 100);
    const declared = step(skill, options, 516);
    assert.equal(declared.players[0].actionId, 690);
    assert.equal(declared.players[0].mem[1700], 1);
    assert.deepEqual(declared.players[0].hand.used, [100]);
    assertCommand(label(skill, options, [516]), 54, 0, 1);
    assert.equal(execute(skill, options, 54, 0).state.players[0].actionId, 690);
    assertCommand(label(skill, options, [512]), 51, 0, 1);
    assert.ok(execute(skill, options, 51, 0).state.players[0].actionId < 600);
    for (const card of [0, 12, 200]) {
      const other = withCard(data, charId, card);
      if (card === 12) setAction(context(other, data, {}), other.players[0], 151);
      const masks = extractMacroMasks(other, 0, options);
      assert.equal(masks.macroMask[54], 0);
      assert.ok(masks.delayMask[51] & 1);
      assertCommand(label(other, options, [512]), 51, 0, 1);
      execute(other, options, 51, 0);
    }
  }
});

test('a held card input declares the skill on the same tick the attack recovers', async () => {
  const data = await matchData,
    options = optionsFor(data, 0);
  let state = withCard(data, 0, 104);
  state.players[0].positionX = 300;
  state.players[1].positionX = 365;
  state = step(state, options, 18);
  for (let i = 0; i < 51; i++) state = step(state, options, 0);
  state = step(state, options, 516);
  const p = state.players[0];
  assert.equal(p.actionId, 303);
  assert.equal(p.inputData.keyInput.spellcard, 1);
  assert.equal(p.hand.cards[0].id, 104);
  assertCommand(label(state, options, [516]), 54, 0, 1);
  const result = execute(state, options, 54, 0);
  assert.deepEqual(result.words, [516]);
  assert.equal(result.state.players[0].mem[1704], 1);
  assert.deepEqual(result.state.players[0].hand.used, [104]);
  let branch = result.state;
  for (let i = 0; i < 50; i++) {
    const next = step(branch, options, 0);
    assert.equal(labelGenericEvent(branch.players[0], next.players[0], options), null);
    branch = next;
  }
});

test('a spell that pays its cost during startup has one cast label', async () => {
  const data = await matchData,
    options = optionsFor(data, 2);
  const start = withCard(data, 2, 200);
  let state = step(start, options, 512);
  assert.deepEqual(labelGenericEvent(start.players[0], state.players[0], options), {
    macro: 51,
    id: 600,
    kind: 'card',
  });
  assert.deepEqual(state.players[0].hand.used, []);
  for (let i = 0; i < 20 && !state.players[0].hand.used.length; i++) {
    const next = step(state, options, 0);
    assert.equal(labelGenericEvent(state.players[0], next.players[0], options), null);
    state = next;
  }
  assert.deepEqual(state.players[0].hand.used, [200]);
});
