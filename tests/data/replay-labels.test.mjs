// 验证录像导出的角色筛选、动作标签、防御判定和循环切牌记录。
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { deckSamples } from '../helpers/deck-samples.mjs';
import {
  encodeMacroStep,
  summarizeAllMatchups,
  realizedEvent,
} from '../../ml/datasets/export-macro-dataset.ts';
import { selectMacroReplays } from '../../ml/datasets/replay-sets.ts';
import { advance, loadMatchData, startMatch, copy } from '../../battle/engine.ts';
import { context, setAction, drawCard } from '../../battle/queries/replay.ts';
import {
  GENERIC_MACRO_ENV_DIM,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  AB,
  BC,
  A,
  B,
  LEFT,
  DOWN,
  RIGHT,
} from '../../features/frame.ts';
import {
  createLazyPlanSession,
  createMacroExecutor,
  DELAY_BUCKETS,
  extractMacroMasks,
  labelGenericDecision,
  labelGenericEvent,
  MACRO_COUNT,
} from '../../features/generic.ts';
import {
  createMacroExecutor as createYoumuExecutor,
  extractMacroMasks as extractYoumuMasks,
  DELAY_BUCKETS as YOUMU_DELAY_BUCKETS,
  didCycleHand,
  hasMacroDecision,
} from '../../features/youmu.ts';
import { createReplayReachability, inverse, tapeFor } from '../../macro/replay/labeler.ts';
import { startYoumuDeckMatch } from '../../scenarios/decks/index.ts';

test('verified attacks after each basic hold are reachable at the replay boundary', async () => {
  const data = await loadMatchData(5, 5);
  const options = {
    data,
    side: 0,
    actionable: true,
    v4: true,
    v5: true,
    executor: createYoumuExecutor,
    labelEvent: (before, after) => realizedEvent(before, after, true, true),
  };
  const total = { attacks: 0, missed: 0, afterBasic: 0, missedAfterBasic: 0 };
  for (const [id, hold] of [0, RIGHT, LEFT, DOWN, LEFT | DOWN].entries()) {
    let state = startMatch(data);
    const inputWords = [...Array(state.inputIndex).fill(0), hold, A, 0];
    const replay = {
      frameCount: inputWords.length,
      player1: { inputWords },
      player2: { inputWords: Array(inputWords.length).fill(0) },
    };
    const tape = tapeFor(state, replay, data, 0, true, options);
    const tracker = createReplayReachability(createYoumuExecutor({ ...options, holdCadence: 4 }));
    for (let i = 0; i < 2; i++) {
      const label = inverse(tape, 0, data, extractYoumuMasks(state, 0, options), true);
      assert.equal(label.reason, null);
      assert.equal(label.dt, 1);
      if (i === 0) assert.equal(label.macro, id);
      else assert.ok(label.macro >= 28 && label.macro <= 51);
      tracker.inspect(tape, label);
      state = tape.get(label.dt).state;
      tape.consume(label.dt);
    }
    for (const field of Object.keys(total)) total[field] += tracker.counts[field];
  }
  assert.deepEqual(total, { attacks: 5, missed: 0, afterBasic: 5, missedAfterBasic: 0 });
});

{
  test('a delayed guard escape sets the BC cancel flag even on an invalid WAIT row', () => {
    const delayMask = new Uint16Array(55);
    delayMask[0] = 1;
    delayMask[8] = 4;
    const masks = { delayMask, isCancelContext: true };
    const command = { macro: 8, bucket: 2, dt: 4, reason: null };
    const wait = { macro: 0, bucket: 0, dt: 1, reason: 'hold-effect-mismatch' };
    assert.deepEqual(encodeMacroStep(command, masks), {
      valid: true,
      cancel: true,
      multiple: false,
      flags: 3,
      target: 520,
    });
    assert.equal(encodeMacroStep(wait, masks).flags, 2);
    assert.equal(encodeMacroStep({ ...wait, reason: 'forced-wait' }, masks).flags, 10);
    assert.throws(
      () => encodeMacroStep(wait, { ...masks, isCancelContext: false }),
      /Invalid generated row/,
    );
    delayMask[8] |= 1;
    assert.equal(encodeMacroStep(command, masks).flags, 7);
  });

  test('mirror perspectives and empty replays count once per source file', () => {
    const selected = [
      { replayId: 'a', side: 0, mirror: true, oppCharId: 5, recordedFrames: 200 },
      { replayId: 'b', side: 1, mirror: false, oppCharId: 7, recordedFrames: 0 },
    ];
    const episodes = [0, 1].map((side) => ({
      replayId: 'a',
      side,
      oppChar: 5,
      length: 3,
      valid: 2,
      outOfRange: 1,
    }));
    const stats = summarizeAllMatchups(episodes, selected, 'any');
    assert.equal(stats.totalPerspectives, 3);
    assert.deepEqual(stats.emptyPerspectives, [
      { replayId: 'b', side: 1, oppCharId: 7, recordedFrames: 0 },
    ]);
    assert.deepEqual(stats.perCharacter[5], {
      id: 5,
      replays: 1,
      decisions: 6,
      valid: 4,
      outOfRange: 2,
    });
    assert.deepEqual(stats.perCharacter[7], {
      id: 7,
      replays: 1,
      decisions: 0,
      valid: 0,
      outOfRange: 0,
    });
    assert.equal(stats.outOfRangeOppAct, 2);
  });

  test('generic V3 filters pinned sets, IDs and equal payload sizes before reading replay bytes', async (t) => {
    const sample = await deckSamples(t, { 13: [[1], [2], [3]] });
    const generated = JSON.parse(await readFile(sample.manifest));
    const eligible = ['deck-13-0-0', 'deck-13-1-0']
      .map((id) => generated.replays.find((row) => row.id === id))
      .map((row) => ({
        ...row,
        file: join(dirname(sample.manifest), row.file),
      }));
    const sets = new Set(['excluded-set']),
      heldIds = new Set(['excluded-id']),
      heldSizes = new Set([1]);
    const folder = await mkdtemp(join(tmpdir(), 'generic-v3-partition-'));
    t.after(() => rm(folder, { recursive: true, force: true }));
    const manifest = join(folder, 'manifest.json');
    const base = { ...eligible[0], file: 'does-not-exist.rep' };
    const size = [...heldSizes][0];
    await writeFile(join(folder, 'alias.rep'), Buffer.alloc(size));
    await writeFile(
      manifest,
      JSON.stringify({
        replays: [
          { ...base, id: [...heldIds][0] },
          { ...base, id: 'set-alias', set: [...sets][0] },
          { ...base, id: 'declared-size-alias', bytes: size },
          { ...base, id: 'actual-size-alias', file: 'alias.rep' },
          ...eligible,
          { ...eligible[0], id: 'duplicate', set: 'duplicate-set' },
        ],
      }),
    );
    const result = await selectMacroReplays(
      {
        replaysRoot: manifest,
        excludePinnedBeforeRead: true,
        targetChar: 13,
        minElo: 2300,
      },
      async () => ({ sets, heldIds, heldSizes }),
    );
    assert.deepEqual(
      result.selected.map((row) => row.replayId),
      eligible.map((row) => row.id),
    );
    assert.equal(result.heldSets.length, 1);
  });
}

{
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
    const result = labelGenericDecision(
      state,
      {
        frameCount: input.length + words.length,
        player1: { inputWords: input.concat(side ? words.map(() => 0) : words) },
        player2: { inputWords: input.concat(side ? words : words.map(() => 0)) },
      },
      side,
      data,
    );
    if (result) {
      assert.equal(result.roundIndex, state.currentRound);
      assert.equal(result.frameIndex, state.frame);
    }
    return result;
  }

  function assertCommand(result, macro, bucket, dt) {
    const { roundIndex, frameIndex, ...command } = result;
    assert.deepEqual(command, { macro, bucket, dt, reason: null, command: true });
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
    for (let i = 0; block.players[0].actionId !== 150 && i < 15; i++)
      block = step(block, options, 4);
    assert.equal(block.players[0].actionId, 150);
    assert.ok(block.players[0].hitstop > 0);

    const masks = extractMacroMasks(block, 0, options);
    assert.deepEqual(
      [MACRO_COUNT, GENERIC_MACRO_V3_SELF_DIM, GENERIC_MACRO_ENV_DIM],
      [55, 115, 91],
    );
    assert.deepEqual([...masks.delayMask.slice(8, 11)], [512, 512, 512]);
    assert.equal(masks.isCancelContext, true);
    for (const [i, word] of [129, 137, 133].entries()) {
      const macro = 8 + i,
        action = 208 + i,
        bucket = 9;
      let reference = block,
        dt = 1;
      while (step(reference, options, word).players[0].actionId !== action && dt < 35) {
        reference = step(reference, options, 4);
        dt++;
      }
      assert.ok(dt === DELAY_BUCKETS[bucket] + block.players[0].hitstop + 1 && dt < 35);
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
}

{
  const createMacroExecutor = createYoumuExecutor;
  const extractMacroMasks = extractYoumuMasks;
  const DELAY_BUCKETS = YOUMU_DELAY_BUCKETS;
  const data = await loadMatchData([5]);
  const options = {
    data,
    v5: true,
    v4: true,
    v3: true,
    actionable: true,
    executor: createMacroExecutor,
    labelEvent: (old, p) => realizedEvent(old, p, true, true),
  };
  const step = (s, side, w) => advance(s, side ? 0 : w, side ? w : 0, data, {});

  function check(state, side, words, macro) {
    const prefix = Array(state.inputIndex).fill(0),
      neutral = words.map(() => 0);
    const replay = {
      frameCount: prefix.length + words.length,
      player1: { inputWords: prefix.concat(side ? neutral : words) },
      player2: { inputWords: prefix.concat(side ? words : neutral) },
    };
    const masks = extractMacroMasks(state, side, options);
    const label = inverse(
      tapeFor(state, replay, data, side, true, options),
      side,
      data,
      masks,
      true,
    );
    assert.deepEqual([label.macro, label.dt, label.reason], [macro, words.length, null]);
    const { flags } = encodeMacroStep(label, masks);
    assert.ok(!masks.delayMask.some((bits) => bits >= 2) || flags & 2);
    return DELAY_BUCKETS[label.bucket];
  }
  test('Youmu completes each Border Escape with the second D edge on either side', () => {
    for (const side of [0, 1]) {
      let s = startMatch(data);
      setAction(context(s, data, {}), s.players[side], 151);
      const back = side ? 8 : 4;
      s = step(step(s, side, 128 | back), side, back);
      for (const [i, w] of [130, 130 | back, 128 | (12 ^ back), 128 | back].entries())
        check(s, side, [w], 21 + i);
    }
  });
  test('a legal border escape survives more than 127 wall frames of stop', () => {
    let s = startMatch(data);
    setAction(context(s, data, {}), s.players[0], 151);
    s.players[0].hitstop = 140;
    const mask = extractMacroMasks(s, 0, options);
    assert.equal(mask.macroMask[21], 1);
    assert.ok(mask.delayMask[21] & 2);
    const runner = createMacroExecutor({ ...options, side: 0 });
    runner.startMacro(s, 21, 1);
    for (let n = 0; n < 160 && !runner.needsDecision(s); n++) s = step(s, 0, runner.nextWord(s));
    assert.equal(s.players[0].actionId, 220);
    assert.equal(runner.status().committed, true);
  });
  test('Youmu holds guard through hitstop and buffers three high jump directions', () => {
    let s = startMatch(data);
    s.players[0].positionX = 300;
    s.players[1].positionX = 350;
    s = advance(s, 4, 16, data, {});
    for (let i = 0; i < 20 && s.players[0].actionId !== 150; i++) s = step(s, 0, 4);
    assert.ok(s.players[0].hitstop > 0);
    for (const [i, w] of [129, 137, 133].entries()) {
      let branch = s;
      const words = [];
      while (words.length < 50 && step(branch, 0, w).players[0].actionId !== 208 + i) {
        words.push(4);
        branch = step(branch, 0, 4);
      }
      assert.ok(words.length < 50);
      words.push(w);
      assert.ok(check(s, 0, words, 8 + i) > 0);
    }
  });
  test('held directional card input can declare on recovery with a single receipt', () => {
    let s = startMatch(data);
    const p = s.players[0];
    p.deck = [104, 0, 0, 0, 0];
    for (let i = 0; i < 5; i++) assert.ok(drawCard(context(s, data, {}), p));
    check(s, 0, [512], 51);
    check(s, 0, [516], 54);
    s = step(s, 0, 18);
    for (let i = 0; i < 23; i++) s = step(s, 0, 0);
    s = step(s, 0, 516);
    assert.equal(s.players[0].actionId, 311);
    assert.ok(s.players[0].inputData.keyInput.spellcard);
    check(s, 0, [516], 54);
    s = step(s, 0, 516);
    for (let i = 0; i < 50; i++) {
      const next = step(s, 0, 0);
      assert.equal(options.labelEvent(s.players[0], next.players[0]), null);
      s = next;
    }
  });
}

{
  const createMacroExecutor = createYoumuExecutor;
  const extractMacroMasks = extractYoumuMasks;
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
      roundIndex: stopped.currentRound,
      frameIndex: stopped.frame,
      macro: CHANGE_CARD,
      bucket: 0,
      dt: press + 1,
      reason: null,
      command: true,
    });
    const cycled = tape.get(press + 1).state;
    tape.consume(press + 1);
    assert.deepEqual(inverse(tape, 0, data, extractMacroMasks(cycled, 0, options), true), {
      roundIndex: cycled.currentRound,
      frameIndex: cycled.frame,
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
}
