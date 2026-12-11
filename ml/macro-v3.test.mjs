import test from 'node:test';
import assert from 'node:assert/strict';
import { advance, startMatch, loadMatchData } from '../battle/engine.mjs';
import { Eb as context, sa as setAction, W as stop } from '../battle/game-rules.mjs';
import { benchmarkSets } from './replay-sets.mjs';
import { tkTrial } from '../analysis/pressure/tk-exam.mjs';
import {
  createCancelClock,
  createMacroExecutor,
  extractMacroExtraFeatures,
  extractMacroMasks,
} from './macros.mjs';
import { coverShots, myonBusyFrames, persistentMyon } from './myon.mjs';
import { macroEnvFeatures, MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM } from './features.mjs';

const data = await loadMatchData(5, 0);
const seed = startMatch(data, 5, 7, 14, 0);
const opts = { data, actionable: true, v3: true };
const tick = (s, w = 0) => advance(s, w, 0, data, {});
const tape = [seed];
for (let f = 1; f <= 103; f++) tape.push(tick(tape.at(-1), f === 1 ? 66 : 0));

test('executor inputs reach 307 on F7, and blocked 4A/2A resets on F34/F36', () => {
  for (const [normal, jump, attack] of [
    [0, 1, 7],
    [29, 28, 34],
    [30, 30, 36],
  ]) {
    const trial = tkTrial(data, { normal });
    assert.deepEqual([trial.jump, trial.attack, trial.height], [jump, attack, 17.5]);
  }
  assert.equal(tkTrial(data, { distance: 110 }).advantage, 2);
  assert.equal(tkTrial(data, { distance: 185, low: true }).advantage, 8);
  for (const [low, guard, adv] of [
    [false, 152, 1],
    [true, 165, 7],
  ]) {
    const t = tkTrial(data, { low });
    assert.deepEqual([t.guard, t.advantage], [guard, adv]);
  }
});

test('each mailbox write at F102 drops and at F103 is delivered, including motion prefixes', () => {
  for (const [macro, word, start, seq] of [
    [49, [2, 0, 34], 85, 8],
    [39, [72], 82, 3],
    [38, [66], 92, 5],
    [37, [64], 86, 2],
    [50, [2, 0, 66], 78, 8],
  ]) {
    for (const delta of [0, 1]) {
      let state = tape[start - 1 + delta];
      assert.equal(extractMacroMasks(state, 0, { data, actionable: true }).delayMask[macro], 1);
      assert.equal(extractMacroMasks(state, 0, opts).delayMask[macro], delta);
      const executor = createMacroExecutor({ ...opts, side: 0 });
      if (delta) executor.startMacro(state, macro);
      else assert.throws(() => executor.startMacro(state, macro), /Illegal macro/);
      let spent = 0;
      const stats = {
        event(e) {
          if (e.side === 0 && e.kind === 'spiritSpent') spent += e.amount;
        },
      };
      for (let f = start + delta; f <= 102 + delta; f++)
        state = advance(state, word[f - start - delta] ?? 0, 0, data, { stats });
      assert.equal(persistentMyon(state, 0).sequenceId, delta ? seq : 0);
      assert.equal(spent, 200);
    }
  }
});

test('busy duration follows 6C bounds and 22B speed decay with busy byte clear', () => {
  for (const [words, seq] of [
    [[72], 3],
    [[2, 0, 34], 8],
  ]) {
    let state = seed,
      ticks = 0;
    do {
      state = tick(state, words[ticks++] ?? 0);
    } while (persistentMyon(state, 0).sequenceId !== seq && ticks < 40);
    assert.equal(state.players[0].mem[2257], 0);
    const predicted = myonBusyFrames(state, 0, data);
    let branch = state;
    for (let i = 1; i <= predicted; i++) {
      branch = tick(branch);
      assert.equal(persistentMyon(branch, 0).sequenceId, i === predicted ? 0 : seq);
    }
    // Put the owner in neutral while keeping the verified busy object.
    setAction(context(state, data, {}), state.players[0], 0);
    assert.equal(extractMacroMasks(state, 0, opts).macroMask[38], 0);
  }
});

test('V3 preserves prefixes, measures persistent Myon, active cover, guard poses and BE', () => {
  const state = structuredClone(tape[25]),
    q = state.players[1],
    m = persistentMyon(state, 0);
  const extra = extractMacroExtraFeatures(state, 0, { ...opts, cancelContactAge: 6 });
  assert.equal(61 + extra.length, MACRO_V3_SELF_DIM);
  assert.deepEqual(
    extra.slice(0, 16),
    extractMacroExtraFeatures(state, 0, { data, actionable: true }),
  );
  assert.ok(extra.every(Number.isFinite));
  assert.equal(extra[16], 1);
  assert.equal(extra[26], 1);
  assert.equal(extra[30], Math.fround((91 - m.currentFrame) / 90));
  assert.ok(coverShots(state, 0).length > 0);
  assert.equal(extra[33], coverShots(state, 0).length / 4);
  assert.equal(extra.at(-1), Math.fround(0.2));
  for (const [id, index] of [
    [152, 93],
    [154, 94],
    [158, 95],
    [161, 96],
    [165, 97],
    [143, 98],
  ]) {
    setAction(context(state, data, {}), q, id);
    q.positionX = 1200;
    q.positionY = id === 158 ? 100 : 0;
    q.hitstop = 3;
    q.poseFrame = 1;
    const env = macroEnvFeatures(state, 0, MACRO_V3_ENV_DIM, data);
    assert.deepEqual(env.slice(0, 91), macroEnvFeatures(state, 0, 91));
    assert.ok(env.every(Number.isFinite));
    assert.equal(env[index], 1);
    assert.equal(env[92], 1);
    const sum = data.actionSequences(0, id).sequences[0].poses.reduce((n, p) => n + p.duration, 0);
    assert.equal(env[99], id === 143 ? 0 : Math.fround((sum + 2) / 40));
    assert.equal(env[100], +(id <= 158 && id >= 150));
  }
  const clock = createCancelClock(),
    p = state.players[0];
  p.poseCancellable = true;
  p.collisionType = 2;
  p.hitstop = 0;
  assert.equal(clock(state, 0), 0);
  state.frame++;
  assert.equal(clock(state, 0), 1);
  state.frame++;
  p.hitstop = 2;
  clock(state, 0);
  state.frame++;
  assert.equal(clock(state, 0), 2);
  p.actionId = 0;
  state.frame++;
  assert.equal(clock(state, 0), 0);
});

test('gate separates owner hitstop from object time and honors spell freeze', () => {
  for (const spell of [false, true]) {
    const state = structuredClone(tape[90]);
    if (spell) state.players[1].mem[stop] = 4;
    else state.players[0].hitstop = 4;
    const masks = extractMacroMasks(state, 0, opts);
    assert.equal(masks.macroMask[38], spell ? 0 : 1);
  }
});

test('a Myon cancel can keep later buckets when delay zero drops', () => {
  let state = structuredClone(tape[83]);
  const p = state.players[0];
  setAction(context(state, data, {}), p, 330);
  p.collisionType = 2;
  const masks = extractMacroMasks(state, 0, opts);
  assert.equal(masks.macroMask[38], 1);
  assert.equal(masks.delayMask[38], 0b011000);
  const executor = createMacroExecutor({ side: 0, ...opts });
  assert.throws(() => executor.startMacro(state, 38, 2), /Illegal macro/);
  executor.startMacro(state, 38, 4);
  for (let f = 84; f <= 103; f++) state = tick(state, executor.nextWord(state));
  assert.equal(persistentMyon(state, 0).sequenceId, 5);
});

test('set holdout is stable across ordering, repeated rounds and mirror perspectives', () => {
  const rows = Array.from({ length: 32 }, (_, i) => ({ oppId: i % 4, set: String(i) }));
  const held = benchmarkSets(rows);
  assert.equal(held.size, 8);
  assert.deepEqual(benchmarkSets([...rows, ...rows].reverse()), held);
  for (const char of [0, 1, 2, 3])
    assert.equal(rows.filter((r) => r.oppId === char && held.has(r.set)).length, 2);
});

test('5C shots do not count as ground 2C cover, and spell lock follows 602', () => {
  let state = tick(seed, 64);
  for (let i = 0; i < 35; i++) state = tick(state);
  assert.ok(state.objectManagers[0].slots.some((o) => o?.actionId === 801 && o.sequenceId === 0));
  assert.equal(coverShots(state, 0).length, 0);
  setAction(context(state, data, {}), state.players[0], 602);
  state = tick(state);
  assert.equal(persistentMyon(state, 0).sequenceId, 6);
  const duration = myonBusyFrames(state, 0, data);
  assert.ok(duration > 1 && duration < 600);
  for (let i = 0; i < duration - 1; i++) state = tick(state);
  assert.notEqual(persistentMyon(state, 0).sequenceId, 0);
  assert.equal(persistentMyon(tick(state), 0).sequenceId, 0);
});
