import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, sa as setAction, ua as drawCard } from '../battle/game-rules.mjs';
import { createMacroExecutor, extractMacroMasks, DELAY_BUCKETS } from './macros.mjs';
import { realizedEvent, encodeMacroStep } from './export-macro-dataset.mjs';
import { inverse, tapeFor } from './macro-replay-labeler.mjs';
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
  const label = inverse(tapeFor(state, replay, data, side, true, options), side, data, masks, true);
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
