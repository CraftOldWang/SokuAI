import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { advance, setForecastAction } from '../../battle/forecast/index.ts';
import type { BattleState } from '../../battle/types.ts';
import { labelGenericEvent, plansFor, receipt } from '../../macro/planner/generic.ts';
import { genericStaticMask } from '../../macro/planner/static/generic.ts';

const data = await loadMatchData([3, 4, 5, 6, 11, 19]);
const next = (s: BattleState, w: number) => advance(s, w, 0, data, {});
function check(s: BattleState, m: number, id: number, bucket = 0) {
  const forecast = plansFor(s, 0, { data });
  const stat = genericStaticMask(s, 0, data);
  assert.equal(stat.delayMask[m], forecast.bits[m]);
  const a = forecast.rows[m]?.[bucket],
    b = stat.plans[m]?.[bucket];
  assert.ok(a && !a.hold && b && !b.hold);
  assert.equal(a.expected, id);
  assert.equal(b.expected, id);
  assert.deepEqual(a.words, b.words);
  let before = s;
  for (let i = 0; i < a.wait; i++) before = next(before, 0);
  for (const word of a.words.slice(0, -1)) before = next(before, word);
  const after = next(before, a.words.at(-1)!);
  assert.equal(after.players[0].actionId, id);
  assert.equal(labelGenericEvent(before.players[0], after.players[0], { data })?.macro, m);
}

test('flight, wakeup, jump and attack animation boundaries do not issue commands', () => {
  const p = startMatch(data, 4, 7, 14, 5).players[0];
  for (const [actionId, m] of [
    [214, 17],
    [197, 25],
    [209, 9],
    [307, 32],
    [520, 49],
  ]) {
    const old = { ...p, actionId, currentFrame: 5, sequenceId: 0 };
    const after = { ...old, currentFrame: 0, poseFrame: 0, sequenceId: 1, prevWord: 136 };
    assert.equal(labelGenericEvent(old, after, { data }), null);
    assert.equal(receipt(m, old, after, new Set([actionId])), false);
  }
  const old = { ...p, actionId: 303, currentFrame: 7 };
  assert.equal(
    labelGenericEvent(old, { ...old, currentFrame: 0, poseFrame: 0, prevWord: 18 }, { data })
      ?.macro,
    30,
  );
  const flight = { ...p, actionId: 214, sequenceId: 6 };
  assert.equal(
    labelGenericEvent(
      flight,
      { ...flight, sequenceId: 0, currentFrame: 0, poseFrame: 0, prevWord: 136 },
      { data },
    )?.macro,
    17,
  );
});

test('landing and takeoff resolve the dispatched action, retaining unknown IDs', () => {
  const p = startMatch(data, 4, 7, 14, 5).players[0];
  for (const [height, actionId, macro] of [
    [1, 301, 28],
    [0, 307, 32],
    [1, 414, 37],
    [0, 320, 28],
    [0, 599, null],
  ] as const)
    assert.equal(
      labelGenericEvent({ ...p, positionY: height }, { ...p, actionId, positionY: 0 }, { data })
        ?.macro,
      macro,
    );
});

test('Suwako submerged shared IDs round trip by direction and skill variant', () => {
  for (const facing of [1, -1]) {
    let s = startMatch(data, 19, 7, 14, 5);
    if (facing < 0) {
      s.players[0].positionX = 950;
      s.players[1].positionX = 300;
    }
    for (let i = 0; i < 32; i++) s = next(s, 2);
    assert.equal(s.players[0].direction, facing);
    for (const [m, id] of [
      [28, 303],
      [29, 303],
      [30, 303],
      [31, 304],
      [32, 332],
      [34, 402],
      [35, 402],
      [36, 403],
      [37, 412],
      [38, 412],
      [39, 412],
      [45, 522],
      [49, 562],
      [50, 563],
    ])
      check(s, m, id);
    const alt = next(s, 2);
    alt.players[0].mem[1704] = 1;
    alt.players[0].mem[1700] = 255;
    alt.players[0].mem[1736] = 1;
    check(alt, 47, 507);
    check(alt, 48, 508);
  }
});

test('Aya alternate 22 follow-up opens on frame eight and uses the A command', () => {
  let s = startMatch(data, 11, 7, 14, 5);
  s.players[0].mem[1710] = 1;
  s.players[0].mem[1702] = 255;
  s.players[0].mem[1742] = 1;
  s = [2, 0, 34].reduce(next, s);
  for (let i = 0; i < 65; i++) s = next(s, 0);
  assert.equal(s.players[0].sequenceId, 5);
  assert.equal(s.players[0].currentFrame, 6);
  assert.equal(plansFor(s, 0, { data }).bits[28], 0xfffc);
  check(s, 28, 554, 2);
  s = next(next(s, 0), 0);
  check(s, 28, 554);
  for (const [level, m] of [
    [2, 34],
    [3, 37],
  ]) {
    s = next(s, 0);
    s.players[0].mem[1710] = s.players[0].mem[1742] = level;
    check(s, m, 554);
  }
});

test('an airborne double tap can complete from the command buffer', () => {
  const s = startMatch(data, 4, 7, 14, 5);
  s.players[0].positionY = 200;
  setForecastAction(s, data, 0, 9);
  const ready = [0, 8, 0].reduce(next, s);
  check(ready, 11, 202);
  check(ready, 12, 203);
  const plan = plansFor(ready, 0, { data }).rows[11]?.[0];
  assert.ok(plan && !plan.hold);
  assert.deepEqual(plan.words, [8]);
});

test('Suwako dash and submerged 522 use distinct inputs and recovery windows', () => {
  let s = startMatch(data, 19, 7, 14, 5);
  for (let i = 0; i < 22; i++) s = next(s, i ? 8 : 136);
  for (const [m, id] of [
    [40, 305],
    [45, 520],
    [46, 522],
    [47, 500],
    [48, 501],
  ])
    check(s, m, id);
  for (let i = 0; i < 9; i++) s = next(s, 0);
  assert.equal(s.players[0].sequenceId, 2);
  assert.equal(genericStaticMask(s, 0, data).macroMask[40], 0);
  assert.equal(plansFor(s, 0, { data }).bits[40], 0);
  check(s, 48, 501);
});

test('a dash-start attack press remains buffered for the first actionable frame', () => {
  const s = next(startMatch(data, 3, 7, 14, 5), 136 | 16);
  assert.equal(s.players[0].actionId, 200);
  check(s, 40, 305);
  const plan = plansFor(s, 0, { data }).rows[40]?.[0];
  assert.ok(plan && !plan.hold);
  assert.deepEqual(plan.words, [24]);
});

test('Remilia air A follow-up is available after contact', () => {
  let s = startMatch(data, 6, 7, 14, 5);
  s.players[1].positionX = s.players[0].positionX + 60;
  for (const side of [0, 1] as const) {
    s.players[side].positionY = 180;
    setForecastAction(s, data, side, 9);
  }
  s = next(s, 16);
  for (let i = 0; i < 17; i++) s = next(s, 0);
  assert.equal(s.players[0].actionId, 306);
  assert.equal(s.players[0].collisionType, 1);
  check(s, 28, 325);
});
