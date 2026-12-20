import assert from 'node:assert/strict';
import test from 'node:test';
import { LiveStateAdapter } from '../../agents/neural/live.ts';
import { decodeTick, encodeTick } from '../../battle/live/wire.ts';
import { replayTick } from '../live/replay.ts';
import { loadMatchData, startMatch, replayStepper } from '../../battle/engine.ts';
import { setForecastAction } from '../../battle/forecast/index.ts';
import type { BattleState } from '../../battle/types.ts';
import {
  closeYoumuReplayPlans,
  planYoumuStaticFromState,
  extractBattleFacts,
  youmuReplayPlan,
} from '../../macro/index.ts';

const data = await loadMatchData(5, 5);
function guard(id = 151, age = 5) {
  const s = startMatch(data);
  setForecastAction(s, data, 0, id);
  const tick = replayStepper(s, data);
  for (let i = 0; i < age; i++) tick(4, 0);
  return s;
}
function compare(s: BattleState, match = data, macros = [8, 9, 10, 21, 22, 23, 24]) {
  const actual = planYoumuStaticFromState(s, 0, match);
  const direct = extractBattleFacts(s, 0, match);
  const wire = new LiveStateAdapter(match)
    .adapt(decodeTick(encodeTick(replayTick(s, match, 0))))
    .plannerFacts(0);
  for (const key of [
    'opponentCurrentFrame',
    'opponentAttackLock',
    'opponentHitstop',
    'opponentBufferTimer',
    'opponentBufferedA',
    'opponentBufferedDown',
    'sakuyaSlow',
    'projectiles',
  ] as const)
    assert.deepEqual(wire[key], direct[key], key);
  try {
    for (const m of macros) {
      const expected = youmuReplayPlan(s, 0, match, m);
      assert.equal(actual.delayMask[m], expected?.bits ?? 0, 'macro ' + m);
      for (const [b, p] of (expected?.row ?? []).entries()) {
        if (!p || p.hold) continue;
        const { ids, ...plan } = p;
        assert.deepEqual(actual.plans[m]?.[b], plan, 'macro ' + m + ' bucket ' + b);
      }
    }
  } finally {
    closeYoumuReplayPlans(s, 0, match);
  }
  return actual;
}

test('DD uses the 14 preceding input words and expires during hitstop', () => {
  for (const [ago, freeze, words] of [
    [14, 0, [130]],
    [15, 0, [132, 4, 130]],
    [14, 1, [132, 4, 130]],
    [2, 1, undefined],
    [2, 2, [132, 4, 130]],
    [2, 3, undefined],
  ] as const) {
    const s = guard(),
      p = s.players[0],
      history = p.inputData.commandInputBuffer;
    history[history.length - ago] = 128;
    p.hitstop = freeze;
    const plan = compare(s).plans[21]?.[0];
    assert.deepEqual(plan && !plan.hold ? plan.words : undefined, words);
  }
});
test('held D requires a release, two old edges may trigger escape during the wait', () => {
  for (const two of [false, true]) {
    const s = guard(),
      p = s.players[0];
    replayStepper(s, data)(132, 0);
    const history = p.inputData.commandInputBuffer;
    if (two) history[history.length - 3] = 128;
    const result = compare(s);
    const plan = result.plans[21]?.[0];
    assert.ok(plan && !plan.hold);
    assert.deepEqual(plan.words, two ? [130] : [4, 130]);
    if (two) assert.equal(result.delayMask[21], 1);
  }
});
test('guard dispatch on the last two ticks distinguishes BE, jump and hitstop', () => {
  for (const age of [14, 15])
    for (const freeze of [0, 1, 2]) {
      const s = guard(151, age),
        p = s.players[0];
      p.hitstop = freeze;
      const history = p.inputData.commandInputBuffer;
      history[history.length - 2] = 128;
      const result = compare(s);
      assert.equal(result.delayMask[8], age === 14 ? 2 : freeze ? 0 : 1);
      assert.equal(result.delayMask[21], Number(age === 14 && freeze !== 1));
    }
});
test('reblocking a jab resets the same guard and stops the wait on a different guard', () => {
  for (const [id, age, attack, bits] of [
    [150, 1, 330, 8071],
    [151, 5, 300, 7],
  ]) {
    const s = guard(id, age);
    s.players[1].positionX = s.players[0].positionX + 60;
    setForecastAction(s, data, 1, attack);
    const result = compare(s);
    assert.equal(result.delayMask[8], id === 150 ? 1 << 15 : 0);
    assert.equal(result.delayMask[21], bits);
  }
});
test('a pending 510 projectile extends guard before the original release', () => {
  const s = guard(152, 1);
  s.players[0].positionX = 40;
  s.players[1].positionX = 190;
  setForecastAction(s, data, 1, 510);
  s.players[1].mem[1708] = 1;
  const tick = replayStepper(s, data);
  for (let i = 0; i < 9; i++) tick(4, 0);
  const result = compare(s);
  assert.equal(result.delayMask[8], 0);
  assert.equal(result.delayMask[21], 63743);
});
test('guard handles crossing, air landing and a stale spell lock', () => {
  const cross = guard();
  cross.players[1].positionX = cross.players[0].positionX - 200;
  const result = compare(cross);
  assert.equal(result.delayMask[8], 1 << 10);
  assert.equal(result.delayMask[9], 0);
  const air = guard(158, 0);
  air.players[0].positionY = 10;
  air.players[0].speedY = -4;
  assert.equal(compare(air).delayMask[23], 0);
  const lock = guard(151, 0);
  lock.players[0].mem[2062] = 1;
  assert.equal(compare(lock).delayMask[21], 8191);
});

test('Reimu 414 re-arms during air guard and adds hitstop to the later BE buckets', async () => {
  const matchup = await loadMatchData(5, 0);
  const s = startMatch(matchup, 5, 7, 14, 0),
    [p, q] = s.players;
  p.positionY = 180;
  q.positionY = 200;
  q.positionX = p.positionX + 130;
  setForecastAction(s, matchup, 0, 9);
  setForecastAction(s, matchup, 1, 414);
  p.speedY = 5;
  p.gravityY = 0.25;
  const tick = replayStepper(s, matchup);
  for (let i = 0; i < 27; i++) tick(4, 0);
  assert.equal(p.actionId, 158);
  assert.equal(p.hitstop, 0);
  const result = compare(s, matchup);
  assert.equal(result.delayMask[23], 65528);
  assert.deepEqual(
    result.plans[23]?.slice(3).map((plan) => plan && !plan.hold && plan.wait),
    Array.from({ length: 13 }, (_, i) => 7 + i),
  );
});

test('a buffered follow-up jab shifts the 2DD delay buckets across hitstop', () => {
  const s = startMatch(data),
    [p, q] = s.players,
    tick = replayStepper(s, data);
  q.positionX = p.positionX + 60;
  for (let i = 0; i < 13; i++) tick(4, i === 0 ? 16 : 0);
  tick(4, 16);
  assert.equal(p.actionId, 150);
  assert.equal(p.hitstop, 2);
  assert.equal(q.inputData.bufferedKeyInput.a, 1);
  const result = compare(s, data, [21, 24]);
  assert.equal(result.delayMask[21], 16143);
  const plan = result.plans[21]?.[8];
  assert.ok(plan && !plan.hold);
  assert.equal(plan.wait, 19);
});
test('BE max spirit threshold uses the current weather', () => {
  for (const [spirit, weather, bits] of [
    [199, 21, 0],
    [200, 21, 8191],
    [199, 0, 8191],
  ]) {
    const s = guard(151, 0),
      p = s.players[0];
    p.maxSpirit = p.spirit = spirit;
    p.mem[1324] = s.weather.active = s.weather.displayed = weather;
    s.weather.timer = 500;
    assert.equal(compare(s).delayMask[21], bits);
  }
});
test('Sakuya alternating stop changes dispatch parity and survives Wire v4 tail projection', async () => {
  const matchup = await loadMatchData(5, 2);
  for (const [slow, hitstop, bits] of [
    [200, 0, 1],
    [199, 0, 0],
    [200, 4, 0],
    [4, 1, 1023],
  ]) {
    const s = startMatch(matchup, 5, 7, 14, 2),
      [p, q] = s.players,
      tick = replayStepper(s, matchup);
    setForecastAction(s, matchup, 0, 151);
    for (let i = 0; i < 3; i++) tick(4, 0);
    q.mem[2194] = slow;
    q.mem[1192] = slow % 2;
    p.hitstop = hitstop;
    assert.equal(compare(s, matchup).delayMask[21], bits);
  }
});
