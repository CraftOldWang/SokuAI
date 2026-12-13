import assert from 'node:assert/strict';
import test from 'node:test';
import { copy, loadMatchData, replayStepper, startMatch } from '../../battle/engine.ts';
import { startYoumuDeckMatch } from '../../scenarios/decks/index.ts';
import { context, drawCard } from '../../battle/queries/replay.ts';
import { setForecastAction } from '../../battle/forecast/index.ts';
import type { BattleState, Side } from '../../battle/types.ts';
import {
  extractBattleFacts,
  planYoumuStatic,
  planYoumuStaticFromState,
  extractYoumuMacroMasks,
  createYoumuMacroExecutor,
  DELAY_BUCKETS,
  myonBusyFramesStatic,
  myonBusyFrames,
  persistentMyon,
} from '../../macro/index.ts';

const data = await loadMatchData(5, 5);
function compare(s: BattleState, side: Side = 0) {
  const forecast = extractYoumuMacroMasks(s, side, { data, v5: true });
  const actual = planYoumuStaticFromState(s, side, data);
  const { plans, ...masks } = actual;
  assert.deepEqual(masks, forecast, 'action ' + s.players[side].actionId);
  for (const [m, bits] of actual.delayMask.entries()) {
    for (let b = 0; b < DELAY_BUCKETS.length; b++)
      assert.equal(!!plans[m]?.[b], !!(bits & (1 << b)));
  }
  return actual;
}

test('Youmu dispatch facts survive JSON round trip independently of both player buffers', () => {
  const s = startMatch(data);
  const p = s.players[1];
  p.mem[1708] = 2;
  p.mem[2048] = 1;
  p.inputData.commandInputBuffer.push(8, 10);
  p.inputData.bufferedKeyInput.b = 1;
  p.inputManager.a = 1;
  const f = extractBattleFacts(s, 1, data);
  assert.equal(f.youmu?.fresh, 16);
  assert.equal(f.buffered, 32);
  assert.equal(f.usedSkills[0], 1);
  assert.equal(f.skills[8], 2);
  assert.equal(f.facing, -1);
  const snapshot = JSON.parse(JSON.stringify(f));
  const plans = planYoumuStaticFromState(s, 1, data);
  p.inputData.commandInputBuffer.fill(0);
  p.mem[1708] = 0;
  p.inputManager.a = 0;
  assert.deepEqual(JSON.parse(JSON.stringify(f)), snapshot);
  assert.deepEqual(planYoumuStatic(snapshot, data), plans);
  assert.throws(() => planYoumuStatic({ ...f, characterId: 0 }, data), /Youmu facts/);
});

test('neutral, air, post-contact and tech use the same timing and actual command receipts', () => {
  for (const side of [0, 1] as const) {
    for (const [action, y, macro] of [
      [0, 0, 43],
      [9, 320, 28],
      [330, 0, 38],
      [71, 240, 25],
      [98, 0, 26],
      [151, 0, 23],
      [158, 200, 24],
    ]) {
      const s = startMatch(data),
        p = s.players[side];
      p.positionY = y;
      setForecastAction(s, data, side, action);
      if (action === 330) p.collisionType = 2;
      if (action === 71) p.untech = 0;
      const result = compare(s, side);
      const executor = createYoumuMacroExecutor({ side, data, v5: true, plannerMode: 'static' });
      assert.throws(() => executor.startMacro(s, macro), /Missing static/);
      const plan = result.plans[macro]?.[0];
      assert.ok(plan && !plan.hold, 'action ' + action);
      executor.startMacro(s, macro, 0, result.plans);
      const tick = replayStepper(s, data);
      for (let i = 0; i < 150 && !executor.needsDecision(s); i++) {
        const word = executor.nextWord(s);
        tick(side ? 0 : word, side ? word : 0);
      }
      assert.ok(executor.needsDecision(s));
      assert.ok(
        executor.lastOutcome().committed,
        JSON.stringify({ action, side, plan, result: executor.lastOutcome() }),
      );
      assert.equal(p.actionId, plan.expected);
    }
  }
});

test('activation, upgrade, held spell, card lock and cycle plans respect card state', () => {
  for (const card of [101, 202, 205]) {
    const s = startYoumuDeckMatch(data, 1),
      p = s.players[0];
    assert.ok(p.deck.includes(card));
    p.deck.unshift(...p.deck.splice(p.deck.indexOf(card), 1));
    for (let i = 0; i < 5; i++) assert.ok(drawCard(context(s, data, {}), p));
    const masks = compare(s);
    assert.equal(masks.macroMask[51], 1);
    assert.equal(masks.macroMask[54], Number(card === 101));
    assert.equal(masks.macroMask[52], 1);
    if (card > 200) assert.equal(masks.plans[51]?.[0]?.expected, card + 400);
    s.frame++;
    p.inputData.keyInput.spellcard = 2;
    p.inputManager.spellcard = 2;
    p.prevWord = 512;
    const held = compare(s).plans[51]?.[0];
    assert.ok(held && !held.hold);
    assert.deepEqual(held.words, [0, 512]);
    p.mem[2102] = 1;
    const locked = planYoumuStaticFromState(s, 0, data);
    for (const m of [51, 52, 54]) assert.equal(locked.macroMask[m], 0);
  }
});

test('a buffered jab can chain on the first tick after hitstop', () => {
  const s = startMatch(data),
    p = s.players[0],
    tick = replayStepper(s, data);
  s.players[1].positionX = p.positionX + 60;
  tick(16, 0);
  for (let i = 0; i < 30 && !(p.collisionType === 1 && p.hitstop <= 4); i++) tick(0, 0);
  assert.ok(p.hitstop > 0);
  while (p.hitstop) tick(16, 0);
  const jab = planYoumuStaticFromState(s, 0, data).plans[28]?.[0];
  assert.ok(jab && !jab.hold);
  assert.equal(jab.elapsed, 1);
  assert.equal(jab.expected, 320);
  tick(jab.words[0], 0);
  assert.equal(p.actionId, 320);
});

test('2C delivery excludes the simultaneous mailbox write but retains later cancel buckets', () => {
  const s = startMatch(data),
    tick = replayStepper(s, data);
  for (let t = 1; t <= 83; t++) tick(t === 1 ? 66 : 0, 0);
  setForecastAction(s, data, 0, 330);
  s.players[0].collisionType = 2;
  const masks = compare(s);
  assert.equal(masks.delayMask[38], 0b011000);
  assert.equal(masks.plans[38]?.[0], undefined);
  const executor = createYoumuMacroExecutor({ side: 0, data, v5: true, plannerMode: 'static' });
  assert.throws(() => executor.startMacro(s, 38, 2, masks.plans), /Missing static/);
  executor.startMacro(s, 38, 4, masks.plans);
  for (let i = 0; i < 20; i++) tick(executor.nextWord(s), 0);
  assert.equal(persistentMyon(s, 0)?.sequenceId, 5);
});

function neutralBusy(s: BattleState) {
  const branch = copy(s),
    tick = replayStepper(branch, data);
  let ticks = 0;
  while (ticks < 600 && persistentMyon(branch, 0)?.sequenceId) {
    tick(0, 0);
    ticks++;
  }
  return ticks;
}

test('travelling Myon, deceleration and the two clone spells agree with independent neutral walks', () => {
  for (const [action, words, sequence] of [
    [0, [72], 3],
    [0, [2, 0, 34], 8],
    [0, [2, 0, 66], 8],
    [0, [66], 5],
    [602, [], 6],
    [605, [], 6],
  ] as const) {
    const s = startMatch(data),
      tick = replayStepper(s, data);
    tick(0, 0);
    if (action) setForecastAction(s, data, 0, action);
    for (let i = 0; i < 80 && persistentMyon(s, 0)?.sequenceId !== sequence; i++)
      tick(words[i] ?? 0, 0);
    assert.equal(persistentMyon(s, 0)?.sequenceId, sequence);
    for (let t = 0; t <= (action ? 60 : 18); t++) {
      if (t === 0 || t === 7 || t === 18 || t === 60) {
        const actual = myonBusyFramesStatic(s, 0, data);
        assert.equal(actual, neutralBusy(s), JSON.stringify({ action, words, t }));
        assert.equal(actual, myonBusyFrames(s, 0, data));
      }
      tick(0, 0);
    }
    if (action) assert.equal(persistentMyon(s, 0)?.sequenceId, 7);
  }
});

test('ordinary Myon shots pause during an owner spell stop', () => {
  const s = startMatch(data),
    tick = replayStepper(s, data);
  tick(66, 0);
  for (let i = 0; i < 20; i++) tick(0, 0);
  setForecastAction(s, data, 0, 600);
  for (let i = 0; i < 15; i++) tick(0, 0);
  assert.equal(persistentMyon(s, 0)?.sequenceId, 5);
  assert.ok(extractBattleFacts(s, 0, data).youmu!.myon!.ownerStop > 0);
  assert.equal(myonBusyFramesStatic(s, 0, data), neutralBusy(s));
});

test('planned high jump survives shot release and guard expiry at the selected delay', () => {
  for (const [id, age, bucket] of [
    [560, 8, 0],
    [510, 8, 0],
    [151, 8, 3],
    [156, 21, 0],
  ]) {
    const s = startMatch(data),
      p = s.players[0],
      tick = replayStepper(s, data);
    if (id === 510) p.mem[1708] = 1;
    setForecastAction(s, data, 0, id);
    for (let t = 0; t < age; t++) tick(0, 0);
    const masks = planYoumuStaticFromState(s, 0, data);
    const reference = extractYoumuMacroMasks(s, 0, { data, v5: true });
    assert.equal(masks.delayMask[8], reference.delayMask[8]);
    const plan = masks.plans[8]?.[bucket];
    assert.ok(plan && !plan.hold);
    const executor = createYoumuMacroExecutor({ side: 0, plannerMode: 'static', v5: true, data });
    executor.startMacro(s, 8, DELAY_BUCKETS[bucket], masks.plans);
    for (let i = 0; i < plan.elapsed; i++) tick(executor.nextWord(s), 0);
    assert.ok(executor.needsDecision(s));
    assert.ok(executor.lastOutcome().committed);
    assert.equal(p.actionId, 208);
  }
});

test('an active opposing jab interrupts a locked air attack before card cycling', async () => {
  const matchup = await loadMatchData(5, 0);
  const s = startMatch(matchup, 5, 7, 14, 0),
    [p, q] = s.players,
    tick = replayStepper(s, matchup);
  q.positionX = p.positionX + 60;
  tick(0, 16);
  p.positionX -= 200;
  for (let i = 0; i < 7; i++) tick(0, 0);
  setForecastAction(s, matchup, 0, 306);
  p.positionY = 35;
  p.hand.cards = [
    { id: 12, cost: 1 },
    { id: 202, cost: 2 },
  ];
  assert.equal(planYoumuStaticFromState(s, 0, matchup).macroMask[52], 1);
  p.positionX = q.positionX - 60;
  assert.equal(planYoumuStaticFromState(s, 0, matchup).legalMacroCount, 1);
  tick(0, 0);
  assert.equal(p.actionId, 71);
});
