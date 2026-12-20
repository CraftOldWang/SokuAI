import { sequenceRing } from '../../macro/mechanics/youmu.ts';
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
  assert.equal(masks.delayMask[38], 0x0ff0);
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
    [151, 8, 7],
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

test('a hit interrupts a scheduled cancel after the policy has sampled its delay', async () => {
  const reimu = await loadMatchData(5, 0);
  for (const [id, age, bits, projectile] of [
    [560, 9, 7, false],
    [561, 14, 1, false],
    [510, 13, 8191, false],
    [560, 15, 511, false],
    [560, 13, 127, true],
  ] as const) {
    const match = projectile ? reimu : data;
    const s = startMatch(match, 5, 7, 14, projectile ? 0 : 5);
    const [p, q] = s.players;
    const tick = replayStepper(s, match);
    // The jab connects on its sixth update, Reimu's B on its 24th.
    const contact = projectile ? 23 : 5;
    for (let t = Math.max(age, contact); t > 0; t--) {
      if (t === age) setForecastAction(s, match, 0, id);
      if (t === contact) {
        q.positionX = p.positionX + (projectile ? 300 : 60);
        setForecastAction(s, match, 1, projectile ? 400 : 300);
      }
      tick(0, 0);
    }
    const forecast = extractYoumuMacroMasks(s, 0, { data: match, v5: true });
    const { plans, ...actual } = planYoumuStaticFromState(s, 0, match);
    assert.deepEqual(actual, forecast);
    assert.deepEqual([...actual.delayMask.slice(8, 11)], [bits, bits, bits]);
    const executor = createYoumuMacroExecutor({
      side: 0,
      data: match,
      v5: true,
      plannerMode: 'static',
    });
    executor.startMacro(s, 9, 0, plans);
    const word = executor.nextWord(s);
    assert.equal(word, 0);
    const hp = p.hp;
    tick(word, 0);
    assert.ok(p.hp < hp);
    assert.ok(executor.needsDecision(s));
    assert.equal(executor.lastOutcome().interruptReason, 'hitstun');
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

function atPose(
  id: number,
  sequence: number,
  pose: number,
  sub: number,
  age: number,
  y: number,
  card?: number,
) {
  const s = card ? startYoumuDeckMatch(data, 1) : startMatch(data);
  if (card) {
    const p = s.players[0];
    assert.ok(p.deck.includes(card));
    p.deck.unshift(...p.deck.splice(p.deck.indexOf(card), 1));
    assert.ok(drawCard(context(s, data, {}), p));
  }
  setForecastAction(s, data, 0, id);
  const seq = sequenceRing(data, id)![sequence];
  const frame = seq.poses[pose];
  Object.assign(s.players[0], {
    positionY: y,
    sequenceId: sequence,
    poseId: pose,
    framePoseId: pose,
    poseFrame: sub,
    currentFrame: age,
    sequenceLength: seq.poses.length,
    poseDuration: frame.duration,
    poseCancellable: frame.cancellable,
    poseHighJumpCancellable: frame.highJumpCancellable,
  });
  return s;
}

test('a one-frame WAIT samples through hitstop, including the first unfrozen decision', () => {
  const s = atPose(301, 0, 4, 0, 9, 0);
  s.players[0].hitstop = 9;
  s.players[0].collisionType = 1;
  const tick = replayStepper(s, data);
  const executors = (['forecast', 'static'] as const).map((plannerMode) =>
    createYoumuMacroExecutor({ side: 0, v5: true, data, plannerMode, basicHoldCadence: 1 }),
  );
  for (let frame = 0; frame < 9; frame++) {
    const masks = planYoumuStaticFromState(s, 0, data);
    for (const executor of executors) {
      assert.ok(executor.needsDecision(s));
      executor.startMacro(s, 0, 0, masks.plans);
      assert.equal(executor.nextWord(s), 0);
    }
    tick(0, 0);
  }
  assert.equal(s.players[0].hitstop, 0);
  for (const executor of executors) assert.ok(executor.needsDecision(s));
  assert.equal(executors[1].lastOutcome().elapsedFrames, 1);
  assert.ok(executors[1].lastOutcome().committed);
});

test('a guard hold started with an open air attack waits for its normal cadence', () => {
  const s = atPose(220, 2, 3, 3, 13, 350);
  const tick = replayStepper(s, data);
  const masks = planYoumuStaticFromState(s, 0, data);
  assert.ok(masks.macroMask[28]);
  const executors = (['forecast', 'static'] as const).map((plannerMode) =>
    createYoumuMacroExecutor({ side: 0, v5: true, data, plannerMode, basicHoldCadence: 4 }),
  );
  for (const executor of executors) executor.startMacro(s, 2, 0, masks.plans);
  for (let i = 0; i < 4; i++) {
    for (const e of executors) {
      assert.equal(e.needsDecision(s), false);
      assert.equal(e.nextWord(s), 4);
    }
    tick(4, 0);
  }
  for (const e of executors) assert.ok(e.needsDecision(s));
});

test('air shot exit and high jump sequence transitions match one-tick input receipts', () => {
  const s = atPose(415, 2, 7, 3, 31, 28);
  Object.assign(s.players[0], { speedY: -14.65, gravityY: 0.6 });
  const masks = compare(s);
  assert.equal(masks.legalMacroCount, 18);
  const jump = atPose(208, 2, 6, 3, 22, 358.75);
  Object.assign(jump.players[0], { speedY: -2.5, gravityY: 0.75 });
  assert.equal(compare(jump).macroMask[8], 0);
  const air = atPose(309, 0, 9, 3, 39, 180);
  assert.ok(compare(air).macroMask[33]);
});

test('releasing forward on the dash loop boundary permits attacks after braking', () => {
  const s = atPose(200, 1, 7, 1, 15, 0);
  s.players[0].mem[2000] = 16;
  const masks = compare(s);
  for (const m of [28, 29, 30, 34, 35, 37, 38]) assert.ok(masks.macroMask[m]);
  for (const m of [31, 32, 36, 39]) assert.equal(masks.macroMask[m], 0);
});

test('a scheduled dash attack aborts if its dash prefix did not enter action 200', () => {
  const s = startMatch(data);
  const plans = planYoumuStaticFromState(s, 0, data).plans;
  const executor = createYoumuMacroExecutor({ side: 0, v5: true, data, plannerMode: 'static' });
  executor.startMacro(s, 40, 0, plans);
  assert.equal(executor.nextWord(s), 136);
  replayStepper(s, data)(0, 0);
  assert.equal(executor.nextWord(s), 0);
  assert.ok(executor.needsDecision(s));
  assert.equal(executor.lastOutcome().interruptReason, 'dash-not-entered');
  assert.equal(executor.lastOutcome().committed, false);
});

test('an air shot landing changes its cancel pose before the card dispatcher runs', () => {
  // Anchor / Sakuya 9201, frame 1962. The incoming PAT pose is cancellable
  // immediately. Waiting for pose 5 would also expose later delay buckets.
  const s = atPose(404, 0, 2, 3, 9, 0, 108);
  const p = s.players[0];
  Object.assign(p, { speedY: -23.5, collisionType: 1, spirit: 284 });
  const forecast = extractYoumuMacroMasks(s, 0, { data, v5: true });
  const actual = planYoumuStaticFromState(s, 0, data);
  assert.equal(forecast.delayMask[51], 1);
  assert.equal(actual.delayMask[51], 1);
  const plan = actual.plans[51]?.[0];
  assert.ok(plan && !plan.hold);
  replayStepper(s, data)(plan.words[0], 0);
  assert.equal(p.actionId, plan.expected);
});

test('the final grounded recovery tick can install the top skill after a neutral delay', () => {
  const s = atPose(404, 1, 0, 5, 5, 0, 101);
  const p = s.players[0];
  p.prevWord = 8;
  p.collisionType = 1;
  const reference = extractYoumuMacroMasks(s, 0, { data, v5: true });
  const actual = planYoumuStaticFromState(s, 0, data);
  assert.equal(reference.delayMask[54], 1 << 14);
  assert.equal(actual.delayMask[54], 1 << 14);
  const plan = actual.plans[54]?.[14];
  assert.ok(plan && !plan.hold);
  assert.deepEqual(plan.words, [514]);
  const executor = createYoumuMacroExecutor({ side: 0, data, v5: true, plannerMode: 'static' });
  executor.startMacro(s, 54, 14, actual.plans);
  const tick = replayStepper(s, data);
  for (let i = 0; i < 15; i++) tick(executor.nextWord(s), 0);
  assert.ok(executor.needsDecision(s));
  assert.equal(p.actionId, 690);
  assert.equal(executor.lastOutcome().committed, true);
});

test('a delayed input revalidates spirit and closes the window before consuming its button', () => {
  const s = startMatch(data);
  setForecastAction(s, data, 0, 330);
  const p = s.players[0];
  p.collisionType = 2;
  const masks = planYoumuStaticFromState(s, 0, data);
  const plan = masks.plans[38]?.[4];
  assert.ok(plan && !plan.hold);
  const executor = createYoumuMacroExecutor({ side: 0, data, v5: true, plannerMode: 'static' });
  executor.startMacro(s, 38, 4, masks.plans);
  const tick = replayStepper(s, data);
  for (let i = 0; i < plan.elapsed - 1; i++) tick(executor.nextWord(s), 0);
  p.spirit = 0;
  assert.equal(executor.nextWord(s), 0);
  assert.equal(executor.lastOutcome().interruptReason, 'window-closed');
  assert.equal(executor.lastOutcome().committed, false);
});

test('Reimu 610 keeps resetting guard through the spell lock and into recovery', async () => {
  const match = await loadMatchData(5, 0);
  const s = startMatch(match, 5, 7, 14, 0);
  const [p, q] = s.players;
  q.positionX = p.positionX + 296;
  setForecastAction(s, match, 1, 610);
  const tick = replayStepper(s, match);
  for (let i = 0; i < 100 && !(q.sequenceId === 1 && p.hitstop); i++) tick(4, 0);
  assert.equal(p.actionId, 152);
  assert.equal(q.actionId, 610);
  assert.equal(q.currentFrame, 10);
  const actual = planYoumuStaticFromState(s, 0, match);
  const reference = extractYoumuMacroMasks(s, 0, { data: match, v5: true });
  assert.equal(actual.delayMask[21], 65534);
  assert.equal(reference.delayMask[21], actual.delayMask[21]);
  const plan = actual.plans[21]?.[1];
  assert.ok(plan && !plan.hold);
  assert.equal(plan.wait, 136);
  for (let i = 0; i < plan.wait; i++) tick(plan.waitWord!, 0);
  for (const w of plan.words) tick(w, 0);
  assert.equal(p.actionId, 220);
});

test('air dash scheduling accounts for the descent after a rising shot', () => {
  const s = atPose(404, 0, 2, 1, 7, 168);
  Object.assign(s.players[0], { speedY: 1.6, gravityY: 0.8, collisionType: 1 });
  const actual = planYoumuStaticFromState(s, 0, data);
  assert.equal(actual.macroMask[11], 0);
  const later = atPose(404, 0, 2, 1, 7, 400);
  Object.assign(later.players[0], { speedY: 1.6, gravityY: 0.8, collisionType: 1 });
  assert.ok(planYoumuStaticFromState(later, 0, data).macroMask[11]);
});

test('an air dash sequence reset can acknowledge the current dash with both air moves spent', () => {
  // U400 vs Sakuya 4201, frame 380.
  const s = atPose(202, 0, 1, 4, 9, 196.75);
  Object.assign(s.players[0], { airDashCount: 2, speedY: 3, gravityY: 0.5, collisionType: 1 });
  const forecast = extractYoumuMacroMasks(s, 0, { data, v5: true });
  const actual = planYoumuStaticFromState(s, 0, data);
  assert.equal(forecast.delayMask[11], 1);
  assert.equal(actual.delayMask[11], 1);
  const plan = actual.plans[11]?.[0];
  assert.ok(plan && !plan.hold);
  replayStepper(s, data)(plan.words[0], 0);
  assert.equal(s.players[0].actionId, 202);
  assert.equal(s.players[0].sequenceId, 1);
});

test('the j.8A rising impulse prevents the apparent delayed upgrade on landing', () => {
  const s = atPose(309, 0, 1, 2, 5, 160.2, 108);
  Object.assign(s.players[0], { speedY: -6.5, gravityY: 0.8 });
  const reference = extractYoumuMacroMasks(s, 0, { data, v5: true });
  const actual = planYoumuStaticFromState(s, 0, data);
  assert.equal(reference.delayMask[54], 0);
  assert.equal(actual.delayMask[54], 0);
});

test('2A landing after contact skips pose zero and the shot charge transition retains its lock', () => {
  for (const [id, seq, pose, sub, age, m] of [
    [308, 1, 0, 1, 5, 30],
    [411, 0, 5, 3, 23, 8],
  ]) {
    const s = atPose(id, seq, pose, sub, age, 0);
    Object.assign(s.players[0], { speedY: id === 308 ? -40 : 0, collisionType: 1 });
    const forecast = extractYoumuMacroMasks(s, 0, { data, v5: true });
    const actual = planYoumuStaticFromState(s, 0, data);
    assert.equal(forecast.delayMask[m], 0);
    assert.equal(actual.delayMask[m], 0);
  }
});

test('a shot landing keeps only the bucket that can jump on recovery exit', () => {
  const s = atPose(404, 0, 5, 2, 18, 0);
  const p = s.players[0];
  Object.assign(p, { speedY: -10, collisionType: 1 });
  const masks = planYoumuStaticFromState(s, 0, data);
  assert.equal(masks.delayMask[8], 1 << 8);
  const plan = masks.plans[8]?.[8];
  assert.ok(plan && !plan.hold);
  assert.equal(plan.wait, 20);
  const executor = createYoumuMacroExecutor({ data, side: 0, v5: true, plannerMode: 'static' });
  executor.startMacro(s, 8, 8, masks.plans);
  const tick = replayStepper(s, data);
  for (let frame = 0; frame < 20; frame++) {
    assert.equal(executor.nextWord(s), 0);
    tick(0, 0);
    assert.equal(p.actionId, 404);
  }
  tick(executor.nextWord(s), 0);
  assert.ok(executor.needsDecision(s));
  assert.ok(executor.lastOutcome().committed);
  assert.equal(p.actionId, 208);
});

test('a buffered backdash beats normals on recovery but still allows a high jump', () => {
  for (const buffered of [false, true]) {
    const s = startMatch(data);
    const p = s.players[0];
    setForecastAction(s, data, 0, 201);
    const tick = replayStepper(s, data);
    for (let i = 0; i < 28; i++) tick(buffered && (i === 22 || i === 24) ? 4 : 0, 0);
    assert.equal(p.inputData.movementCombination, buffered ? 2 : 0);
    const masks = compare(s);
    assert.equal(masks.delayMask[34], Number(!buffered));
    assert.equal(masks.plans[9]?.[0]?.expected, 209);
    tick(32, 0);
    assert.equal(p.actionId, buffered ? 201 : 400);
    assert.equal(p.currentFrame, 0);
  }
});

test('multi-tick WAIT has identical static and forecast receipts through freezes and interrupts', () => {
  for (const event of ['none', 'guard', 'cancel', 'turn', 'landing', 'hit']) {
    const state = event === 'cancel' ? atPose(301, 0, 4, 0, 9, 0) : startMatch(data);
    const p = state.players[0];
    p.hitstop = 3;
    if (event === 'cancel') p.poseCancellable = false;
    const { plans } = planYoumuStaticFromState(state, 0, data);
    const pair = (['forecast', 'static'] as const).map((plannerMode) =>
      createYoumuMacroExecutor({ side: 0, data, v5: true, plannerMode, basicHoldCadence: 4 }),
    );
    for (const e of pair) e.startMacro(state, 0, 0, plans);
    const end = event === 'none' ? 7 : 2;
    for (let i = 1; i <= end; i++) {
      for (const e of pair) {
        assert.equal(e.needsDecision(state), false);
        assert.equal(e.nextWord(state), 0);
      }
      state.frame++;
      p.hitstop = Math.max(0, p.hitstop - 1);
      if (i === 2) {
        if (event === 'guard') Object.assign(p, { actionId: 150, hitstop: 5 });
        if (event === 'cancel') p.poseCancellable = true;
        if (event === 'turn') p.direction = -1;
        if (event === 'landing') p.actionId = 10;
        if (event === 'hit') p.actionId = 50;
      }
      for (const e of pair) assert.equal(e.needsDecision(state), i === end, event);
      assert.deepEqual(pair[0].status(), pair[1].status());
    }
  }
});
