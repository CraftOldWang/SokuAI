import assert from 'node:assert/strict';
import test from 'node:test';
import { WEATHER_ID } from '../../battle/constants/common.ts';
import { moveSequences } from '../../battle/queries/index.ts';
import type { BattleState } from '../../battle/types.ts';
import { copy, loadMatchData, replayStepper, startMatch } from '../../battle/engine.ts';
import { setForecastAction } from '../../battle/forecast/index.ts';
import { createLazyPlanSession, extractMacroMasks, plansFor } from '../../macro/planner/generic.ts';
import { extractBattleFacts } from '../../macro/planner/static/facts.ts';
import { buildMoveTable } from '../../macro/planner/static/move-table.ts';
import { buildTimeline, HORIZON } from '../../macro/planner/static/timeline.ts';
import { genericStaticMask, planGenericStatic } from '../../macro/planner/static/generic.ts';
import { createGenericMacroExecutor } from '../../macro/executor/generic.ts';
import { DELAY_BUCKETS } from '../../macro/vocabulary.ts';

const rivals = Array.from({ length: 20 }, (_, id) => id);
const data = await loadMatchData(rivals);

test('facts retain only values and allow a round trip through a live adapter', () => {
  const state = startMatch(data, 5, 8, 14, 2),
    p = state.players[1];
  p.hand.cards = [
    { id: 100, cost: 1 },
    { id: 201, cost: 3 },
  ];
  p.mem[1704] = 2;
  p.hitstop = 5;
  p.inputData.commandInputBuffer.push(8);
  const facts = extractBattleFacts(state, 1, data);
  const snapshot = structuredClone(facts);
  assert.equal(facts.relativeX, state.players[0].positionX - p.positionX);
  assert.equal(facts.facing, -1);
  assert.equal(facts.card, 100);
  assert.equal(facts.handSize, 2);
  assert.equal(facts.skills[4], 2);
  assert.equal(facts.history.at(-1), 8);
  p.mem[1704] = 0;
  p.hand.cards.shift();
  p.inputData.commandInputBuffer.fill(0);
  assert.deepEqual(facts, snapshot);
  const timeline = buildTimeline(snapshot, data);
  assert.deepEqual(buildTimeline(JSON.parse(JSON.stringify(facts)), data), timeline);
  assert.equal(timeline.freeze, 5);
  assert.equal(planGenericStatic(snapshot, buildMoveTable(data, 2), timeline).macroMask[52], 0);
  assert.throws(() => planGenericStatic(facts, buildMoveTable(data, 0), timeline), /mismatch/);
});

for (const id of rivals)
  test('ground and air legal sets and inputs match the forecast for rival ' + id, () => {
    for (const side of [0, 1] as const)
      for (const air of [false, true]) {
        const state = startMatch(data, side ? 5 : id, 7, 14, side ? id : 5);
        if (air) {
          state.players[side].positionY = 200;
          setForecastAction(state, data, side, 9);
        }
        const result = genericStaticMask(state, side, data);
        const forecast = extractMacroMasks(state, side, { data });
        const expected = plansFor(state, side, { data });
        assert.deepEqual(result.macroMask, forecast.macroMask);
        assert.deepEqual(result.delayMask, forecast.delayMask);
        assert.equal(result.isCancelContext, forecast.isCancelContext);
        assert.equal(result.legalMacroCount, forecast.legalMacroCount);
        for (let m = 0; m < result.plans.length; m++) {
          const plan = result.plans[m]?.[0],
            ref = expected.rows[m]?.[0];
          assert.equal(plan?.expected, ref?.expected, 'macro ' + m);
          if (plan && !plan.hold && ref && !ref.hold) assert.deepEqual(plan.words, ref.words);
        }
      }
  });

test('skill changes reuse PAT metadata while the hand and card lock change eligibility', () => {
  const state = startMatch(data, 0, 7, 14, 5);
  const p = state.players[0];
  const table = buildMoveTable(data, 0);
  assert.equal(genericStaticMask(state, 0, data).plans[43]?.[0]?.expected, 500);
  p.mem[1704] = 1;
  p.hand.cards = [
    { id: 104, cost: 1 },
    { id: 200, cost: 2 },
  ];
  const changed = genericStaticMask(state, 0, data);
  assert.equal(buildMoveTable(data, 0), table);
  assert.equal(changed.plans[43]?.[0]?.expected, 505);
  assert.equal(changed.plans[51]?.[0]?.expected, 505);
  assert.equal(changed.plans[54]?.[0]?.expected, 690);
  assert.equal(changed.macroMask[52], 1);
  p.mem[2102] = 1;
  const locked = genericStaticMask(state, 0, data);
  for (const m of [51, 52, 54]) assert.equal(locked.macroMask[m], 0);
  assert.equal(locked.plans[43]?.[0]?.expected, 505);
});

test('PAT window bounds delays and the executor waits through a new hitstop', () => {
  const state = startMatch(data, 2, 7, 14, 5);
  const p = state.players[0];
  setForecastAction(state, data, 0, 300);
  p.collisionType = 1;
  p.poseId = 3;
  p.poseFrame = 0;
  p.poseCancellable = true;
  const facts = extractBattleFacts(state, 0, data);
  const timeline = buildTimeline(facts, data);
  assert.equal(timeline.ticks.length, HORIZON);
  const masks = planGenericStatic(facts, buildMoveTable(data, 2), timeline);
  assert.ok(masks.isCancelContext);
  const plan = masks.plans[34]?.[1];
  assert.ok(plan && !plan.hold);
  const executor = createGenericMacroExecutor({ data, side: 0, plannerMode: 'static' });
  executor.startMacro(state, 34, DELAY_BUCKETS[1], masks.plans);
  assert.equal(executor.nextWord(state), 0);
  for (let stop = 2; stop > 0; stop--) {
    state.frame++;
    p.hitstop = stop;
    assert.equal(executor.nextWord(state), 0);
  }
  state.frame++;
  p.hitstop = 0;
  assert.equal(executor.nextWord(state), 32);
});

test('real stance change, exhausted dash count and low spirit constrain the air mask', () => {
  const state = startMatch(data, 13, 7, 14, 5),
    p = state.players[0];
  const step = replayStepper(state, data);
  step(1, 0);
  for (let i = 0; i < 18; i++) step(0, 0);
  assert.ok(p.positionY > 100);
  p.airDashCount = 2;
  p.spirit = 0;
  const facts = extractBattleFacts(state, 0, data);
  const masks = genericStaticMask(state, 0, data);
  assert.equal(facts.grounded, false);
  assert.equal(masks.macroMask[28], 1);
  assert.equal(masks.macroMask.slice(11, 21).some(Boolean), false);
  assert.equal(masks.macroMask.slice(34, 51).some(Boolean), false);
  assert.deepEqual(masks.macroMask, extractMacroMasks(state, 0, { data }).macroMask);
});

test('charge and flight release independently of basic movement cadence', () => {
  for (const holdCadence of [1, 4])
    for (const m of [0, 13, 53]) {
      const state = startMatch(data, 13, 7, 14, 5);
      const executor = createGenericMacroExecutor({
        data,
        side: 0,
        plannerMode: 'static',
        holdCadence,
        basicHoldCadence: 4,
      });
      const plans = [...genericStaticMask(state, 0, data).plans];
      plans[m] = [{ hold: true }];
      executor.startMacro(state, m, 0, plans);
      const expected = m === 0 ? 4 : holdCadence;
      for (let t = 1; t <= expected; t++) {
        executor.nextWord(state);
        state.frame++;
        assert.equal(executor.needsDecision(state), t === expected);
      }
    }
});

test('generic guard masks follow air dash poses and attack recovery for all characters', async (t) => {
  const incoming = [300, 306].map((id) => {
    const seed = startMatch(data, 5, 7, 14, 5);
    seed.players[1].positionY = id === 306 ? 400 : 0;
    setForecastAction(seed, data, 1, id);
    const tick = replayStepper(seed, data);
    for (let i = 0; i < 5; i++) tick(0, 0);
    return seed.players[1];
  });
  let checks = 0,
    fp = 0,
    fn = 0;
  function check(state: BattleState, label: string, air: boolean) {
    const p = state.players[0];
    const masks = genericStaticMask(state, 0, data);
    using forecast = createLazyPlanSession(state, 0, { data, charId: p.characterId });
    for (const [m, w] of [
      [2, 4],
      [4, 6],
    ]) {
      const a = copy(state);
      a.players[1] = structuredClone(incoming[Number(air)]);
      a.players[1].positionX = p.positionX + 60;
      a.players[1].positionY = p.positionY;
      replayStepper(a, data)(w, 0);
      const result = a.players[0].actionId;
      const allowed = result >= 150 && result <= 166;
      for (const actual of [!!masks.macroMask[m], !!forecast.planSingleMacro(m)]) {
        checks++;
        if (allowed !== actual) {
          if (actual) fp++;
          else fn++;
          assert.fail(
            [
              p.characterId,
              label,
              p.actionId,
              p.sequenceId,
              p.poseId,
              p.poseFrame,
              m,
              result,
              actual,
            ].join(' '),
          );
        }
      }
    }
  }
  for (const c of rivals)
    for (const id of [202, 203, 300, 305]) {
      const s = startMatch(data, c, 7, 14, 5),
        p = s.players[0];
      const air = id < 300;
      p.positionX = 400;
      s.players[1].positionX = 1160;
      p.positionY = air ? 400 : 0;
      setForecastAction(s, data, 0, id);
      const tick = replayStepper(s, data);
      for (let i = 0; p.actionId === id && i < 100; i++) {
        if (air || (p.poseId + 1 === p.sequenceLength && p.poseFrame + 2 >= p.poseDuration)) {
          check(s, String(i), air);
          if ((!air && p.poseFrame + 1 === p.poseDuration) || (air && i === 35)) {
            const storm = copy(s);
            storm.players[0].mem[1324] =
              storm.weather.active =
              storm.weather.displayed =
                WEATHER_ID.TYPHOON;
            storm.weather.timer = 500;
            check(storm, 'storm', air);
          }
        }
        tick(0, 0);
      }
    }
  t.diagnostic(JSON.stringify({ checks, fp, fn }));
  assert.deepEqual([fp, fn], [0, 0]);
});

test('generic guard at PAT sequence ends agrees with idle and fall dispatch', (t) => {
  let checks = 0;
  for (const c of rivals)
    for (const id of [
      300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 320, 321, 322, 323, 330, 400, 401,
      402, 410, 411, 412,
    ]) {
      if (!moveSequences(data, c, id)?.length) continue;
      const s = startMatch(data, c, 7, 14, 5),
        p = s.players[0],
        tick = replayStepper(s, data);
      p.positionY = id >= 306 && id <= 309 ? 400 : 0;
      p.positionX = 200;
      s.players[1].positionX = 1200;
      setForecastAction(s, data, 0, id);
      for (let i = 0; i < 110 && p.actionId === id; i++) {
        if (p.poseId + 1 !== p.sequenceLength || p.poseFrame + 1 < p.poseDuration) {
          tick(0, 0);
          continue;
        }
        const label = [c, id, p.sequenceId, i].join('/');
        const masks = genericStaticMask(s, 0, data);
        using forecast = createLazyPlanSession(s, 0, { data, charId: c });
        const guards = [
          masks.macroMask[2],
          masks.macroMask[4],
          Number(forecast.planSingleMacro(2)),
          Number(forecast.planSingleMacro(4)),
        ];
        tick(0, 0);
        const free = Number(p.actionId <= 5 || p.actionId === 9);
        assert.deepEqual(guards, [free, free, free, free], label + ' -> ' + p.actionId);
        checks += 4;
      }
    }
  t.diagnostic(String(checks) + ' recovery checks');
});
