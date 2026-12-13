import assert from 'node:assert/strict';
import test from 'node:test';
import { ACTION_ID, INPUT_BITS } from '../../battle/constants/index.ts';
import { advance, loadMatchData, startMatch } from '../../battle/engine.ts';
import { HitLandedEvents } from '../../battle/events.ts';
import { isAirTechAvailable } from '../../battle/queries/index.ts';
import { timeStop, writePlayerI16 } from '../../battle/queries/replay.ts';
import {
  attributedStarterAction,
  COMBO_BUCKETS,
  ComboObserver,
  comboBucket,
} from '../../ml/eval/coach/combo-opportunities.ts';
import {
  addComboOpportunities,
  compareComboBuckets,
  summarizeComboBuckets,
  type ComboBucketTotals,
} from '../../ml/eval/coach/combo-statistics.ts';

const normalHit = { kind: 'hit_landed', attacker: 0, isCounter: false, damage: 250 } as const;
const contact = {
  starterActionId: 330,
  defenderX: 640,
  defenderY: 0,
  frame: 100,
  hits: 1,
  limit: 0,
};
const light = 'light|midscreen|ground|normal';
const air = 'air|corner|air|ch';
const dash = 'dash|near_corner|ground|normal';

function summarize(...observers: ComboObserver[]) {
  const totals: ComboBucketTotals = {};
  for (const observer of observers) addComboOpportunities(totals, observer.opportunities);
  return summarizeComboBuckets(totals);
}

test('all 60 combinations are emitted with exact action, distance and height boundaries', async () => {
  assert.equal(COMBO_BUCKETS.length, 60);
  assert.equal(new Set(COMBO_BUCKETS).size, 60);
  assert.deepEqual(Object.values(summarize()), Array(60).fill(null));
  for (const id of [330, 303, 300, 301, 311]) assert.equal(comboBucket(id, 640, 0, false), light);
  for (const id of [306, 307, 308, 309]) assert.equal(comboBucket(id, 200, 1, true), air);
  for (const id of [305, 408, 418]) assert.equal(comboBucket(id, 201, 0, false), dash);
  assert.equal(comboBucket(521, 1080, 0, true), 'dp623c|corner|ground|ch');
  assert.equal(comboBucket(412, 920, 1, false), 'projectile_other|near_corner|air|normal');
  assert.equal(comboBucket(412, 919, 1, false), 'projectile_other|midscreen|air|normal');

  const data = await loadMatchData(5, 5);
  const state = startMatch(data);
  state.players[0].positionX = 600;
  state.players[1].positionX = 640;
  const next = advance(state, INPUT_BITS.LEFT | INPUT_BITS.DOWN | INPUT_BITS.A, 0, data);
  assert.equal(next.players[0].actionId, 303, 'Youmu 1A uses the crouching light action');
  assert.equal(comboBucket(next.players[0].actionId, 640, 0, false), light);
});

test('starter attribution keeps pre-hit height, native counter flags and projectile origins', () => {
  const hits = new HitLandedEvents();
  const observer = new ComboObserver();
  hits.observe({ kind: 'counterHit', side: 0, amount: 1 });
  const simultaneous = hits.observe({ kind: 'comboHit', side: 1, amount: 90 });
  assert.equal(simultaneous?.isCounter, false);
  const starter = hits.observe({ kind: 'comboHit', side: 0, amount: 300 });
  assert.equal(starter?.isCounter, true);
  const id = attributedStarterAction(801, 17, 412, 330);
  assert.equal(id, 412, 'A delayed projectile keeps its cast even after a later player move');
  assert.equal(attributedStarterAction(70, undefined, undefined, 330), 330);
  assert.equal(attributedStarterAction(305, undefined, undefined, 330), 305);
  assert.equal(attributedStarterAction(804, 20, undefined, 330), 804);
  observer.hit(starter!, { ...contact, starterActionId: id, defenderX: 201, defenderY: 23.75 });
  const followUp = hits.observe({ kind: 'comboHit', side: 0, amount: 200 });
  assert.equal(followUp?.isCounter, false);
  observer.hit(followUp!, { ...contact, starterActionId: 521, frame: 110, limit: 50 });
  observer.frame(98, 60, 9500);
  observer.action(98, 197);
  observer.finish();
  assert.deepEqual(observer.opportunities, [
    {
      bucket: 'projectile_other|near_corner|air|ch',
      starterActionId: 412,
      defenderY: 23.75,
      startFrame: 100,
      hits: 2,
      damage: 500,
      maxLimit: 60,
      observedKnockdown: true,
      legalAirTechFrames: 0,
      ko: false,
      censored: false,
    },
  ]);
  observer.hit(normalHit, contact);
  observer.hit({ ...normalHit, isCounter: true }, { ...contact, frame: 102 });
  observer.frame(0, 0, 9500);
  observer.finish();
  assert.equal(
    observer.opportunities[1].bucket,
    light,
    'A later counter cannot relabel the starter',
  );
});

test('4A to 623C, forced one-hit knockdown, missed tech, Limit and KO have independent outcomes', () => {
  const forced = new ComboObserver();
  forced.hit(normalHit, contact);
  forced.hit(normalHit, { ...contact, starterActionId: 521, frame: 108, limit: 45 });
  forced.action(ACTION_ID.HIT_DIRECT_KNOCKDOWN, ACTION_ID.KNOCKDOWN_FALL);
  forced.action(ACTION_ID.KNOCKDOWN_GROUND, ACTION_ID.WAKEUP_NEUTRAL);
  forced.finish();
  const route = summarize(forced)[light]!;
  assert.equal(route.dropRate, 0);
  assert.equal(route.forcedKnockdownRate, 1);
  assert.equal(route.limit100Rate, 0);
  assert.equal(route.meanHits, 2);

  const single = new ComboObserver();
  single.hit(normalHit, contact);
  single.frame(ACTION_ID.KNOCKDOWN_GROUND, 25, 9500);
  single.action(ACTION_ID.KNOCKDOWN_GROUND, ACTION_ID.WAKEUP_NEUTRAL);
  single.finish();
  assert.equal(summarize(single)[light]?.oneHitRate, 1);
  assert.equal(summarize(single)[light]?.dropRate, 0);

  const missedTech = new ComboObserver();
  missedTech.hit(normalHit, contact);
  missedTech.airTechAvailable(115);
  missedTech.airTechAvailable(115);
  missedTech.frame(ACTION_ID.KNOCKDOWN_FALL, 30, 9300);
  missedTech.frame(ACTION_ID.WAKEUP_FORWARD, 0, 9300);
  missedTech.finish();
  assert.equal(missedTech.opportunities[0].legalAirTechFrames, 1);
  assert.equal(summarize(missedTech)[light]?.forcedKnockdownRate, 0);
  assert.equal(summarize(missedTech)[light]?.observedKnockdownRate, 1);
  assert.equal(summarize(missedTech)[light]?.dropRate, 1);

  const limit = new ComboObserver();
  limit.hit(normalHit, { ...contact, limit: 100 });
  limit.frame(ACTION_ID.STAND, 0, 9400);
  limit.finish();
  assert.equal(summarize(limit)[light]?.limit100Rate, 1);
  assert.equal(summarize(limit)[light]?.dropRate, 0);

  const ko = new ComboObserver();
  ko.hit(normalHit, contact);
  ko.action(ACTION_ID.HITSTUN_AIR_LIGHT, ACTION_ID.KO);
  assert.equal(ko.opportunities[0].ko, true);
  assert.equal(summarize(ko)[light]?.dropRate, 0);

  const cut = new ComboObserver();
  cut.hit(normalHit, contact);
  cut.finish(true);
  const censored = summarize(cut)[light];
  assert.equal(censored?.n, 0);
  assert.equal(censored?.censored, 1);
  assert.equal(censored?.dropRate, null);
  assert.equal(censored?.meanDamage, null);
  assert.deepEqual(summarize(forced, single, missedTech, limit, ko, cut)[light], {
    n: 5,
    censored: 1,
    limit100Rate: 0.2,
    forcedKnockdownRate: 0.4,
    observedKnockdownRate: 0.6,
    oneHitRate: 0.8,
    dropRate: 0.2,
    meanDamage: 300,
    meanHits: 1.2,
    rateIntervals95: summarize(forced, single, missedTech, limit, ko)[light]?.rateIntervals95,
  });
});

test('nonstunning contacts retain their engine combo and stop observing unrelated defender actions', () => {
  const observer = new ComboObserver();
  observer.hit(normalHit, { ...contact, starterActionId: 604 });
  observer.frame(ACTION_ID.STAND, 0, 9800);
  observer.airTechAvailable(105);
  observer.action(ACTION_ID.HIT_DIRECT_KNOCKDOWN, ACTION_ID.KNOCKDOWN_GROUND);
  observer.frame(ACTION_ID.KNOCKDOWN_GROUND, 100, 9800);
  observer.hit(normalHit, { ...contact, starterActionId: 404, frame: 130 });
  observer.frame(ACTION_ID.STAND, 0, 9700);
  observer.finish(true);
  const [combo] = observer.opportunities;
  assert.equal(observer.opportunities.length, 1);
  assert.equal(combo.starterActionId, 604);
  assert.equal(combo.hits, 2);
  assert.equal(combo.observedKnockdown, false);
  assert.equal(combo.maxLimit, 0);
  assert.equal(combo.legalAirTechFrames, 0);
  assert.equal(combo.censored, false);
});

test('air tech availability uses the engine action, altitude, timers, limit and pose', async () => {
  const data = await loadMatchData(5, 5);
  const state = startMatch(data);
  const [opponent, defender] = state.players;
  Object.assign(defender, {
    actionId: ACTION_ID.HITSTUN_AIR_MEDIUM,
    positionY: 100,
    sequenceId: 0,
    poseId: 0,
    framePoseId: null,
    hitstop: 0,
    untech: 0,
    realLimit: 99,
  });
  const ctx = { state, data };
  assert.equal(isAirTechAvailable(ctx, defender), true);
  for (const [field, value] of [
    ['actionId', ACTION_ID.GUARD_AIR],
    ['positionY', 0],
    ['hitstop', 1],
    ['untech', 1],
    ['realLimit', 100],
    ['hp', 0],
  ] as const) {
    const old = defender[field];
    defender[field] = value;
    assert.equal(isAirTechAvailable(ctx, defender), false, field);
    defender[field] = old;
  }
  writePlayerI16(opponent, timeStop, 1);
  assert.equal(isAirTechAvailable(ctx, defender), false);
  writePlayerI16(opponent, timeStop, 0);
  writePlayerI16(defender, timeStop, 1);
  assert.equal(isAirTechAvailable(ctx, defender), true);
  const poseBlocksAirTech = {
    ...data,
    actionSequences: (character: number, action: number) => {
      const group = data.actionSequences(character, action);
      assert.equal(group.kind, 'ok');
      return {
        ...group,
        sequences: group.sequences.map((sequence) => ({
          ...sequence,
          poses: sequence.poses.map((pose) => ({
            ...pose,
            flags: { ...pose.flags, value: pose.flags.value | 0x100000 },
          })),
        })),
      };
    },
  };
  assert.equal(isAirTechAvailable({ state, data: poseBlocksAirTech }, defender), false);
});

test('AI differences use human bucket weights, show sparse samples and leave empty rates null', () => {
  function add(observer: ComboObserver, id: number, x: number, damage: number, n: number) {
    for (let i = 0; i < n; i++) {
      observer.hit({ ...normalHit, damage }, { ...contact, starterActionId: id, defenderX: x });
      observer.finish();
    }
  }
  const ai = new ComboObserver(),
    human = new ComboObserver();
  add(ai, 330, 640, 200, 8);
  add(ai, 305, 300, 50, 1);
  add(human, 330, 640, 100, 1);
  add(human, 305, 300, 100, 3);
  add(human, 521, 640, 200, 4);
  const diff = compareComboBuckets(summarize(ai), summarize(human));
  assert.equal(diff.buckets[light]?.ai?.n, 8);
  assert.equal(diff.buckets[light]?.human?.n, 1);
  assert.equal(diff.buckets[light]?.delta?.meanDamage, 100);
  assert.equal(diff.buckets[dash]?.delta?.meanDamage, -50);
  assert.equal(diff.buckets[air], null);
  assert.equal(diff.buckets['dp623c|midscreen|ground|normal']?.delta, null);
  assert.ok((diff.buckets[light]?.human?.rateIntervals95?.dropRate[0] ?? 0) < 0.25);
  assert.equal(diff.buckets[light]?.human?.rateIntervals95?.dropRate[1], 1);
  assert.equal(diff.composite.ai.meanDamage, 87.5);
  assert.equal(diff.composite.human.meanDamage, 100);
  assert.equal(diff.composite.delta.meanDamage, -12.5);
  assert.deepEqual(diff.coverage, {
    aiBuckets: 2,
    humanBuckets: 3,
    sharedBuckets: 2,
    totalBuckets: 60,
    aiN: 9,
    humanN: 8,
    sharedHumanN: 4,
    aiCensored: 0,
    humanCensored: 0,
    humanWeightCovered: 0.5,
  });
});
