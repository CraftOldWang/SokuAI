import assert from 'node:assert/strict';
import test from 'node:test';
import { BufferedMetrics, NoopMetricSink } from '../../metrics/index.ts';
import {
  ACTION_ID,
  CHARACTER_ID,
  DIRECTION,
  INPUT_BITS,
  MATCH_PHASE,
  SIDE,
  WEATHER_ID,
  YOUMU_ACTION_ID,
  YOUMU_OBJECT_ID,
  YOUMU_SKILL_ACTION,
  YOUMU_SPELL,
} from '../../battle/constants/index.ts';
import { advance, loadMatchData, startMatch } from '../../battle/engine.ts';
import { createHeadlessEnv } from '../../env/headless.ts';
import { extractBattleEvents } from '../../battle/events.ts';
import { ForecastSession, setForecastAction } from '../../battle/forecast/index.ts';
import { getInstrumentedEngine } from '../../battle/instrumentation.ts';
import * as query from '../../battle/queries/index.ts';
import { LocalSimulatorRuntime, type GameRuntime } from '../../battle/runtime.ts';
import {
  cloneBattleState,
  deserializeBattleState,
  serializeBattleState,
} from '../../battle/state.ts';
import { createBattleView } from '../../battle/view.ts';

const data = await loadMatchData([CHARACTER_ID.REIMU, CHARACTER_ID.YOUMU]);
const initial = startMatch(data);
const { A, B, C, LEFT, RIGHT, DOWN } = INPUT_BITS;

test('universal actions, Youmu commands and facing-relative words', () => {
  assert.equal(ACTION_ID.BORDER_ESCAPE_DOWN, 220);
  assert.equal(YOUMU_ACTION_ID.C_2, 412);
  assert.equal(YOUMU_SKILL_ACTION.M623.DEFAULT.C, 521);
  assert.equal(YOUMU_SPELL.LONG_CLONE.actionId, 605);
  assert.ok(query.isGuardAction(150) && query.isWrongGuardAction(166));
  assert.ok(!query.isGuardAction(167) && query.isGuardCrushAction(145));
  assert.ok(query.isHitstunAction(50) && query.isKnockdownAction(98));
  assert.equal(query.getTechDirection(198), 'back');
  assert.equal(query.getTechDirection(199), 'neutral');
  assert.equal(query.toEgoWord(LEFT | B, DIRECTION.LEFT), RIGHT | B);
  for (const dir of [DIRECTION.LEFT, DIRECTION.RIGHT]) {
    for (let word = 0; word <= INPUT_BITS.MASK; word++) {
      assert.equal(query.fromEgoWord(query.toEgoWord(word, dir), dir), word);
    }
  }
});

test('combat queries read players, objects, collision data and move frames without mutation', () => {
  const state = cloneBattleState(initial);
  const player = state.players[0];
  const ctx = { state, data };
  assert.ok(query.isFighting(state) && query.getNextMatchPhase(state).takesWord);
  assert.ok(query.isOnGround(ctx, player));
  assert.equal(query.getPlayerWeather(player), WEATHER_ID.NONE);
  for (const read of [
    query.getTimeStopFrames,
    query.getMeleeInvulnerabilityFrames,
    query.getProjectileInvulnerabilityFrames,
    query.getGrazeFrames,
  ])
    assert.equal(read(player), 0);
  const [myon] = query.listActiveObjects(state.objectManagers[0]);
  assert.equal(myon.actionId, YOUMU_OBJECT_ID.MYON);
  assert.equal(query.getRemainingCollisions(myon), 0);
  const animation = query.getCollisionAnimation(ctx, myon);
  assert.ok(animation && Array.isArray(query.getCollisionHurtBoxes(animation.frame)));
  assert.deepEqual(query.getMoveFrameTiming(data, 5, 300), {
    startup: 6,
    active: 3,
    recovery: 9,
    total: 18,
  });
  assert.equal(query.getMoveHitboxes(data, 5, 300, 0, 3)?.hitBoxes.length, 2);
  assert.equal(query.getMoveHitboxes(data, 5, 300, 0, 99), null);
  const tail = [
    { duration: 4, hitBoxes: [] },
    { duration: 5, hitBoxes: [], cancellable: true },
  ];
  assert.equal(query.recoveryLeft(tail, 0, 1, true), 3);
  assert.equal(query.recoveryLeft(tail, 0, 1, false), 0);
  assert.deepEqual(state, initial);
});

test('a view retains the frame it describes and exposes no player memory', () => {
  const state = cloneBattleState(initial);
  const view = createBattleView(state);
  assert.equal(view.getPlayer(SIDE.P2), view.players[1]);
  assert.equal(view.matchState, MATCH_PHASE.FIGHTING);
  assert.equal('mem' in view.players[0], false);
  state.players[0].hp--;
  state.frame++;
  assert.equal(view.players[0].hp, initial.players[0].hp);
  assert.equal(view.frame, initial.frame);
});

test('snapshots survive JSON transport with typed memory, live objects and RNG intact', () => {
  let state = initial;
  for (let i = 0; i < 30; i++) state = advance(state, i ? 0 : DOWN | C, i ? 0 : B, data);
  const snapshot = JSON.parse(JSON.stringify(serializeBattleState(state)));
  const restored = deserializeBattleState(snapshot);
  assert.deepEqual(restored, state);
  assert.deepEqual(advance(restored, LEFT, A, data), advance(state, LEFT, A, data));
  for (const branch of [restored, cloneBattleState(state)]) {
    branch.rng.mt[0] ^= 1;
    branch.players[1].mem[0] ^= 1;
    branch.groundHeight[0]++;
    assert.notEqual(branch.rng.mt[0], state.rng.mt[0]);
    assert.notEqual(branch.players[1].mem[0], state.players[1].mem[0]);
    assert.notEqual(branch.groundHeight[0], state.groundHeight[0]);
  }
  assert.deepEqual(deserializeBattleState(snapshot), state);
  assert.throws(() => deserializeBattleState('th123:v2:bad'), TypeError);
});

test('action, tech and sequence changes preserve both sequence IDs', () => {
  const state = cloneBattleState(initial);
  Object.assign(state.players[0], { actionId: 180, sequenceId: 1 });
  state.players[1].sequenceId = 2;
  assert.deepEqual(extractBattleEvents(initial, state, []), [
    {
      kind: 'action_changed',
      side: 0,
      prevActionId: 0,
      nextActionId: 180,
      prevSequenceId: 0,
      nextSequenceId: 1,
    },
    { kind: 'tech_started', side: 0, direction: 'forward' },
    { kind: 'sequence_changed', side: 1, actionId: 0, prevSequenceId: 0, nextSequenceId: 2 },
  ]);
});

test('counter, wrong guard and spirit markers are consumed per contact', () => {
  assert.deepEqual(
    extractBattleEvents(initial, initial, [
      { kind: 'counterHit', side: 0, amount: 1 },
      { kind: 'hit', side: 0, amount: 250 },
      { kind: 'comboHit', side: 0, amount: 250 },
      { kind: 'comboHit', side: 0, amount: 50 },
      { kind: 'wrongblock', side: 1, amount: 1 },
      { kind: 'spiritBlocked', side: 1, amount: 200 },
      { kind: 'guardCrush', side: 1, amount: 1 },
      { kind: 'blockedContact', side: 1, amount: 1 },
    ]),
    [
      { kind: 'hit_landed', attacker: 0, damage: 250, isCounter: true },
      { kind: 'hit_landed', attacker: 0, damage: 50, isCounter: false },
      { kind: 'guard_occurred', defender: 1, spiritCost: 200, isWrongBlock: true },
      { kind: 'guard_crushed', defender: 1 },
    ],
  );
});

test('round outcomes include both winners, double KO and an aborted transition exactly once', () => {
  for (const [outcome, p1Rounds, p2Rounds] of [
    ['double_ko', 1, 1],
    ['aborted', 0, 0],
    ['p1_win', 1, 0],
    ['p2_win', 0, 1],
  ] as const) {
    const state = cloneBattleState(initial);
    state.matchState = MATCH_PHASE.ROUND_END;
    state.players[0].score = p1Rounds;
    state.players[1].score = p2Rounds;
    if (outcome === 'double_ko') state.players[0].hp = state.players[1].hp = 0;
    assert.deepEqual(extractBattleEvents(initial, state, []), [
      { kind: 'round_ended', outcome, p1Rounds, p2Rounds },
    ]);
    assert.deepEqual(extractBattleEvents(state, state, []), []);
  }
});

test('runtime clones advance both sides independently and reproduce full engine frames', () => {
  const runtime: GameRuntime = new LocalSimulatorRuntime(cloneBattleState(initial), data);
  const original = runtime.saveSnapshot();
  const first = runtime.clone(),
    second = runtime.clone();
  first.step(A, 0);
  second.step(0, A);
  assert.notEqual(first.getView().players[0].actionId, second.getView().players[0].actionId);
  assert.notEqual(first.getView().players[1].actionId, second.getView().players[1].actionId);
  assert.equal(runtime.saveSnapshot(), original);
  const fork = first.clone();
  const restored = second.loadSnapshot(first.saveSnapshot());
  assert.deepEqual(restored, fork.getView());
  let expected = advance(initial, A, 0, data);
  for (let i = 0; i < 65; i++) {
    const p1 = i === 33 ? DOWN | C : RIGHT;
    const p2 = i === 5 ? B : LEFT;
    expected = advance(expected, p1, p2, data);
    const tick = first.step(p1, p2);
    assert.deepEqual(tick.view, createBattleView(expected));
    assert.deepEqual(fork.step(p1, p2), tick);
    assert.deepEqual(second.step(p1, p2), tick);
  }
  for (const branch of [first, second, fork])
    assert.deepEqual(deserializeBattleState(branch.saveSnapshot()), expected);
  assert.throws(() => runtime.step(0, 65536), RangeError);
  assert.equal(runtime.saveSnapshot(), original);
});

test('runtime observes real guard and damage on alternate P2 inputs and records optional timing', () => {
  const state = cloneBattleState(initial);
  state.players[0].positionX = 600;
  state.players[1].positionX = 635;
  const sink = new BufferedMetrics();
  const hit = new LocalSimulatorRuntime(state, data, sink);
  const block = hit.clone();
  for (let i = 0; i < 6; i++) {
    hit.step(i ? 0 : A, 0);
    block.step(i ? 0 : A, RIGHT);
  }
  assert.deepEqual(hit.step(0, 0).events.at(-1), {
    kind: 'hit_landed',
    attacker: 0,
    damage: 200,
    isCounter: false,
  });
  assert.deepEqual(block.step(0, RIGHT).events.at(-1), {
    kind: 'guard_occurred',
    defender: 1,
    isWrongBlock: false,
    spiritCost: 0,
  });
  assert.equal(sink.flush().summaries['battle.step_ms'].count, 14);
  const noop = new LocalSimulatorRuntime(cloneBattleState(initial), data, new NoopMetricSink());
  assert.deepEqual(noop.step(A, 0).view, createBattleView(advance(initial, A, 0, data)));
});

test('forecast receipts and reusable prefixes agree with independent full frames for both seats', () => {
  for (const side of [SIDE.P1, SIDE.P2]) {
    const state = cloneBattleState(initial);
    const session = new ForecastSession(state, side, data);
    for (const prefix of [[], [DOWN, DOWN | RIGHT], [A, 0, 0, 0, 0, 0]]) {
      let node = session.root,
        expected = initial;
      const full = (word: number) => advance(expected, side ? 0 : word, side ? word : 0, data);
      for (const word of prefix) {
        expected = full(word);
        node = session.fork(node, word);
      }
      for (const word of [0, A, RIGHT | B, DOWN | C, LEFT]) {
        const next = full(word);
        const p = next.players[side];
        const receipt = session.receipt(node, word);
        const child = session.fork(node, word);
        assert.equal(child, session.fork(node, word));
        assert.deepEqual(child.state, next);
        assert.deepEqual(receipt, {
          actionId: p.actionId,
          sequenceId: p.sequenceId,
          currentFrame: p.currentFrame,
          poseFrame: p.poseFrame,
          hand: p.hand,
          pennyActive: p.mem[2108],
        });
        assert.deepEqual(session.receipt(node, word), receipt);
      }
    }
    assert.deepEqual(state, initial);
  }
});

test('灵梦地面和空中攻击的预测分支与独立仿真一致', () => {
  const { UP, CHANGE_CARD, USE_CARD, D } = INPUT_BITS;
  const metadata = { normalLocks: { ground: [], air: [] }, moves: new Map() };
  const initial = startMatch(data, 5, 7, 14, CHARACTER_ID.REIMU);
  for (const action of [303, 309, 414]) {
    let state = cloneBattleState(initial);
    if (action !== 303) state.players[1].positionY = 190;
    setForecastAction(state, data, 1, action);
    for (let tick = 0; tick < 24 && state.players[1].actionId === action; tick++) {
      if (tick % 4 === 0) {
        const session = new ForecastSession(state, 1, data, metadata);
        for (const word of [0, A, LEFT | B, DOWN | C, D | RIGHT, UP, CHANGE_CARD, USE_CARD]) {
          const expected = advance(state, 0, word, data);
          const receipt = session.receipt(session.root, word);
          assert.equal(receipt.actionId, expected.players[1].actionId);
          assert.deepEqual(session.fork(session.root, word).state, expected);
        }
      }
      state = advance(state, 0, 0, data);
    }
  }
});

test('analysis can opt into taps after the ordinary engine has loaded', async () => {
  const observed = await getInstrumentedEngine();
  let actions = 0;
  const globals = globalThis as typeof globalThis & { pressureTap?: unknown };
  const previous = globals.pressureTap;
  try {
    globals.pressureTap = {
      action() {
        actions++;
      },
      dispatch() {},
      sequence() {},
      spawn() {},
      block() {},
    };
    const plain = advance(initial, A, 0, data);
    assert.equal(actions, 0);
    assert.deepEqual(observed.advance(initial, A, 0, data), plain);
    assert.ok(actions > 0);
  } finally {
    globals.pressureTap = previous;
  }
});

test('legacy handles restore input history and invalidate cached opponent decisions', async () => {
  const env = await createHeadlessEnv({ historyFrames: 1 });
  const start = env.reset();
  const ai = await env.createYoumuOpponent();
  assert.equal(ai(), ai());
  const handle = env.saveState();
  const next = env.step(A, B);
  assert.deepEqual(env.observe(1), start);
  assert.deepEqual(env.loadState(handle), start);
  assert.throws(ai, /new Lua opponent/);
  assert.deepEqual(env.step(A, B), next);
});
