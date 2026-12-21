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
import { writeLegacyProjectileClusters } from '../../battle/queries/projectile-threats.ts';
import {
  BORDER_ESCAPE_LOCK,
  GRAZEABLE,
  PLAYER_WEATHER,
  SPIRIT_REGEN_DELAY,
} from '../../battle/queries/combat-fields.ts';
import { LocalSimulatorRuntime, type GameRuntime } from '../../battle/runtime.ts';
import {
  cloneBattleState,
  deserializeBattleState,
  serializeBattleState,
} from '../../battle/state.ts';
import { createBattleView } from '../../battle/view.ts';
import type { BattleData, BattleObject, Side } from '../../battle/types.ts';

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

test('combat state distinguishes guard stances, guard time, spirit delay and border escape', () => {
  const state = cloneBattleState(initial);
  const player = state.players[0];
  const context = { state, data };
  const memory = new DataView(player.mem.buffer, player.mem.byteOffset, player.mem.byteLength);
  Object.assign(player, { actionId: 150, sequenceId: 0, poseId: 0, poseFrame: 1, hitstop: 5 });
  const timing = query.getMoveFrameTiming(data, player.characterId, player.actionId);
  assert.ok(timing && timing.total > 1);
  assert.equal(query.getGuardRemainingFrames(data, player), timing.total - 1 + 5);
  player.poseId = 999;
  assert.equal(query.getGuardRemainingFrames(data, player), 5);
  assert.deepEqual([150, 153, 154, 157, 158, 159, 162, 163, 166, 167].map(query.getGuardStance), [
    'high',
    'high',
    'low',
    'low',
    'air',
    'wrong-high',
    'wrong-high',
    'wrong-low',
    'wrong-low',
    null,
  ]);
  assert.deepEqual(
    [87, 88, 89, 96, 97, 98, 99, 197, 198, 199].filter(query.isCombatKnockdownOrWakeup),
    [88, 89, 96, 97, 98, 197, 198, 199],
  );

  memory.setInt16(SPIRIT_REGEN_DELAY, -19, true);
  assert.equal(query.getSpiritRegenDelayFrames(player), -19);
  assert.equal(query.isBorderEscapeLocked(player), false);
  assert.equal(query.canAttemptBorderEscape(context, player), true);
  memory.setUint8(BORDER_ESCAPE_LOCK, 1);
  assert.equal(query.isBorderEscapeLocked(player), true);
  assert.equal(query.canAttemptBorderEscape(context, player), false);
  assert.equal(query.getSpiritRegenDelayFrames(player), -19);
  memory.setUint8(BORDER_ESCAPE_LOCK, 0);
  player.maxSpirit = 199;
  memory.setInt32(PLAYER_WEATHER, 65536, true);
  assert.equal(query.canAttemptBorderEscape(context, player), false);
  memory.setInt32(PLAYER_WEATHER, WEATHER_ID.SUNNY, true);
  assert.equal(query.canAttemptBorderEscape(context, player), true);
  player.positionY = 120;
  assert.equal(query.canAttemptBorderEscape(context, player), false);
  player.actionId = 158;
  assert.equal(query.canAttemptBorderEscape(context, player), true);
  player.actionId = 159;
  assert.equal(query.canAttemptBorderEscape(context, player), false);

  Object.assign(player, {
    positionX: 1190,
    actionId: 500,
    poseCancellable: false,
    collisionType: 0,
  });
  assert.equal(query.getNearestWallDistance(player), 50);
  assert.equal(query.isUncontactedLockedSpecial(player), true);
  player.collisionType = 1;
  assert.equal(query.isUncontactedLockedSpecial(player), false);
  assert.equal(query.getGuardRemainingFrames(data, player), 0);

  player.hand.cards = [
    { id: 200, cost: 3 },
    { id: 201, cost: 4 },
  ];
  assert.equal(query.getTopCardAffordable(state, player), false);
  memory.setInt32(PLAYER_WEATHER, WEATHER_ID.CLOUDY, true);
  assert.equal(query.getTopCardAffordable(state, player), true);
  player.hand.cards.length = 1;
  assert.equal(query.getTopCardAffordable(state, player), false);
  memory.setInt32(PLAYER_WEATHER, WEATHER_ID.MOUNTAIN_VAPOR, true);
  assert.equal(query.getTopCardAffordable(state, player), true);
  player.hand.cards.length = 0;
  assert.equal(query.getTopCardAffordable(state, player), false);
});

test('projectile threat summary ranks eligible enemy objects and V5 clusters without mutating the frame', (t) => {
  const state = cloneBattleState(initial);
  const self = state.players[0];
  const opp = state.players[1];
  const [template] = query.listActiveObjects(state.objectManagers[0]);
  const group = data.actionSequences(CHARACTER_ID.YOUMU, 300);
  assert.ok(group.kind === 'ok' && group.sequences[0].frames);
  const sequence = group.sequences[0];
  const active = sequence.frames![3];
  const assetData: BattleData = {
    ...data,
    actionSequences(character, action) {
      if (action < 801 || action > 808) return data.actionSequences(character, action);
      const attacking = action === 801 || action === 804 || action > 805;
      return {
        kind: 'ok',
        origin: 'sourced',
        resolvedActionId: action,
        sequences: [
          {
            ...sequence,
            actionLock: action === 801 ? 30 : action === 805 ? 65535 : 1,
            frames: [
              {
                ...active,
                attackBoxes: attacking
                  ? [{ left: -50, top: -50, right: 50, bottom: 50, hasExtra: 0, extra: null }]
                  : [],
                attackFlags: { ...active.attackFlags, value: action === 804 ? 0 : GRAZEABLE },
                traits: { ...active.traits, damage: attacking ? 600 : 0 },
              },
            ],
          },
        ],
      };
    },
  };
  function object(
    owner: Side,
    slot: number,
    actionId: number,
    dx: number,
    fields: Partial<BattleObject> = {},
  ): BattleObject {
    const target = owner === 0 ? opp : self;
    return {
      ...template,
      owner,
      ally: owner,
      opponent: owner === 0 ? 1 : 0,
      handle: (1 << 16) | slot,
      positionX: target.positionX + dx,
      positionY: target.positionY,
      speedX: 2,
      speedY: 0,
      direction: DIRECTION.LEFT,
      actionId,
      sequenceId: 0,
      poseId: 0,
      ownerFrame: null,
      collisionType: 0,
      collisionLimit: 2,
      lifetime: 10,
      currentFrame: 5,
      customRect: null,
      ...fields,
    };
  }
  const enemies = [
    object(1, 0, 801, 40),
    object(1, 1, 801, 100, { collisionLimit: 4, speedX: 4, currentFrame: 10 }),
    object(1, 2, 802, 180, { ownerFrame: { actionId: 804, sequenceId: 0, poseId: 0 } }),
    object(1, 3, 803, 5),
    object(1, 4, 801, 10, { lifetime: 0 }),
    object(1, 5, 801, 12, { collisionType: 2, collisionLimit: 0 }),
    object(1, 6, 801, 14, { collisionLimit: 255 }),
    object(1, 7, 801, 16, { ally: 0 }),
    object(1, 8, 805, 90, {
      customRect: { left: 0, right: 1, top: 0, bottom: 1, w10: 0, w12: 0, w14: 0 },
    }),
  ];
  const friends = [object(0, 0, 803, -40)];
  for (const [side, slots] of [
    [0, friends],
    [1, enemies],
  ] as const) {
    state.objectManagers[side] = {
      slots,
      order: slots.map((entry) => entry.handle),
      nextBase: 2,
      unusedIndexes: [],
    };
  }
  state.players[0].direction = DIRECTION.RIGHT;
  const before = cloneBattleState(state);
  const scratch = query.createProjectileThreatScratch();
  const summary = query.collectProjectileThreatSummary(state, assetData, 0, scratch);

  assert.deepEqual(
    [summary[1], summary[6], summary[11], summary[16]],
    [40, 90, 100, 180].map((x) => x / 1280),
  );
  assert.equal(summary[3], -2 / 20);
  assert.equal(summary[22], 180 / 1280);
  assert.equal(summary[28], 1);
  assert.equal(summary[29], 0.6);
  assert.equal(summary[34], 1 / 16);
  assert.equal(summary[36], Math.log1p(2) / Math.log1p(24));
  assert.equal(summary[37], 40 / 1280);
  assert.equal(summary[39], -3 / 20);
  assert.equal(summary[41], 80 / 600);
  assert.equal(summary[46], 5 / 120);
  assert.equal(summary[47], 4 / 16);
  assert.equal(summary[48], Math.log1p(6) / Math.log1p(64));
  assert.equal(summary[64], -1 / 16);
  assert.equal(summary[65], 0);
  assert.equal(summary[80], 1);
  assert.equal(summary[82], -40 / 1280);
  assert.equal(summary[87], 0);
  assert.deepEqual(state, before);

  const mirrored = cloneBattleState(state);
  mirrored.players[0].direction = DIRECTION.LEFT;
  assert.equal(query.collectProjectileThreatSummary(mirrored, assetData, 0, scratch), summary);
  assert.equal(summary[1], -40 / 1280);
  assert.equal(summary[3], 2 / 20);
  for (const manager of mirrored.objectManagers) manager.order = [];
  query.collectProjectileThreatSummary(mirrored, assetData, 0, scratch);
  assert.ok(summary.every((value) => value === 0));

  for (const collisionType of [1, 2, 6, 7]) {
    enemies[0].collisionType = collisionType;
    query.collectProjectileThreatSummary(state, assetData, 0, scratch);
    assert.equal(summary[1], 40 / 1280);
    assert.equal(summary[41], 80 / 600);
    assert.equal(summary[26], 50 / 600);
    assert.equal(summary[56], 1 / 600);
  }
  enemies[0].collisionType = 0;
  const beam = enemies[8].customRect!;
  Object.assign(beam, { left: 20, right: 220, top: -5, bottom: 5, w10: 90, w12: 20 });
  query.collectProjectileThreatSummary(state, assetData, 0, scratch);
  assert.equal(summary[56], 200 / 600);

  // Six enemy groups qualify. Only the four ranked groups contribute radius
  // calls, including both members of each ranked multi-object group.
  const extraEnemies = [
    object(1, 9, 806, 220),
    object(1, 10, 806, 260),
    object(1, 11, 807, 300),
    object(1, 12, 808, 350),
    object(1, 13, 808, 450),
  ];
  state.objectManagers[1].slots.push(...extraEnemies);
  state.objectManagers[1].order.push(...extraEnemies.map((entry) => entry.handle));
  const hypot = t.mock.method(Math, 'hypot');
  const ranked = query.collectProjectileThreatSummary(state, assetData, 0, scratch);
  assert.deepEqual(
    [22, 37, 52, 67].map((index) => ranked[index]),
    [180, 40, 220, 300].map((x) => x / 1280),
  );
  assert.deepEqual(
    [26, 41, 56, 71].map((index) => ranked[index]),
    [50, 80, 70, 50].map((x) => x / 600),
  );
  assert.equal(hypot.mock.callCount(), 9 + 1 + 6);
  const legacy = new Float32Array(90);
  writeLegacyProjectileClusters(legacy, 0, state, 0, assetData, false, true);
  assert.equal(legacy[4 * 15 + 6], Math.fround(100 / 600));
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
    using session = new ForecastSession(state, side, data);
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

test('terminal forecast leases isolate overlapping sessions, retained results and failed steps', () => {
  const state = cloneBattleState(initial);
  const remote = advance(initial, RIGHT | B, LEFT | A, data);
  using nested = new ForecastSession(remote, 1, data, undefined, false);
  const expected = advance(state, B, 0, data);
  let nestedRuns = 0;
  const reentrant: BattleData = {
    ...data,
    actionSequences(character, action) {
      if (!nestedRuns++) {
        const receipt = nested.legacyReceipt(nested.root, LEFT | B);
        const exact = advance(remote, 0, LEFT | B, data);
        assert.equal(receipt.players[1].actionId, exact.players[1].actionId);
        assert.equal(receipt.players[1].currentFrame, exact.players[1].currentFrame);
      }
      return data.actionSequences(character, action);
    },
  };
  using primary = new ForecastSession(state, 0, reentrant);
  const receipt = primary.receipt(primary.root, B);
  assert.ok(nestedRuns > 0);
  assert.equal(receipt.actionId, expected.players[0].actionId);
  const retainedReceipt = structuredClone(receipt);
  const branch = primary.fork(primary.root, B);
  assert.deepEqual(branch.state, expected);
  primary.close();
  assert.throws(() => primary.receipt(primary.root, 0), /Forecast session is closed/);

  const broken: BattleData = {
    ...data,
    actionSequences() {
      throw Error('injected forecast error');
    },
  };
  using failing = new ForecastSession(state, 0, broken);
  assert.throws(() => failing.receipt(failing.root, 0), /injected forecast error/);
  assert.throws(() => failing.fork(failing.root, 0), /Forecast session is closed/);

  using reused = new ForecastSession(remote, 1, data);
  for (const word of [A, RIGHT | B, DOWN | C]) {
    const next = advance(remote, 0, word, data);
    assert.equal(reused.receipt(reused.root, word).actionId, next.players[1].actionId);
    assert.deepEqual(reused.fork(reused.root, word).state, next);
  }
  assert.deepEqual(receipt, retainedReceipt);
  assert.deepEqual(branch.state, expected);
  assert.deepEqual(state, initial);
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
        using session = new ForecastSession(state, 1, data, metadata);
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
