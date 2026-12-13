import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import {
  getActionCategory,
  getCharacterActionToken,
  isOnGround,
} from '../../battle/queries/index.ts';
import {
  createLayout,
  defaultBlockIds,
  track2CoreBlockIds,
  track2BlockIds,
  route2BlockIds,
  featureRegistry,
  FeatureWriter,
  allocateObservation,
} from '../../features/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
test('ablations remove dense values, tokens and slots and change the fingerprint', () => {
  const full = createLayout();
  assert.equal(featureRegistry.size, 11);
  assert.equal(
    createLayout(track2BlockIds).fingerprint,
    'f42dc321376c591456cfbfadabdbe597f80caaeab2ea1b4cf1a73b866f60aa9b',
  );
  assert.equal(defaultBlockIds.length, 7);
  assert.equal(
    full.fingerprint,
    'aff8232eba94fdbdb1e358719cc3d8921651697383aeef3d6c2fd2a279cc454e',
  );
  assert.equal(full.entityCapacity, 16);
  for (const [id, dense, tokens] of [
    ['cards', 38, 10],
    ['myon', 27, 0],
    ['projectiles', 64, 16],
  ] as const) {
    const ablated = createLayout(defaultBlockIds.filter((x) => x !== id));
    assert.equal(full.denseDim - ablated.denseDim, dense);
    assert.equal(full.tokenDim - ablated.tokenDim, tokens);
    assert.notEqual(ablated.fingerprint, full.fingerprint);
    assert.throws(() => createLayout(ablated.blockIds, full.fingerprint), /fingerprint mismatch/);
  }
  assert.equal(full.fingerprint, createLayout([...defaultBlockIds]).fingerprint);
  assert.notEqual(full.fingerprint, createLayout([...defaultBlockIds].reverse()).fingerprint);
  assert.throws(() => createLayout(['cards', 'cards']), /Duplicate/);
  assert.throws(() => createLayout(['missing']), /Unknown/);
  assert.throws(
    () => new FeatureWriter(full, allocateObservation(createLayout(['self']))),
    /mismatch/,
  );
});
test('projectiles use clipped observer-relative motion and reserve friendly slots', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  const layout = createLayout(['actions', 'projectiles']),
    buffers = allocateObservation(layout);
  const writer = new FeatureWriter(layout, buffers);
  const manager = state.objectManagers[1];
  const friendly = state.objectManagers[0];
  const seed = manager.slots.find((obj) => obj !== null);
  assert.ok(seed);
  const obj = {
    ...seed,
    actionId: 801,
    collisionLimit: 1,
    positionX: 420,
    positionY: 60,
    speedX: 2,
    speedY: 3,
    direction: -1 as const,
  };
  manager.order = [];
  manager.slots = [];
  for (let i = 0; i < 18; i++) {
    const handle = 65536 + i;
    manager.order.push(handle);
    manager.slots.push({ ...obj, handle, positionX: 420 + i });
  }
  friendly.order = [65536];
  friendly.slots = [{ ...obj, handle: 65536, positionX: 16_458_257, speedX: -1e9 }];
  const self = state.players[0];
  self.positionX = 292;
  self.positionY = 0;
  self.direction = -1;
  self.speedX = 3;
  self.speedY = 1;
  const input = { data, state, side: 0 as const };
  assert.equal(writer.write(input), buffers);
  assert.deepEqual([...buffers.dense.subarray(0, 4)], [-0.1, 0.1, -0.05, 0.1].map(Math.fround));
  assert.equal(buffers.dense[44], Math.fround((292 - 431) / 1280));
  assert.deepEqual(
    [...buffers.dense.subarray(48, 52)],
    [-10, Math.fround(0.1), -10, Math.fround(0.1)],
  );
  assert.equal(buffers.tokens[2], 1);
  assert.equal(buffers.tokens[14], 2);
  assert.deepEqual([...buffers.validityMask], [...Array(13).fill(1), 0, 0, 0]);
  manager.order = [];
  friendly.order = [];
  writer.write(input);
  assert.ok(
    buffers.validityMask.every((v) => !v) &&
      buffers.dense.every((v) => !v) &&
      buffers.tokens.subarray(2).every((v) => !v),
  );
  assert.ok(new FeatureWriter().write(input).dense.every(Number.isFinite));
});
test('both airborne flags come from the engine ground query and dense outliers are bounded', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  const writer = new FeatureWriter(createLayout(['self', 'environment']));
  const [self, opp] = state.players;
  self.positionY = 120;
  opp.positionY = 0;
  self.airborne = false;
  opp.airborne = true;
  self.untech = 65_535;
  opp.untech = 1e10;
  self.currentFrame = 1e8;
  const ctx = { state, data };
  assert.equal(isOnGround(ctx, self), false);
  assert.equal(isOnGround(ctx, opp), true);
  const { dense } = writer.write({ ...ctx, side: 0 });
  assert.equal(dense[3], 1);
  assert.equal(dense[29 + 4], 0);
  assert.equal(dense[14], 2);
  assert.equal(dense[29 + 10], 2);
  assert.ok(dense.every((value) => Number.isFinite(value) && Math.abs(value) <= 10));
  assert.equal(writer.write({ ...ctx, side: 1 }).dense[3], 0);
  assert.equal(writer.buffers.dense[29 + 4], 1);
});

test('idle action gets an embedding token and missing actions get padding', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  state.players[0].actionId = 0;
  state.players[1].actionId = 1023;
  const writer = new FeatureWriter(createLayout(['actions']));
  assert.deepEqual([...writer.write({ state, data, side: 0 }).tokens], [1, 1024]);
  state.players[1].actionId++;
  assert.deepEqual([...writer.write({ state, data, side: 1 }).tokens], [0, 1]);
});
test('feature imports only lower layers', () =>
  checkImports('features', ['battle', 'macro', 'contracts', 'metrics']));

test('cards ablation removes card IDs but combat-state retains hand counts and opponent costs', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  const input = { data, state, side: 0 as const };
  const core = new FeatureWriter(createLayout(['self', 'environment']));
  const original = core.write(input).dense.slice();
  for (const p of state.players) p.hand.cards = [{ id: 201, cost: 2 }];
  assert.deepEqual(core.write(input).dense, original);
  const combat = new FeatureWriter(createLayout(['combat-state'])).write(input);
  assert.equal(combat.tokens.length, 0);
  assert.equal(combat.dense[55], Math.fround(0.2));
  assert.equal(combat.dense[58], Math.fround(0.4));
  assert.equal(combat.dense[75], Math.fround(0.2));
  const hand = new FeatureWriter(createLayout(['cards'])).write(input);
  assert.equal(hand.tokens[0], 202);
  assert.equal(hand.tokens[5], 202);
  assert.equal(hand.dense[0], 1);
  assert.equal(hand.dense[6], Math.fround(-0.2));
  state.players[0].hand.cards.push({ id: 202, cost: 2 }, { id: 203, cost: 2 });
  assert.equal(new FeatureWriter(createLayout(['cards'])).write(input).dense[6], Math.fround(0.2));
});

test('extended writers append bounded values without changing the legacy prefix', async () => {
  const data = await loadMatchData(5, 2);
  const state = startMatch(data, 5, 7, 14, 2);
  state.players[0].actionId = 300;
  state.players[1].actionId = 300;
  const input = { data, state, side: 0 as const };
  const legacy = new FeatureWriter().write(input);
  for (const [ids, count, width] of [
    [track2CoreBlockIds, 9, 353],
    [track2BlockIds, 10, 453],
    [route2BlockIds, 11, 471],
  ] as const) {
    const layout = createLayout(ids);
    assert.deepEqual(
      [ids.length, layout.denseDim, layout.tokenDim, layout.entityCapacity],
      [count, width, 32, 16],
    );
    const writer = new FeatureWriter(layout);
    const obs = writer.write(input);
    assert.deepEqual(obs.dense.subarray(0, 211), legacy.dense);
    assert.deepEqual(obs.tokens.subarray(0, 28), legacy.tokens);
    assert.deepEqual(obs.validityMask, legacy.validityMask);
    assert.deepEqual([...obs.tokens.subarray(28)], [12, 12, 10541, 4397]);
    assert.ok(obs.dense.every((x) => Number.isFinite(x) && Math.abs(x) <= 10));
    assert.ok(obs.dense.subarray(211, 287).every((x) => x >= -1 && x <= 2));
    assert.ok(obs.dense.subarray(353).every((x) => Math.abs(x) <= 1));
    assert.equal(writer.rawNonfiniteBeforeSanitization, 0);
    assert.deepEqual(
      [...writer.write({ ...input, side: 1 }).tokens.subarray(28)],
      [12, 12, 4397, 10541],
    );
  }
});

test('action category exceptions and character token limits', () => {
  const ids = [-1, 0, 10, 99, 88, 145, 158, 166, 181, 197, 219, 226, 399, 400, 599, 689, 690, 700];
  assert.deepEqual(
    ids.map(getActionCategory),
    ids.map((_, i) => i),
  );
  assert.deepEqual([89, 96, 97, 98, 143, 2048, NaN].map(getActionCategory), [4, 4, 4, 4, 5, 0, 0]);
  assert.equal(getCharacterActionToken(0, 0), 1);
  assert.equal(getCharacterActionToken(19, 2047), 40960);
  for (const [char, action] of [
    [20, 0],
    [-1, 300],
    [1, -1],
    [2, 2048],
    [1, 1.5],
  ])
    assert.equal(getCharacterActionToken(char, action), 0);
});
