import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { isOnGround } from '../../battle/queries/index.ts';
import {
  createLayout,
  defaultBlockIds,
  featureRegistry,
  FeatureWriter,
  allocateObservation,
} from '../../features/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
test('ablations remove dense values, tokens and slots and change the fingerprint', () => {
  const full = createLayout();
  assert.equal(featureRegistry.size, 7);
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

test('disabling cards also removes hand information from the core blocks', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  const input = { data, state, side: 0 as const };
  const core = new FeatureWriter(createLayout(['self', 'environment']));
  const original = core.write(input).dense.slice();
  for (const p of state.players) p.hand.cards = [{ id: 201, cost: 2 }];
  assert.deepEqual(core.write(input).dense, original);
  const hand = new FeatureWriter(createLayout(['cards'])).write(input);
  assert.equal(hand.tokens[0], 202);
  assert.equal(hand.tokens[5], 202);
  assert.equal(hand.dense[0], 1);
  assert.equal(hand.dense[6], Math.fround(-0.2));
  state.players[0].hand.cards.push({ id: 202, cost: 2 }, { id: 203, cost: 2 });
  assert.equal(new FeatureWriter(createLayout(['cards'])).write(input).dense[6], Math.fround(0.2));
});
