import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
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
test('reuse caller buffers, cap projectiles at 16 and clear stale rows', async () => {
  const data = await loadMatchData(5, 5),
    state = startMatch(data);
  const layout = createLayout(['actions', 'projectiles']),
    buffers = allocateObservation(layout);
  const writer = new FeatureWriter(layout, buffers);
  const manager = state.objectManagers[1];
  const seed = manager.slots.find((obj) => obj !== null);
  assert.ok(seed);
  const obj = {
    ...seed,
    actionId: 801,
    collisionLimit: 1,
    positionX: 321,
    positionY: 5,
    speedX: 2,
    speedY: 3,
    direction: -1 as const,
  };
  manager.order = [];
  manager.slots = [];
  for (let i = 0; i < 18; i++) {
    const handle = 65536 + i;
    manager.order.push(handle);
    manager.slots.push({ ...obj, handle, positionX: 321 + i });
  }
  state.objectManagers[0].order = [];
  const input = { data, state, side: 0 as const };
  assert.equal(writer.write(input), buffers);
  assert.deepEqual([...buffers.dense.subarray(0, 4)], [321, 5, -2, 3]);
  assert.equal(buffers.dense[60], 336);
  assert.equal(buffers.tokens[2], 1);
  assert.ok(buffers.validityMask.every((v) => v === 1));
  manager.order = [];
  writer.write(input);
  assert.ok(
    buffers.validityMask.every((v) => !v) &&
      buffers.dense.every((v) => !v) &&
      buffers.tokens.subarray(2).every((v) => !v),
  );
  assert.ok(new FeatureWriter().write(input).dense.every(Number.isFinite));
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
});
