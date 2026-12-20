import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertContractCompatible,
  computeContractFingerprint,
  computeLayoutFingerprint,
  loadActionContract,
  loadObservationContract,
  loadWorkerProtocolContract,
} from '../../contracts/index.ts';
import { DELAY_BUCKETS, MACRO_COUNT, MACRO_NAMES, MACRO_OUTCOME } from '../../macro/vocabulary.ts';

test('action IDs, outcomes and delay buckets match the dense vocabulary', () => {
  const actions = loadActionContract();
  assert.equal(actions.schemaVersion, 1);
  assert.equal(actions.macroNames.length, MACRO_COUNT);
  assert.equal(new Set(actions.macroNames).size, MACRO_COUNT);
  assert.deepEqual(actions.macroNames, MACRO_NAMES);
  assert.deepEqual(actions.outcomeCodes, MACRO_OUTCOME);
  assert.deepEqual(actions.delayBuckets, DELAY_BUCKETS);
  assert.equal(actions.basicHoldCadence, 1);
});

test('the observation registry specifies dense values, tokens and masked entity slots', () => {
  const observation = loadObservationContract();
  assert.equal(observation.schemaVersion, 1);
  assert.deepEqual(observation.blocks.self, { kind: 'dense', dtype: 'float32', width: 29 });
  assert.deepEqual(observation.blocks.actions, {
    kind: 'tokens',
    dtype: 'int32',
    tokens: ['selfAct', 'oppAct'],
    encoding: 'Action IDs 0-1023 are encoded as 1-1024. Zero is reserved for padding.',
  });
  const entities = observation.blocks.projectiles;
  assert.ok(entities.kind === 'entities');
  assert.ok(entities.capacity > 0);
  assert.equal(entities.dense.width, entities.denseFields.length);
  assert.deepEqual(entities.validityMask, { dtype: 'uint8', valid: 1, invalid: 0 });
});

test('the worker contract specifies a versioned header and semi-MDP transitions', () => {
  const protocol = loadWorkerProtocolContract();
  assert.equal(protocol.schemaVersion, 8);
  assert.equal(
    protocol.decisionPayload.find(({ name }) => name === 'delayMask')?.encoding,
    'uint16[55]:bits0-15',
  );
  assert.equal(protocol.recurrentSemantics.resetOnRound, true);
  assert.equal(
    protocol.packets.step.fields.at(-1)?.encoding,
    '(envId:u32,macroId:u16,delayBucket:u16)[]',
  );
  assert.equal(
    protocol.semiMdpTransition.at(-1)?.encoding,
    'episode-end:uint8:1=win,2=loss,3=draw,4=double-ko,5=timeout',
  );
  assert.deepEqual(
    protocol.packets.hello.fields.map(({ name }) => name),
    [
      'actionsFingerprint',
      'layoutFingerprint',
      'workerProtocolFingerprint',
      'denseDim',
      'tokenDim',
      'entityCapacity',
      'blockIds',
      'resetOnRound',
      'observeForcedSpan',
    ],
  );
  assert.deepEqual(
    protocol.packets.stepResult.fields.slice(-4, -1).map((f) => f.name),
    ['fightingFrames', 'damageDealt', 'damageTaken'],
  );
  assert.deepEqual(
    protocol.decisionPayload.map((f) => f.name),
    ['observation', 'macroMask', 'delayMask', 'forced', 'roundReset'],
  );
  assert.equal(protocol.packets.resetResult.direction, 'worker-to-collector');
  assert.equal(protocol.byteOrder, 'little-endian');
  assert.deepEqual(
    protocol.header.map(({ name }) => name),
    ['schemaVersion', 'packetType', 'workerId', 'requestId', 'payloadBytes'],
  );
  assert.equal(typeof protocol.recurrentSemantics.resetOnRound, 'boolean');
  assert.equal(typeof protocol.recurrentSemantics.observeForcedSpan, 'boolean');
  assert.deepEqual(
    protocol.semiMdpTransition.map(({ name }) => name),
    [
      'reward',
      'durationFrames',
      'discount',
      'terminated',
      'truncated',
      'finalObservation',
      'outcome',
    ],
  );
});

test('a layout fingerprint covers ordered selected blocks', () => {
  const contract = loadObservationContract();
  const ids = ['self', 'actions'];
  const layout = computeLayoutFingerprint(contract, ids);
  const extended = {
    ...contract,
    blocks: { ...contract.blocks, unused: { kind: 'dense', dtype: 'float32', width: 1 } as const },
  };
  assert.notEqual(computeContractFingerprint(contract), computeContractFingerprint(extended));
  assert.equal(computeLayoutFingerprint(extended, ids), layout);
  assert.notEqual(computeLayoutFingerprint(extended, [...ids].reverse()), layout);
  const changed = {
    ...extended,
    blocks: {
      ...extended.blocks,
      actions: { kind: 'tokens', dtype: 'int32', tokens: ['oppAct', 'selfAct'] } as const,
    },
  };
  assert.notEqual(computeLayoutFingerprint(changed, ids), layout);
});

test('canonical fingerprint ignores object key order and detects incompatible contracts', () => {
  assert.equal(
    computeContractFingerprint({ outer: { b: 1, a: ['x', 'y'] }, version: 1 }),
    computeContractFingerprint({ version: 1, outer: { a: ['x', 'y'], b: 1 } }),
  );
  assert.notEqual(computeContractFingerprint([1, 2]), computeContractFingerprint([2, 1]));
  assert.throws(() => computeContractFingerprint({ value: Number.NaN }), /must be finite/);

  const action = loadActionContract();
  const expectedHash = computeContractFingerprint(action);
  assert.match(expectedHash, /^[a-f\d]{64}$/);
  assert.doesNotThrow(() => assertContractCompatible(action, expectedHash));
  assert.throws(
    () => assertContractCompatible(action, { ...action, delayBuckets: [0, 1, 2] }),
    /Contract fingerprint mismatch/,
  );
});
