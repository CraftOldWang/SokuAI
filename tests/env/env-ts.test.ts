import test from 'node:test';
import { matchOutcome } from '../../env/outcome.ts';
test('double knockouts override either prior score', () => {
  for (const score of [-1, 0, 1]) {
    assert.equal(matchOutcome(false, score, true), 'double-ko');
    assert.equal(matchOutcome(true, score, true), 'timeout');
  }
});
import assert from 'node:assert/strict';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { BufferedMetrics } from '../../metrics/index.ts';
import { createLayout, allocateObservation } from '../../features/index.ts';
import { loadWorkerProtocolContract } from '../../contracts/index.ts';
import { createSnapshotPool, packSnapshot, sha256 } from '../../scenarios/index.ts';
import {
  runMatch,
  buildOpponent,
  Episode,
  MacroEnv,
  makeHello,
  checkHello,
  encodePacket,
  decodePacket,
  readBinaryPackets,
  WorkerPool,
  WorkerRuntime,
  collectLocalRollout,
  resetBattle,
  type Packet,
} from '../../env/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
async function collect(stream: AsyncIterable<Buffer>) {
  const result: Buffer[] = [];
  for await (const value of stream) result.push(value);
  return result;
}
const data = await loadMatchData();
const seed = 19;
const spec = { kind: 'match', seed } as const;
const noop = await buildOpponent({ type: 'noop' });
const walk = { macroId: 1, delayBucket: 0 };
const layout = createLayout(['self', 'actions', 'projectiles']);
test('match runner delivers typed events, frame pairs and counters', async () => {
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  const events: string[] = [];
  const metrics = new BufferedMetrics();
  const result = await runMatch({
    data,
    seed,
    runtime: new LocalSimulatorRuntime(initial, data),
    maxFrames: 10,
    metrics,
    agents: [await buildOpponent({ type: 'dummy', word: 16 }), noop],
    observers: [
      {
        onEvent(e) {
          events.push(e.kind);
        },
        onFrame({ before, after }) {
          assert.equal(after.frame, before.frame + 1);
        },
      },
    ],
  });
  assert.ok(events.includes('hit_landed'));
  assert.equal(result.stop, 'round-frame-limit');
  assert.equal(metrics.flush().counters['env.frames'], 10);
});
test('snapshot and drill starts restore independent worlds and the designated side', () => {
  const initial = startMatch(data);
  const pool = createSnapshotPool([
    packSnapshot(
      {
        side: 1,
        opponent: 5,
        frame: initial.frame,
        round: initial.currentRound,
        category: 'mid_guard',
        replay: 'a',
        set: 1,
        sha256: sha256('a'),
        sourceType: 'self_play',
      },
      initial,
    ),
  ]);
  const sample = resetBattle(data, { kind: 'snapshot', pool, seed, opponent: 5 });
  assert.equal(sample.side, 1);
  sample.state.players[0].hp = 0;
  assert.deepEqual(resetBattle(data, { kind: 'snapshot', pool, index: 0, seed }).state, initial);
  assert.deepEqual(resetBattle(data, { kind: 'drill', seed, initial }).state, initial);
});
test('episode applies all injected rewards and preserves pre-autoreset cutoff', () => {
  let resets = 0;
  const env = new Episode({
    data,
    opponent: noop,
    horizon: 2,
    rewards: [{ reward: () => 2 }, { reward: () => -0.25 }],
    observers: [
      {
        reset() {
          resets++;
        },
      },
    ],
  });
  const initial = env.reset(spec);
  assert.equal(env.step(8).reward, 1.75);
  const t = env.step(8);
  assert.ok(t.truncated && !t.terminated);
  assert.equal(t.finalObservation?.frame, initial.frame + 2);
  assert.equal(t.observation.frame, initial.frame);
  assert.equal(resets, 2);
});
function environment(horizon = 10) {
  return new MacroEnv({
    data,
    layout,
    opponent: noop,
    horizon,
    gamma: 0.5,
    holdCadence: 4,
    rewards: [{ reward: () => 2 }],
  });
}
test('semi-MDP sums frame rewards, bootstraps cutoffs and reproduces seeded rollouts', () => {
  const env = environment();
  const rollout = () => collectLocalRollout(env, env.reset(spec), () => walk, 10);
  const a = rollout();
  assert.deepEqual(rollout(), a);
  const first = a.steps[0].transition;
  assert.equal(first.durationFrames, 1);
  assert.equal(first.discount, 0.5);
  assert.equal(first.reward, 2);
  assert.equal(first.finalObservation, null);
  const end = a.steps[9].transition;
  assert.ok(end.truncated && !end.terminated);
  assert.equal(end.durationFrames, 1);
  assert.equal(end.discount, 0.5);
  assert.notDeepEqual(end.finalObservation, end.next.observation);
  assert.deepEqual(end.next, a.steps[0].decision);
  const terminal = new MacroEnv({
    data,
    opponent: noop,
    horizon: 1,
    gamma: 0.8,
    terminate: () => true,
  });
  terminal.reset(spec);
  assert.throws(() => terminal.step({ ...walk, delayBucket: 9 }), /Illegal/);
  const t = terminal.step(walk);
  assert.ok(t.terminated && !t.truncated && t.finalObservation);
  assert.equal(t.discount, 0);
});
test('wire header, raw fingerprints, little endian fields, split frames and interleaved entity slots', async () => {
  const hello = makeHello(layout);
  const protocol = loadWorkerProtocolContract();
  const route = { workerId: 3, requestId: 0x1020304 };
  const greeting = encodePacket({ ...route, type: 'hello', hello }, layout);
  assert.equal(greeting.readUInt16LE(0), protocol.schemaVersion);
  assert.equal(greeting.readUInt16LE(2), protocol.packets.hello.id);
  assert.equal(greeting.readUInt32LE(12), greeting.length - 16);
  assert.equal(greeting.toString('hex', 16, 48), hello.actionsFingerprint);
  assert.deepEqual(decodePacket(greeting, layout), { ...route, type: 'hello', hello });
  assert.throws(
    () => checkHello(hello, { ...hello, workerProtocolFingerprint: 'bad' }),
    /fingerprint/,
  );
  assert.throws(() => checkHello(hello, { ...hello, blockIds: ['self'] }), /block/);
  assert.throws(() => checkHello(hello, { ...hello, observeForcedSpan: true }), /semantics/);
  const step = encodePacket(
    { ...route, type: 'step', actions: [{ envId: 7, macroId: 28, delayBucket: 5 }] },
    layout,
  );
  assert.equal(step.toString('hex', 4), '03000000040302010c00000001000000070000001c000500');
  const observation = allocateObservation(layout);
  observation.dense[29] = 1.5;
  observation.tokens[2] = -1;
  observation.validityMask[0] = 1;
  const transition = {
    envId: 7,
    macroMask: new Uint8Array(55).fill(1),
    delayMask: new Uint16Array(55).fill(0x8001),
    roundReset: true,
    forced: false,
    observation,
    reward: 1.25,
    durationFrames: 3,
    discount: 0.125,
    terminated: false,
    truncated: true,
    outcome: 'timeout' as const,
    finalObservation: { ...allocateObservation(layout), roundReset: true },
  };
  const reset: Packet = {
    ...route,
    type: 'reset',
    episodes: [{ envId: 7, spec: { seed: 123, opponent: '雪' } }],
  };
  assert.deepEqual(decodePacket(encodePacket(reset, layout), layout), reset);
  const telemetry = {
    simMs: 1.5,
    episodesCompleted: 1,
    wins: 0,
    losses: 0,
    meanDamageDealt: 10,
    meanDamageTaken: 20,
    fightingFrames: 2,
    damageDealt: 7,
    damageTaken: 8,
    advanceMs: 0.5,
    p1PlanMs: 0.25,
    oppPlanMs: 0.125,
    oppInferMs: 0.375,
  };
  const response: Packet = { ...route, type: 'stepResult', telemetry, transitions: [transition] };
  const ended = { ...transition, terminated: true, truncated: false, discount: 0 };
  for (const outcome of ['win', 'loss', 'draw', 'double-ko'] as const) {
    const complete: Packet = {
      ...response,
      telemetry: {
        ...telemetry,
        wins: Number(outcome === 'win'),
        losses: Number(outcome === 'loss'),
      },
      transitions: [{ ...ended, outcome }],
    };
    const encoded = encodePacket(complete, layout);
    assert.deepEqual(decodePacket(encoded, layout), complete);
    encoded[encoded.length - 1] = 9;
    assert.throws(() => decodePacket(encoded, layout), /outcome/);
  }
  assert.throws(() => encodePacket({ ...response, transitions: [ended] }, layout), /outcome/);
  for (const invalid of [undefined, new Uint8Array(55), new Uint16Array(54)]) {
    const delayMask = invalid as unknown as Uint16Array;
    assert.throws(
      () => encodePacket({ ...response, transitions: [{ ...transition, delayMask }] }, layout),
      /Invalid delay mask/,
    );
  }
  const bytes = encodePacket(response, layout);
  const start = 24 + 52 + 29 * 4 + 2 * 4;
  assert.equal(bytes.readFloatLE(start), 1.5);
  assert.equal(bytes.readInt32LE(start + 16), -1);
  assert.equal(bytes[start + 20], 1);
  assert.deepEqual(decodePacket(bytes, layout), response);
  assert.throws(
    () =>
      encodePacket(
        { ...response, transitions: [{ ...transition, finalObservation: null }] },
        layout,
      ),
    /transition/,
  );
  const stream = Buffer.concat([greeting, step, bytes]);
  const chunks = Array.from(stream, (_, i) => stream.subarray(i, i + 1));
  assert.deepEqual(await collect(readBinaryPackets(chunks)), [greeting, step, bytes]);
  await assert.rejects(collect(readBinaryPackets([step.subarray(0, -1)])), /Incomplete/);
});
test('pool requires negotiation and waits for all actor installs between rollouts', async () => {
  const versions: number[] = [];
  const workers = [0, 1].map((id) => {
    const env = environment(1);
    env.reset(spec);
    return new WorkerRuntime(id, new Map([[3, env]]), layout, undefined, (version, buffer) => {
      assert.equal(new Uint8Array(buffer)[0], version);
      versions.push(version);
    });
  });
  const pool = new WorkerPool(workers, layout);
  const actions = [{ envId: 3, ...walk }];
  await assert.rejects(pool.step(0, actions), /hello/);
  await pool.handshake();
  const pending = pool.updateActor(Uint8Array.of(1));
  await assert.rejects(pool.step(1, actions), /Invalid request/);
  assert.equal(await pending, 1);
  const step = pool.step(0, actions);
  await assert.rejects(pool.updateActor(Uint8Array.of(2)), /between rollouts/);
  const [t] = await step;
  assert.ok(t.truncated && t.finalObservation);
  assert.equal(t.reward, 2);
  await pool.updateActor(Uint8Array.of(2));
  assert.deepEqual(versions, [1, 1, 2, 2]);
  assert.equal(pool.actorVersion, 2);
});
test('env uses only approved dependencies', () =>
  checkImports('env', [
    'agents',
    'scenarios',
    'battle',
    'features',
    'macro',
    'contracts',
    'metrics',
  ]));

test('worker refuses a different recurrent configuration before accepting actions', () => {
  const env = environment();
  assert.throws(
    () =>
      new WorkerRuntime(0, new Map([[0, env]]), layout, {
        resetOnRound: false,
        observeForcedSpan: true,
      }),
    /semantics/,
  );
  assert.throws(() => new WorkerRuntime(0, new Map([[0, env]]), createLayout(['self'])), /layout/);
});

test('evaluation and owned replay playback reproduce the same input pairs and frame hashes', async () => {
  const { simulate, playerMetadata } = await import('../../ml/eval/match.ts');
  const replay = {
    player1: playerMetadata([], 0),
    player2: playerMetadata([], 1),
    randomSeed: seed,
    postPlayer: 1,
    stageId: 14,
    musicId: 43,
  };
  const policy = {
    arch: 'gru',
    featureVersion: 2,
    hiddenDim: 1,
    delay: 0,
    actionRepeat: 1,
    forward() {
      return {
        hNext: new Float32Array(1),
        dirLogits: new Float32Array(9),
        btnLogits: new Float32Array(6),
      };
    },
  };
  const args = {
    seed,
    maxFrames: 8,
    verify: true,
    combatStats: true,
    temp: 0,
    btnTemp: 1,
    oppTemp: 0,
    oppBtnTemp: 1,
  };
  const a = await simulate(args, replay, data, policy, policy);
  const b = await simulate({ ...args, ownedPlayback: true }, replay, data, policy, policy);
  assert.equal(a.rounds[0].frames, 8);
  assert.equal(a.hashes?.length, a.finalFrame + 1);
  assert.deepEqual(b, a);
});
