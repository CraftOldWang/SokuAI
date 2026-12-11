import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { HAND_SLOTS, MACRO_V4_ENV_DIM, MACRO_V4_SELF_DIM } from './features.mjs';
import { readBinaryPackets } from './read-binary-packets.mjs';

test('macro pipe reassembles split headers and large weight packets', async () => {
  const small = Buffer.from([3, 0, 0, 0, 5, 6, 7]);
  const large = Buffer.alloc(1_700_004, 149);
  large.writeUInt32LE(large.length - 4, 0);
  const bytes = Buffer.concat([small, large, small]);
  const fragments = [
    bytes.subarray(0, 1),
    bytes.subarray(1, 9),
    bytes.subarray(9, 81000),
    bytes.subarray(81000),
  ];
  const length = (chunk) => (chunk.length < 4 ? Infinity : 4 + chunk.readUInt32LE(0));
  const received = await Array.fromAsync(readBinaryPackets(Readable.from(fragments), length));
  assert.deepEqual(received, [small, large, small]);
  await assert.rejects(
    Array.fromAsync(readBinaryPackets(Readable.from([small.subarray(0, -1)]), length)),
    /Incomplete binary macro request/,
  );
});

function connection(args, threadCount, bodySize, signal, telemetry = false) {
  const entry = threadCount ? './rl-env-worker-pool.mjs' : './rl-env-worker-macro.mjs';
  const child = spawn(
    process.execPath,
    [
      fileURLToPath(new URL(entry, import.meta.url)),
      ...(threadCount ? [String(threadCount)] : []),
      ...args,
    ],
    { signal, stdio: ['pipe', 'pipe', 'inherit'] },
  );
  const exit = once(child, 'exit');
  const chunks = child.stdout[Symbol.asyncIterator]();
  let buffered = Buffer.alloc(0);
  async function read(size) {
    while (buffered.length < size) {
      const next = await chunks.next();
      if (next.done) throw Error('Truncated macro response');
      buffered = Buffer.concat([buffered, next.value]);
    }
    const result = buffered.subarray(0, size);
    buffered = buffered.subarray(size);
    return result;
  }
  function send(id, packet) {
    if (!threadCount) return child.stdin.write(packet);
    const header = Buffer.alloc(8);
    header.writeUInt32LE(id, 0);
    header.writeUInt32LE(packet.length, 4);
    child.stdin.write(Buffer.concat([header, packet]));
  }
  return {
    send,
    async receive() {
      const trailerSize = telemetry ? 80 : 0;
      function decode(packet, id) {
        const total = packet.readDoubleLE(4);
        const trailer = packet.subarray(16 + bodySize, 16 + bodySize + trailerSize);
        if (telemetry) {
          const values = Array.from({ length: 10 }, (_, i) => trailer.readDoubleLE(i * 8));
          assert.ok(values.every((value) => Number.isFinite(value) && value >= 0));
          assert.ok(Math.abs(total - values.slice(0, 8).reduce((a, b) => a + b, 0)) < 1e-9);
          assert.ok(Number.isInteger(values[8]));
          if (total === 0) assert.ok(values.every((value) => value === 0));
        }
        return [
          id,
          Buffer.concat([
            packet.subarray(16, 16 + bodySize),
            packet.subarray(16 + bodySize + trailerSize),
          ]),
        ];
      }
      if (threadCount) {
        const header = await read(8);
        const packet = await read(header.readUInt32LE(4));
        assert.equal(packet.length, 16 + bodySize + trailerSize + packet.readUInt32LE(12));
        return decode(packet, header.readUInt32LE(0));
      }
      const header = await read(16);
      const payload = await read(bodySize + trailerSize + header.readUInt32LE(12));
      return decode(Buffer.concat([header, payload]), 0);
    },
    async close() {
      if (child.exitCode === null) {
        send(0xffff_ffff, threadCount ? Buffer.alloc(0) : Buffer.from([3]));
        child.stdin.end();
      }
      assert.deepEqual(await exit, [0, null]);
    },
  };
}

function reset(config) {
  const json = Buffer.from(
    JSON.stringify({ envIndices: [0], configs: [{ gamma: 0.997, maxFrames: 180, ...config }] }),
  );
  const header = Buffer.alloc(5);
  header[0] = 1;
  header.writeUInt32LE(json.length, 1);
  return Buffer.concat([header, json]);
}

const model = (name) => `output/ml-models/${name}.json`;
const neural = (oppCharId, name) => ({ type: 'neural', oppCharId, modelPath: model(name) });
for (const generic of [false, true]) {
  test(
    `macro threads match process episode bytes (${generic ? 'Sakuya V2' : 'V4_3'})`,
    { timeout: 45000 },
    async (t) => {
      const own = generic ? 77 : MACRO_V4_SELF_DIM,
        env = generic ? 91 : MACRO_V4_ENV_DIM;
      const masks = (own + env + 3) * 4 + 4;
      const bodySize = masks + 110 + (generic ? 0 : 4 * HAND_SLOTS);
      const args = [
        '1',
        String(env),
        '--chars',
        generic ? '2,5' : '2,5,6',
        ...(generic ? ['--p1-char', '2'] : []),
      ];
      const pool = connection([...args, '--pipeline-telemetry'], 2, bodySize, t.signal, true);
      const processes = [
        connection(args, 0, bodySize, t.signal),
        connection([...args, '--pipeline-telemetry'], 0, bodySize, t.signal, true),
      ];
      const configs = generic
        ? [
            { seed: 9, oppChars: [5], opponent: neural(5, 'youmu_ppo_macro_v4_3_final') },
            {
              seed: 31,
              oppChars: [5],
              comboPool: 'output/analysis/combo-train-snapshots-sakuya.json',
            },
          ]
        : [
            { seed: 8, oppChars: [2], opponent: neural(2, 'sakuya_ppo_macro_v2_final') },
            {
              seed: 26,
              oppChars: [6],
              specialistPool: 'output/analysis/specialist-train-snapshots-v4-3-top10.json',
            },
          ];
      try {
        const frames = [0, 0];
        let packets = configs.map(reset);
        while (packets.some(Boolean)) {
          const active = packets.flatMap((packet, i) => (packet ? [i] : []));
          for (const id of active) {
            pool.send(id, packets[id]);
            processes[id].send(0, packets[id]);
          }
          const actual = new Map();
          for (const id of active) {
            const [workerId, body] = await pool.receive();
            assert.ok(active.includes(workerId) && !actual.has(workerId));
            actual.set(workerId, body);
          }
          for (const id of active) {
            const [, expected] = await processes[id].receive();
            assert.deepEqual(actual.get(id), expected, `worker ${id}, frame ${frames[id]}`);
            frames[id] += expected.readUInt16LE(masks - 4);
            if (expected.length > bodySize) {
              assert.equal(JSON.parse(expected.subarray(bodySize)).length, 1);
              packets[id] = null;
            } else {
              const macro = expected.subarray(masks, masks + 55).findIndex(Boolean);
              assert.ok(macro >= 0);
              const delay = [0, 1, 2, 3, 4, 5].find((i) => expected[masks + 55 + macro] & (1 << i));
              assert.notEqual(delay, undefined);
              packets[id] = Buffer.from([2, macro, delay]);
            }
          }
        }
        assert.ok(frames.every((frame) => frame > 0));
      } finally {
        await Promise.all([pool, ...processes].map((worker) => worker.close()));
      }
    },
  );
}
