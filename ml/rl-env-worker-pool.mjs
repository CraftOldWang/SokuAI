// 链路 4 · Python 与多个宏环境线程共享一条标准输入输出管道。每个请求和应答用小端 uint32 线程 ID、uint32 负载字节数封装。
import { Worker } from 'node:worker_threads';
import { loadMatchAssets } from '../battle/engine.mjs';
import { loadSharedTrainingPool } from '../analysis/pressure/training-snapshot-pool.mjs';
import { loadSharedModelSource, readPolicyWeights } from './policy-runtime.mjs';
import {
  ENV_DIM_V2,
  GENERIC_MACRO_ENV_DIM,
  MACRO_V5_ENV_DIM,
  MACRO_V5_SCHEMA,
} from './features.mjs';
import { readBinaryPackets } from './read-binary-packets.mjs';

// Each message has a little-endian uint32 worker ID and payload length.
// The payload is the macro worker packet, including its optional telemetry.
// The all-ones ID closes the pool.
const closeId = 0xffff_ffff;
const [countText, ...argv] = process.argv.slice(2);
const count = Number(countText);
if (!Number.isSafeInteger(count) || count < 1 || count >= closeId)
  throw Error('Invalid macro worker count');
const preloadFlag = argv.indexOf('--preload');
const preload = preloadFlag === -1 ? [] : JSON.parse(argv.splice(preloadFlag, 2)[1]);
const charFlag = argv.indexOf('--chars');
const schemaFlag = argv.indexOf('--macro-schema');
const defaultEnvDim =
  schemaFlag !== -1 && argv[schemaFlag + 1] === MACRO_V5_SCHEMA
    ? MACRO_V5_ENV_DIM
    : argv.includes('--p1-char')
      ? GENERIC_MACRO_ENV_DIM
      : ENV_DIM_V2;
const envDim = argv[1] && !argv[1].startsWith('--') ? Number(argv[1]) : defaultEnvDim;
const chars =
  charFlag !== -1
    ? argv[charFlag + 1]?.split(',').map(Number)
    : envDim === ENV_DIM_V2
      ? [5]
      : Array.from({ length: 20 }, (_, i) => i);
const assets = await loadMatchAssets(chars);
const models = new Map(),
  pools = new Map();
function cached(cache, key, load) {
  if (!cache.has(key)) cache.set(key, load());
  return cache.get(key);
}
function resource(kind, path, options) {
  if (kind === 'model') return cached(models, path, () => loadSharedModelSource(path));
  if (kind === 'pool')
    return cached(pools, JSON.stringify([path, options]), () =>
      loadSharedTrainingPool(path, options),
    );
  throw Error(`Unexpected macro worker resource ${kind}`);
}
for (const args of preload) await resource(...args);

const workers = [],
  exits = [],
  busy = new Uint8Array(count);
let closing = false,
  failed = false;
let actorBuffer,
  actorPending = 0,
  actorCopyMs = 0;
function acknowledgeWeights() {
  const reply = Buffer.alloc(17);
  reply.writeUInt32LE(closeId, 0);
  reply.writeUInt32LE(9, 4);
  reply[8] = 5;
  reply.writeDoubleLE(actorCopyMs, 9);
  process.stdout.write(reply);
}

// 只在所有线程空闲时写 actor。首次把模型和 SharedArrayBuffer 发给各线程，收齐确认后应答；后续直接覆盖同一块权重内存。
function updateWeights(packet) {
  if (busy.some(Boolean) || actorPending || packet[0] !== 5) {
    throw Error('Actor weights can only change between rollouts');
  }
  const { model, bytes } = readPolicyWeights(packet.subarray(1));
  if (model) {
    if (actorBuffer) throw Error('Actor weights already initialized');
    actorBuffer = new SharedArrayBuffer(bytes.length);
  }
  if (actorBuffer?.byteLength !== bytes.length) throw Error('Actor weight size mismatch');
  const started = performance.now();
  new Uint8Array(actorBuffer).set(bytes);
  actorCopyMs = performance.now() - started;
  if (model) {
    actorPending = count;
    for (const worker of workers) worker.postMessage({ kind: 'actor', model, buffer: actorBuffer });
  } else {
    acknowledgeWeights();
  }
}
function closeWhenIdle(id) {
  if (closing && !busy[id]) workers[id].postMessage({ kind: 'close' });
}
function fail(error) {
  if (failed) return;
  failed = true;
  process.exitCode = 1;
  console.error(error);
  process.stdin.destroy();
  for (const worker of workers) void worker.terminate();
}

for (let id = 0; id < count; id++) {
  const worker = new Worker(new URL('./rl-env-worker-macro.mjs', import.meta.url), {
    argv,
    workerData: { id, assets },
    stdout: true,
  });
  worker.stdout.on('data', (chunk) => process.stderr.write(chunk));
  workers.push(worker);
  exits.push(
    new Promise((resolve) =>
      worker.once('exit', (code) => {
        if (code !== 0 || !closing) fail(Error(`Macro worker ${id} exited with code ${code}`));
        resolve();
      }),
    ),
  );
  worker.on('error', fail);
  worker.on('message', async (message) => {
    try {
      const { kind, path, options } = message;
      if (kind === 'actor-ready') {
        if (!actorPending) throw Error('Unexpected actor initialization acknowledgement');
        if (--actorPending === 0) acknowledgeWeights();
        return;
      }
      if (kind === 'reply') {
        process.stdout.write(message.payload);
        busy[id] = 0;
        closeWhenIdle(id);
        return;
      }
      const data = await resource(kind, path, options);
      worker.postMessage({ kind: 'resource', id: message.id, data });
    } catch (error) {
      fail(error);
    }
  });
}
process.stdout.on('error', fail);

try {
  for await (const frame of readBinaryPackets(process.stdin, (chunk) =>
    chunk.length < 8 ? Infinity : 8 + chunk.readUInt32LE(4),
  )) {
    const id = frame.readUInt32LE(0),
      length = frame.length - 8;
    // 全 1 的 ID 留给池控制：空包关闭，非空包更新权重。普通 ID 在上一条请求应答前不能再次派发。
    if (id === closeId) {
      if (!length) break;
      updateWeights(frame.subarray(8));
      continue;
    }
    if (id >= count || busy[id] || actorPending || length === 0)
      throw Error(`Invalid request for macro worker ${id}`);
    const packet = Uint8Array.from(frame.subarray(8));
    busy[id] = 1;
    workers[id].postMessage({ kind: 'request', packet }, [packet.buffer]);
  }
  closing = true;
  for (let id = 0; id < count; id++) closeWhenIdle(id);
} catch (error) {
  fail(error);
}
await Promise.all(exits);
