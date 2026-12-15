import { once } from 'node:events';
import { createServer } from 'node:net';
import { setTimeout as wait } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { LiveRunner, neutralTick } from '../agents/neural/live.ts';
import { loadModel } from '../agents/neural/policy.ts';
import { loadMatchData } from '../battle/engine.ts';
import { playSession } from '../battle/live/client.ts';
import { encodeHello, encodeTick } from '../battle/live/wire.ts';

// Loopback lockstep peer for an offline smoke test. Fixed observations, no game engine.
async function mockBridge() {
  const tick = neutralTick();
  const server = createServer((socket) => {
    socket.setNoDelay();
    socket.on('error', () => socket.destroy());
    const send = () => {
      tick.seq++;
      if (tick.seq === 301) tick.frame.p1Wins = 2;
      socket.write(encodeTick(tick));
    };
    socket.write(encodeHello({ control: 0x83, side: 0, cap: 128 }));
    send();
    let received = 0;
    socket.on('data', (b) => {
      received += b.length;
      if (received === 19) {
        received = 0;
        send();
      }
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server;
}

async function main() {
  const { values } = parseArgs({
    options: {
      model: { type: 'string', default: 'models/youmu_ppo_macro_v5_3_final.json' },
      port: { type: 'string', default: process.env.SOKU_BRIDGE_PORT ?? '17023' },
      temp: { type: 'string', default: '0' },
      seed: { type: 'string' },
      'dry-run': { type: 'boolean' },
      once: { type: 'boolean' },
      lockstep: { type: 'boolean' },
      replay: { type: 'boolean' },
      help: { type: 'boolean' },
    },
  });
  if (values.help) {
    console.log(
      'node tools/play-live-soku.ts [--model PATH] [--port 17023] [--temp 0] [--seed N] [--once] [--dry-run | --lockstep | --replay]',
    );
    return;
  }
  if ([values.lockstep, values.replay, values['dry-run']].filter(Boolean).length > 1)
    throw Error('Select only one of --dry-run, --lockstep and --replay');
  const child = values.lockstep ? 'lockstep' : values.replay ? 'replay' : undefined;
  let port = Number(values.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw Error('Invalid TCP port');
  const [policy, data] = await Promise.all([
    loadModel(values.model),
    loadMatchData(Array.from({ length: 20 }, (_, i) => i)),
  ]);
  // Hello can be coalesced with tick 1. Prepare both possible seats and the lazy
  // PAT timing index before connecting, then discard the warm-up observations.
  const sampling = {
    temperature: Number(values.temp),
    seed: values.seed === undefined ? undefined : Number(values.seed),
  };
  const runners = [
    new LiveRunner(policy, data, 0, sampling),
    new LiveRunner(policy, data, 1, sampling),
  ];
  for (const runner of runners) runner.warmUp();
  const stop = new AbortController();
  process.once('SIGINT', () => stop.abort());
  process.once('SIGTERM', () => stop.abort());
  const mock = values['dry-run'] ? await mockBridge() : undefined;
  const address = mock?.address();
  if (address && typeof address === 'object') port = address.port;
  const retry = !mock && !child && !values.once;
  const times: number[] = [];
  let frames = 0,
    resets = 0;
  function report() {
    if (!times.length) return;
    times.sort((a, b) => a - b);
    const percentile = (p: number) => +times[Math.ceil(p * times.length) - 1].toFixed(3);
    console.log(
      JSON.stringify({
        ...sampling,
        frames,
        resets,
        samples: times.length,
        p50Ms: percentile(0.5),
        p95Ms: percentile(0.95),
        p99Ms: percentile(0.99),
        overBudget: times.filter((ms) => ms >= 16.6).length,
      }),
    );
    times.length = 0;
  }
  try {
    do {
      try {
        await playSession(
          {
            port,
            child,
            signal: stop.signal,
            onFrame(_seq, ms) {
              frames++;
              times.push(ms);
              if (times.length === 300) report();
            },
          },
          (hello) => {
            const mode = hello.control & 127;
            console.error(`soku_bridge v4 127.0.0.1:${port} mode=${mode} side=${hello.side}`);
            for (const runner of runners) runner.reset();
            return (tick, side) => {
              const result = runners[side].step(tick);
              if (result.reset && side === hello.side) resets++;
              return result.input;
            };
          },
        );
      } catch (error) {
        if (stop.signal.aborted) break;
        const code = (error as NodeJS.ErrnoException).code;
        if (!retry || !['ECONNREFUSED', 'ECONNRESET', 'EPIPE', 'ETIMEDOUT'].includes(code ?? ''))
          throw error;
        console.error(`soku_bridge ${code}, retrying`);
      }
      if (retry && !stop.signal.aborted) await wait(500);
    } while (retry && !stop.signal.aborted);
  } finally {
    report();
    mock?.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
