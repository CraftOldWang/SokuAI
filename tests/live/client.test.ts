import { migratedActor } from '../helpers/migrated-actor.ts';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer, type Socket } from 'node:net';
import test, { type TestContext } from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { playSession } from '../../battle/live/client.ts';
import {
  decodeTick,
  emptyTick,
  emptyExtObj,
  emptyExt2Obj,
  encodeHello,
  encodeInput,
  encodeTick,
} from '../../battle/live/wire.ts';
import { nearestCoverShot } from '../../macro/mechanics/myon.ts';
import {
  bridgeInput,
  LiveRunner,
  LiveStateAdapter,
  neutralTick,
} from '../../agents/neural/live.ts';
import { loadModel } from '../../agents/neural/policy.ts';
import { replayTick } from './replay.ts';

async function loopback(t: TestContext) {
  const server = createServer();
  t.after(() => server.close());
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const address = server.address();
  assert.ok(address && typeof address === 'object');
  const connection = once(server, 'connection').then(([socket]: Socket[]) => {
    t.after(() => socket.destroy());
    return socket;
  });
  return { port: address.port, connection };
}

test(
  'CLI controls P2 over fragmented TCP, resets on gaps and rounds, discards incomplete tick',
  { timeout: 30000 },
  async (t) => {
    const { port, connection } = await loopback(t);
    const model = migratedActor('models/youmu_ppo_macro_v5_3_final.json');
    const data = await loadMatchData();
    const state = startMatch(data);
    const reference = new LiveRunner(await loadModel(model), data, 1);
    const child = spawn(
      process.execPath,
      ['tools/play-live-soku.ts', '--once', '--model', model, '--port', String(port)],
      { windowsHide: true },
    );
    t.after(() => {
      if (child.exitCode === null) child.kill();
    });
    const done = once(child, 'close');
    let stdout = '',
      stderr = '';
    child.stdout.on('data', (b) => {
      stdout += b;
    });
    child.stderr.on('data', (b) => {
      stderr += b;
    });
    const socket = await Promise.race([
      connection,
      done.then(() => {
        throw Error(stderr);
      }),
    ]);
    const hello = encodeHello({ control: 0x81, side: 1, cap: 128 });
    socket.write(hello.subarray(0, 3));
    socket.write(hello.subarray(3));
    const replies: Buffer[] = [];
    socket.on('data', (b) => replies.push(b));
    const expected: Buffer[] = [];
    for (const seq of [0xffffffff, 0, 1, 4, 5, 6]) {
      const tick = replayTick(state, data, seq);
      if (seq === 5 || seq === 6) tick.frame.round++;
      expected.push(encodeInput(seq, reference.step(tick).input));
      const bytes = encodeTick(tick);
      socket.write(bytes.subarray(0, -1));
      socket.write(bytes.subarray(-1));
    }
    socket.end(encodeTick(replayTick(state, data, 7)).subarray(0, -1));
    assert.equal((await done)[0], 0, stderr);
    assert.deepEqual(Buffer.concat(replies), Buffer.concat(expected));
    const report = JSON.parse(stdout);
    assert.equal(report.frames, 6);
    assert.equal(report.resets, 3);
    assert.ok(report.p99Ms >= report.p95Ms && report.p95Ms >= report.p50Ms);
  },
);

test(
  'child handshake, observation silence and dual lockstep terminal EOF',
  { timeout: 10000 },
  async (t) => {
    for (const dual of [false, true]) {
      const { port, connection } = await loopback(t);
      const received: Buffer[] = [];
      const frames: number[] = [];
      const playback = playSession(
        {
          port,
          child: dual ? 'lockstep' : 'replay',
          onFrame: (seq) => frames.push(seq),
        },
        () => (_tick, side) => bridgeInput(side ? 0x2a : 0x15),
      );
      const socket = await connection;
      socket.on('data', (b) => received.push(b));
      const end = once(socket, 'end');
      socket.write(encodeHello({ control: dual ? 0x84 : 0x80, side: 0, cap: 128 }));
      socket.write(encodeTick(emptyTick(42)));
      if (dual) {
        const terminal = emptyTick(43);
        terminal.frame.p2Wins = 2;
        socket.write(encodeTick(terminal));
      } else socket.end();
      await Promise.all([playback, end]);
      assert.deepEqual(frames, [42]);
      const bytes = Buffer.concat(received);
      assert.equal(bytes.subarray(0, 4).toString(), dual ? 'RL3!' : 'REP2');
      assert.equal(
        bytes.subarray(4).toString('hex'),
        dual ? '534f4b5504000500060000002a000000ffff01010102' : '',
      );
    }
  },
);

test('live projection normalizes stalls and exits and clears history after match end', async () => {
  const adapter = new LiveStateAdapter(await loadMatchData());
  for (const [seq, phase] of [0, 1, 2, 3, 4, 5, 6, 7, 2].entries()) {
    const tick = neutralTick();
    tick.seq = seq;
    tick.frame.matchState = phase;
    const view = adapter.adapt(decodeTick(encodeTick(tick)));
    assert.equal(view.state.matchState, phase === 4 ? 3 : Math.min(phase, 5));
    if (seq === 8) assert.equal(view.reset, true);
  }
});

test('continuous live matches resume after exit with a new opponent or a rematch', async () => {
  const data = await loadMatchData([0, 5]);
  const policy = await loadModel(migratedActor('models/youmu_ppo_macro_v5_3_final.json'));
  const runner = new LiveRunner(policy, data, 1);
  let seq = 0;
  function frame(phase: number, opponent: number, controlled = 5) {
    const tick = neutralTick();
    tick.seq = seq++;
    tick.frame.matchState = phase;
    tick.frame.players[0].character = opponent;
    tick.frame.players[1].character = controlled;
    return tick;
  }
  assert.equal(runner.step(frame(2, 5)).reset, true);
  for (const opponent of [5, 0]) {
    for (const phase of [5, 6]) {
      const result = runner.step(frame(phase, 5, phase === 6 && opponent === 0 ? 255 : 5));
      assert.deepEqual(result.input, { x: 0, y: 0, buttons: 0 });
      assert.equal(result.action, undefined);
    }
    const tick = frame(2, opponent);
    const next = runner.step(tick);
    assert.equal(next.reset, true);
    assert.equal(next.view?.state.phaseFrame, 0);
    assert.deepEqual(next.input, new LiveRunner(policy, data, 1).step(tick).input);
    assert.equal(runner.step(frame(2, opponent)).reset, false);
  }
  assert.deepEqual(runner.step(frame(4, 0)).input, { x: 0, y: 0, buttons: 0 });
  assert.throws(() => runner.step(frame(2, 5, 0)), /Controlled side must be Youmu/);
});

test('causal hit history distinguishes counter openers, unknown followups and late counters', async () => {
  const adapter = new LiveStateAdapter(await loadMatchData());
  function observe(seq: number, hits: number, correction = 0, forced = 0) {
    const tick = emptyTick(seq);
    tick.frame.matchState = 2;
    for (const p of tick.frame.players) p.character = 5;
    tick.frame.players[0].hits = hits;
    tick.frame.players[0].damage = hits * 500;
    tick.frame.players[1].action = hits ? 50 : 0;
    tick.ext.players[0].correction = correction;
    tick.ext2.players[0].forcedCounterHits = forced;
    const v = adapter.adapt(tick);
    return [
      v.lastHitCounter[0],
      v.hitHistory[0].lastHitWasCounter,
      v.hitHistory[0].comboStartedOnCounter,
    ];
  }
  observe(1, 0, 0, 1);
  assert.deepEqual(observe(2, 1), [true, true, true]);
  observe(3, 0);
  assert.deepEqual(observe(4, 1, 32), [true, true, true]);
  assert.deepEqual(observe(5, 2, 32), [null, false, true]);
  assert.deepEqual(observe(6, 2, 32), [null, false, true]);
  assert.deepEqual(observe(7, 0), [null, false, false]);
  assert.deepEqual(observe(8, 1), [false, false, false]);
  assert.deepEqual(observe(9, 2, 32), [true, true, false]);
  assert.deepEqual(observe(11, 3, 32), [null, false, false]);
  adapter.reset();
  assert.deepEqual(observe(12, 4, 32), [null, false, false]);
});

test('Ext2 history, character tail and Myon parameters respect their transmitted lengths', async () => {
  const adapter = new LiveStateAdapter(await loadMatchData());
  const t = emptyTick(41);
  for (const p of t.frame.players) p.character = 5;
  const p = t.ext.players[1],
    x = t.ext2.players[1];
  p.tail[70] = 0xaa;
  p.tail[71] = 1;
  p.tailLen = 71;
  x.keyHistory[89] = 0x81;
  x.historySize = 93;
  x.historyStatus = 2;
  x.effectiveSkillLevel[9] = 0xff;
  t.ext.total = t.ext.sent = t.ext2.sent = [1, 4];
  // P1 null, P2 inactive, missing parameters, the real 899, then an 801.
  for (let i = 0; i < 5; i++) {
    const o = emptyExtObj(),
      extra = emptyExt2Obj();
    if (i) {
      extra.id = o.id = i;
      o.active = +(i > 1);
      o.action = i === 4 ? 801 : 899;
      o.frame = 30 + i;
      extra.collisionLimit = 1;
      extra.customDataCount = i >= 3 ? 3 : 0;
      extra.customData[3] = 8;
    }
    t.ext.objects.push(o);
    t.ext2.objects.push(extra);
  }
  const first = adapter.adapt(decodeTick(encodeTick(t)));
  const facts = first.plannerFacts(1);
  assert.equal(facts.youmu?.myon?.frame, 33);
  assert.equal(facts.youmu?.myon?.timer, 0);
  assert.equal(facts.history.length, 20);
  assert.equal(facts.history.at(-1), 0x81);
  assert.equal(facts.skills[9], 255);
  assert.equal(nearestCoverShot(first.state, 1).count, 0);
  t.seq++;
  p.tailLen = 72;
  x.historyStatus = x.historySize = 0;
  t.ext2.objects[4].customDataCount = 4;
  const second = adapter.adapt(decodeTick(encodeTick(t)));
  assert.deepEqual(second.plannerFacts(1).history, []);
  assert.equal(second.plannerFacts(1).youmu?.myon?.timer, 0x1aa);
  assert.equal(nearestCoverShot(second.state, 1).count, 1);
});
