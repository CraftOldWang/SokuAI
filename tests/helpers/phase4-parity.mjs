import assert from 'node:assert/strict';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { loadMacroModel } from '../../agents/neural/loader.ts';
import { NeuralFrameAgent } from '../../agents/neural/neural-agent.ts';
import { MacroEnv, buildOpponent, WorkerRuntime, serveWorker } from '../../env/index.ts';
import { createLayout } from '../../features/index.ts';

const data = await loadMatchData(),
  opponent = await buildOpponent({ type: 'noop' });
if (process.argv[2] === 'cutoff') {
  const layout = createLayout(['self', 'actions']);
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  initial.players[1].hp = 100;
  const env = new MacroEnv({ data, opponent, layout, horizon: 7, gamma: 1, retainFrames: false });
  env.reset({ kind: 'drill', seed: 11, initial });
  await serveWorker(new WorkerRuntime(3, new Map([[7, env]]), layout), process.stdin, (packet) =>
    process.stdout.write(packet),
  );
} else if (process.argv[2] === 'worker') {
  const layout = createLayout(['self', 'actions', 'projectiles']);
  const env = new MacroEnv({
    data,
    opponent,
    layout,
    horizon: 2,
    gamma: 0.5,
    rewards: [{ reward: () => 2 }],
  });
  env.reset({ kind: 'match', seed: 11 });
  await serveWorker(new WorkerRuntime(3, new Map([[7, env]]), layout), process.stdin, (packet) =>
    process.stdout.write(packet),
  );
} else {
  const backend = await loadMacroModel(process.argv[2]);
  const { layout, semantics } = backend.options;
  const agentLog = [],
    envLog = [];
  const agent = new NeuralFrameAgent(
    {
      reset(s) {
        agentLog.push(null);
        backend.reset(s);
      },
      infer(o) {
        const output = backend.infer(o);
        agentLog.push({
          dense: Array.from(o.dense),
          tokens: Array.from(o.tokens),
          macro: Array.from(output.macroLogits),
          delay: Array.from(output.delayLogits(28)),
        });
        // Drive a known KO so both paths cover intermission and a second round.
        const macroLogits = new Float32Array(output.macroLogits.length);
        macroLogits[28] = 1;
        return { macroLogits, delayLogits: new Float32Array(output.delayLogits(28).length) };
      },
    },
    { layout, semantics },
  );
  agent.reset({ data, side: 0, charId: 5, seed: 1 });
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  initial.players[1].hp = 1;
  let last;
  const env = new MacroEnv({
    data,
    layout,
    semantics,
    horizon: 1800,
    gamma: 1,
    opponent,
    recurrent: {
      reset() {
        envLog.push(null);
      },
      observe(o, forced) {
        envLog.push({ dense: Array.from(o.dense), tokens: Array.from(o.tokens), forced });
      },
    },
    observers: [
      {
        onFrame({ before, after, inputs }) {
          last = after;
          assert.equal(agent.step(before), inputs[0]);
        },
      },
    ],
  });
  let d = env.reset({ kind: 'drill', initial, seed: 1 });
  const first = d.round;
  for (let i = 0; i < 30 && d.round === first; i++)
    d = env.step({
      macroId: d.masks.macroMask[28] ? 28 : d.masks.macroMask.indexOf(1),
      delayBucket: 0,
    }).next;
  assert.notEqual(d.round, first);
  assert.equal(d.roundReset, true);
  agent.step(last);
  assert.equal(d.resetRecurrent, semantics.resetOnRound);
  assert.deepEqual(
    agentLog.map((x) => x && [x.dense, x.tokens]),
    envLog.map((x) => x && [x.dense, x.tokens]),
  );
  console.log(JSON.stringify(agentLog.map((x, i) => x && { ...x, forced: envLog[i].forced })));
}
