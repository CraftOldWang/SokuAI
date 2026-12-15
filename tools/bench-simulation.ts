/** 用同一套对局并排计时 JS、Wasm SIMD 和固定输入推进，逐帧校验双方的按键。 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { decodeMacroModel } from '../agents/neural/loader.ts';
import { NeuralFrameAgent } from '../agents/neural/neural-agent.ts';
import { loadMatchData, initializeReplay, fingerprint } from '../battle/engine.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { advanceFrame, borrowedFrame, contextFor } from '../env/match.ts';
import { playerMetadata } from '../ml/eval/match.ts';
import { mainstreamDeck } from '../scenarios/decks/index.ts';
import { inputPath } from '../scenarios/snapshots/provenance.ts';
import { prepareLinear8 } from '../agents/neural/linear-simd.ts';

const { values: v } = parseArgs({
  options: {
    model: { type: 'string' },
    rival: { type: 'string', multiple: true },
    out: { type: 'string' },
    seed: { type: 'string', default: '906041' },
    frames: { type: 'string', default: '2800' },
    rounds: { type: 'string', default: '4' },
    planner: { type: 'string', default: 'static' },
  },
});
const frames = Number(v.frames),
  rounds = Number(v.rounds),
  seed = Number(v.seed),
  planner = v.planner;
if (
  !v.model ||
  !v.rival?.length ||
  !v.out ||
  ![frames, rounds, seed].every((n) => Number.isSafeInteger(n) && n > 0) ||
  (planner !== 'forecast' && planner !== 'static')
)
  throw Error('Expected --model --rival --out and positive budgets');
if (!prepareLinear8(new Float32Array(64), new Float32Array(8), 8)) throw Error('SIMD unavailable');
function pair(path: string) {
  const raw = readFileSync(inputPath(path));
  const source = JSON.parse(raw.toString('utf8'));
  const prior = process.env.SOKU_WASM_SIMD;
  try {
    process.env.SOKU_WASM_SIMD = '0';
    const js = decodeMacroModel(source);
    process.env.SOKU_WASM_SIMD = '1';
    const simd = decodeMacroModel(source);
    return {
      js,
      simd,
      id: js.options.charId ?? 5,
      hash: createHash('sha256').update(raw).digest('hex'),
    };
  } finally {
    if (prior === undefined) delete process.env.SOKU_WASM_SIMD;
    else process.env.SOKU_WASM_SIMD = prior;
  }
}
const hero = pair(v.model);
const results = [];
const median = (xs: number[]) => {
  const a = xs.slice().sort((a, b) => a - b);
  return (a[Math.floor(a.length / 2)] + a[Math.floor((a.length - 1) / 2)]) / 2;
};
for (const path of v.rival) {
  const rival = pair(path),
    data = await loadMatchData([hero.id, rival.id]);
  const replay = {
    player1: playerMetadata(mainstreamDeck(data, hero.id), 0, hero.id),
    player2: playerMetadata(mainstreamDeck(data, rival.id), 1, rival.id),
    stageId: 14,
    musicId: 43,
    postPlayer: 1,
    randomSeed: seed,
  };
  type Mode = 'js' | 'simd' | 'engine';
  const run = (mode: Mode, limit: number, tape?: Uint16Array) => {
    const runtime = new LocalSimulatorRuntime(initializeReplay(replay, data, {}), data);
    let view = borrowedFrame(runtime);
    const output = new Uint16Array(2 * limit);
    const agents =
      mode === 'engine'
        ? []
        : [hero, rival].map(
            (x) =>
              new NeuralFrameAgent(x[mode].fork(), {
                temperature: 0.55,
                youmuPlannerMode: 'static',
                opponentPlannerMode: planner,
              }),
          );
    agents.forEach((a, i) => a.reset(contextFor(view, i === 0 ? 0 : 1, data, seed)));
    let ticks = 0,
      fighting = 0;
    const start = performance.now();
    while (ticks < limit && view.matchState !== MATCH_PHASE.MATCH_END) {
      const i = ticks * 2;
      const left = tape ? tape[i] : agents[0].step(view),
        right = tape ? tape[i + 1] : agents[1].step(view);
      const active = view.matchState === MATCH_PHASE.FIGHTING;
      const inputs: [number, number] = active ? [left, right] : [0, 0];
      output[i] = inputs[0];
      output[i + 1] = inputs[1];
      view = advanceFrame(runtime, view, inputs, agents, [], undefined, (x) =>
        borrowedFrame(runtime, x),
      ).after;
      ticks++;
      if (active) fighting++;
    }
    const ms = performance.now() - start;
    return { mode, ticks, fighting, ms, output, hash: fingerprint(view.state, true) };
  };
  for (const mode of ['js', 'simd'] as const) run(mode, Math.min(frames, 1400));
  const reference = run('js', frames);
  const times = { js: [] as number[], simd: [] as number[], engine: [] as number[] };
  const inputSha256 = createHash('sha256').update(reference.output).digest('hex');
  for (let i = 0; i < rounds; i++) {
    const order: Mode[] = i % 2 ? ['engine', 'simd', 'js'] : ['js', 'simd', 'engine'];
    for (const mode of order) {
      const sample = run(mode, frames, mode === 'engine' ? reference.output : undefined);
      assert.equal(sample.ticks, reference.ticks);
      assert.equal(sample.hash, reference.hash);
      assert.deepEqual(sample.output, reference.output);
      times[mode].push(sample.ms);
    }
  }
  const fps = Object.fromEntries(
    Object.entries(times).map(([k, values]) => [k, (1000 * reference.ticks) / median(values)]),
  );
  const record = {
    rival: path,
    modelSha256: rival.hash,
    ticks: reference.ticks,
    fighting: reference.fighting,
    fingerprint: reference.hash,
    inputSha256,
    times,
    fps,
    speedup: fps.simd / fps.js,
  };
  results.push(record);
  console.log(JSON.stringify(record));
}
writeFileSync(
  v.out,
  JSON.stringify(
    {
      node: process.version,
      v8: process.versions.v8,
      planner,
      model: v.model,
      modelSha256: hero.hash,
      rounds,
      frames,
      seed,
      results,
    },
    null,
    2,
  ) + '\n',
  { flag: 'wx' },
);
