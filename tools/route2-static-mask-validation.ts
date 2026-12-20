import assert from 'node:assert/strict';
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import type { BattleState, Side } from '../battle/types.ts';
import { installSimulatorSpy } from './static-mask-spy.ts';
import { staticMaskSourceSha256 } from './static-mask-provenance.ts';

const rivals: Record<number, string> = {
  0: 'reimu',
  2: 'sakuya',
  6: 'remilia',
  7: 'yuyuko',
  13: 'iku',
};
const modelDirectory = new URL('../models/', import.meta.url);
const youmuModel = 'youmu_ppo_macro_v5_3_final.json';
const batchDirectory = resolve('output/route2/bench/static_mask');
const temperature = 0.55;

const {
  positionals: [operation],
  values,
} = parseArgs({
  allowPositionals: true,
  options: {
    character: { type: 'string' },
    count: { type: 'string', default: '20000' },
    shard: { type: 'string', default: '0' },
    seed: { type: 'string', default: '48100' },
    directory: { type: 'string', default: batchDirectory },
    partial: { type: 'boolean' },
  },
});
const character = Number(values.character);
const count = Number(values.count);
const shard = Number(values.shard);
const firstSeed = Number(values.seed) + 100_000 * shard + 1000 * character;
assert(rivals[character], 'Choose one rival character ID');
assert(Number.isSafeInteger(firstSeed) && firstSeed >= 0 && firstSeed <= 0x7fff_ffff);
assert(Number.isSafeInteger(count) && count > 0);
assert(
  ['collect', 'dump', 'score', 'live'].includes(operation),
  'Choose collect, dump, score or live',
);
await mkdir(values.directory, { recursive: true });
const file = (suffix: string) =>
  resolve(values.directory, `${rivals[character]}-${shard}.${suffix}`);

const spy = operation === 'score' || operation === 'live' ? installSimulatorSpy() : undefined;
const sourceSha256 = spy && (await staticMaskSourceSha256());
const { loadMatchData, replayStepper, copy, advance } = await import('../battle/engine.ts');
const { isOnGround } = await import('../battle/queries/index.ts');
const { makeRng } = await import('../agents/random.ts');
const { startYoumuDeckMatch, selectDecks } = await import('../scenarios/decks/index.ts');
const { extractMacroMasks } = await import('../macro/planner/generic.ts');
const { MACRO_NAMES, DELAY_COUNT } = await import('../macro/vocabulary.ts');
const { MATCH_PHASE } = await import('../battle/constants/common.ts');
const matches = [
  { characters: [5, character] as const, side: 1 as Side },
  { characters: [character, 5] as const, side: 0 as Side },
];
const data = await loadMatchData([5, character]);
function fresh(seed: number, side: Side) {
  const { characters } = matches.find((match) => match.side === side)!;
  const decks = selectDecks(
    data,
    { characters, deckPolicy: 'mainstream' },
    makeRng(seed ^ 0x342562),
  );
  return startYoumuDeckMatch(data, seed, { owned: true }, characters[1], decks, characters[0]);
}

// Save actual input pairs so later planner revisions can rescore the exact same states.
// A replay row includes the step index and the full forecast delay mask. Its nonzero
// entries also define the forecast legal macro set.
type Tape = {
  seed: number;
  side: Side;
  inputs: string;
  decisions: [step: number, delayMask: string, chosen: number][];
};

async function collect() {
  const { createAgent } = await import('../agents/neural/policy.ts');
  const forecastPath = file('tape.jsonl');
  await writeFile(forecastPath, '', { flag: 'wx' });
  const [youmu, rival] = await loadPolicies();
  let decisions = 0;
  let frames = 0;
  const started = performance.now();
  for (let seed = firstSeed; decisions < count; seed++) {
    const side = (seed % 2) as Side;
    const state = fresh(seed, side);
    const tick = replayStepper(state, data);
    const youmuPlayer = createAgent(youmu, {
      data,
      side: (1 - side) as Side,
      rng: makeRng(seed ^ 0xa32e),
      temp: temperature,
    });
    const tape: Tape = { seed, side, inputs: '', decisions: [] };
    const inputs: number[] = [];
    const rivalPlayer = createAgent(rival, {
      data,
      side,
      rng: makeRng(seed ^ 0xb454),
      temp: temperature,
      lazyMask: rival.skipForcedObservation,
      onMacro(_, state, chosen) {
        if (decisions >= count) return;
        const { delayMask } = extractMacroMasks(state, side, { data, charId: character });
        assert(delayMask[chosen], 'Forecast policy selected a macro outside its full mask');
        tape.decisions.push([
          inputs.length / 2,
          Buffer.copyBytesFrom(delayMask).toString('base64'),
          chosen,
        ]);
        decisions++;
      },
    });
    for (
      let frame = 0;
      frame < 8_000 && state.matchState === MATCH_PHASE.FIGHTING && decisions < count;
      frame++
    ) {
      const y = youmuPlayer.word(state, frame);
      const r = rivalPlayer.word(state, frame);
      const p1 = side === 0 ? r : y,
        p2 = side === 0 ? y : r;
      inputs.push(p1, p2);
      tick(p1, p2);
    }
    frames += inputs.length / 2;
    const words = Buffer.allocUnsafe(inputs.length * 2);
    for (let i = 0; i < inputs.length; i++) words.writeUInt16LE(inputs[i], i * 2);
    tape.inputs = words.toString('base64');
    await appendFile(forecastPath, JSON.stringify(tape) + '\n');
    console.error(
      `${rivals[character]} shard ${shard} seed ${seed} decisions ${decisions}/${count}, ${frames} frames, ${((performance.now() - started) / 1000).toFixed(1)} s`,
    );
  }
}

async function loadPolicies() {
  const { loadModel } = await import('../agents/neural/policy.ts');
  const [youmu, rival] = await Promise.all([
    loadModel(fileURLToPath(new URL(youmuModel, modelDirectory))),
    loadModel(
      fileURLToPath(
        new URL(`${rivals[character]}_ppo_macro_v3_4_normal_final.json`, modelDirectory),
      ),
    ),
  ]);
  assert.equal(youmu.charId, 5);
  assert.equal(rival.charId, character);
  assert.equal(rival.macroSchema, 'generic-macro-v3');
  return [youmu, rival] as const;
}

async function* states(): AsyncGenerator<{
  state: BattleState;
  side: Side;
  bits: Uint16Array;
  chosen: number;
  seed: number;
}> {
  const tapes = (await readFile(file('tape.jsonl'), 'utf8')).trim().split('\n');
  for (const line of tapes) {
    const { seed, side, inputs, decisions } = JSON.parse(line) as Tape;
    const words = Buffer.from(inputs, 'base64');
    const state = fresh(seed, side);
    const tick = replayStepper(state, data);
    let frame = 0;
    for (const [index, bits, chosen] of decisions) {
      assert(index >= frame && index * 4 < words.length);
      for (; frame < index; frame++)
        tick(words.readUInt16LE(frame * 4), words.readUInt16LE(frame * 4 + 2));
      yield {
        state,
        side,
        bits: new Uint16Array(Uint8Array.from(Buffer.from(bits, 'base64')).buffer),
        chosen,
        seed,
      };
    }
  }
}

async function dump() {
  const { extractBattleFacts } = await import('../macro/planner/static/facts.ts');
  const lines = [];
  for await (const { state, side, bits, chosen } of states()) {
    lines.push(JSON.stringify({ f: extractBattleFacts(state, side, data), b: [...bits], chosen }));
  }
  await writeFile(file('facts.jsonl'), lines.join('\n') + '\n');
}

function scenario(state: BattleState, side: Side, chosen: number) {
  const p = state.players[side];
  const action = p.actionId;
  if (
    (chosen >= 21 && chosen <= 27) ||
    chosen === 51 ||
    chosen === 52 ||
    chosen === 54 ||
    (action >= 50 && action < 200) ||
    (action >= 220 && action < 230) ||
    (action >= 600 && action < 700)
  )
    return 'techBeCard';
  if (action >= 300 && action < 600)
    return p.collisionType !== 0 && p.collisionType !== 3 ? 'postContactCancel' : 'otherAttack';
  return isOnGround({ state, data }, p) ? 'groundNeutral' : 'airNeutral';
}

function maskMetrics() {
  return {
    states: 0,
    truePositive: 0,
    trueNegative: 0,
    falsePositive: 0,
    falseNegative: 0,
    matchingDelayMasks: 0,
  };
}
type MaskMetrics = ReturnType<typeof maskMetrics>;
function addMask(metrics: MaskMetrics, forecast: Uint16Array, staticBits: Uint16Array) {
  metrics.states++;
  for (let m = 0; m < MACRO_NAMES.length; m++) {
    if (forecast[m] && staticBits[m]) {
      metrics.truePositive++;
      if (forecast[m] === staticBits[m]) metrics.matchingDelayMasks++;
    } else if (forecast[m]) metrics.falseNegative++;
    else if (staticBits[m]) metrics.falsePositive++;
    else metrics.trueNegative++;
  }
}

function verifySpy() {
  assert(spy);
  const state = fresh(firstSeed, 1);
  spy.watch(() => copy(state));
  spy.watch(() => advance(state, 0, 0, data));
  assert.equal(spy.counts['engine.ts:copy'], 1, 'Copy spy positive control');
  assert.equal(spy.counts['engine.ts:advance'], 1, 'Advance spy positive control');
  for (const name of Object.keys(spy.counts)) spy.counts[name] = 0;
}
function requireNoSimulation() {
  assert(spy);
  for (const [name, calls] of Object.entries(spy.counts))
    assert.equal(calls, 0, `Static planner called ${name} ${calls} time(s)`);
}

type Examples = {
  seed: number;
  side: Side;
  frame: number;
  forecast: number;
  static: number;
  prevWord: number;
  collision: number;
  hitstop: number;
  pose: number;
  poseFrame: number;
  sequence: number;
}[];
async function score() {
  verifySpy();
  const { genericStaticMask } = await import('../macro/planner/static/generic.ts');
  const total = maskMetrics();
  const scenarios: Record<string, MaskMetrics> = {};
  const disagreements: Record<string, { count: number; examples: Examples }> = {};
  const seeds: number[] = [];
  for await (const { state, side, bits, chosen, seed } of states()) {
    if (seeds.at(-1) !== seed) seeds.push(seed);
    if (total.states % 257 === 0)
      assert.deepEqual(
        extractMacroMasks(state, side, { data, charId: character }).delayMask,
        bits,
        'Deterministic replay did not reproduce the saved forecast mask',
      );
    const { macroMask, delayMask, plans } = spy!.watch(() => genericStaticMask(state, side, data));
    assert.equal(delayMask.length, MACRO_NAMES.length);
    for (let m = 0; m < MACRO_NAMES.length; m++) {
      assert.equal(Boolean(macroMask[m]), Boolean(delayMask[m]));
      for (let b = 0; b < DELAY_COUNT; b++)
        assert.equal(Boolean(plans[m]?.[b]), Boolean(delayMask[m] & (1 << b)));
    }
    const bucket = scenario(state, side, chosen);
    addMask(total, bits, delayMask);
    addMask((scenarios[bucket] ??= maskMetrics()), bits, delayMask);
    const p = state.players[side];
    for (let m = 0; m < MACRO_NAMES.length; m++) {
      if (bits[m] === delayMask[m]) continue;
      const error = !bits[m] ? 'FP' : !delayMask[m] ? 'FN' : 'delay';
      const key = [error, MACRO_NAMES[m], p.actionId, p.positionY > 0 ? 'air' : 'ground'].join('/');
      const row = (disagreements[key] ??= { count: 0, examples: [] });
      row.count++;
      if (row.examples.length < 3)
        row.examples.push({
          seed,
          side,
          frame: state.frame,
          forecast: bits[m],
          static: delayMask[m],
          prevWord: p.prevWord,
          collision: p.collisionType,
          hitstop: p.hitstop,
          pose: p.poseId,
          poseFrame: p.poseFrame,
          sequence: p.sequenceId,
        });
    }
  }
  const result = {
    character,
    shard,
    total,
    scenarios,
    disagreements,
    seeds,
    simulatorCalls: spy!.counts,
    sourceSha256,
  };
  assert.deepEqual(await staticMaskSourceSha256(), sourceSha256, 'Planner changed during score');
  await writeFile(file('score.json'), JSON.stringify(result, null, 2) + '\n');
  if (!values.partial)
    assert.equal(total.states, count, 'Forecast tape reached the requested decision count');
  requireNoSimulation();
  console.log(JSON.stringify({ character, shard, total, scenarios }));
}

function outcomes() {
  return { chosen: 0, committed: 0, commandRejected: 0, interrupted: 0, pending: 0 };
}
type Outcomes = ReturnType<typeof outcomes>;
async function live() {
  verifySpy();
  const { createAgent } = await import('../agents/neural/policy.ts');
  const [youmu, rival] = await loadPolicies();
  const total = outcomes();
  const perMacro: Record<string, Outcomes> = {};
  const scenarios: Record<string, Outcomes> = {};
  const failureCases: Record<string, { count: number; examples: unknown[] }> = {};
  const started = performance.now();
  let frames = 0;
  const seeds: number[] = [];
  for (let seed = firstSeed; total.chosen < count; seed++) {
    seeds.push(seed);
    const side = (seed % 2) as Side;
    const state = fresh(seed, side);
    const tick = replayStepper(state, data);
    const youmuPlayer = createAgent(youmu, {
      data,
      side: (1 - side) as Side,
      rng: makeRng(seed ^ 0xa32e),
      temp: temperature,
    });
    let active:
      | {
          macro: number;
          bucket: string;
          delay: number;
          frame: number;
          startAction: number;
          startPose: number;
        }
      | undefined;
    const increment = (metric: keyof Outcomes, macro: number, bucket: string) => {
      total[metric]++;
      (perMacro[MACRO_NAMES[macro]] ??= outcomes())[metric]++;
      (scenarios[bucket] ??= outcomes())[metric]++;
    };
    const rivalPlayer = spy!.watch(() =>
      createAgent(rival, {
        data,
        side,
        rng: makeRng(seed ^ 0xb454),
        temp: temperature,
        lazyMask: rival.skipForcedObservation,
        opponentPlannerMode: 'static',
        onMacro(_, state, macro, delay) {
          assert(!active, 'Unsettled previous macro before the next decision');
          const bucket = scenario(state, side, macro);
          const p = state.players[side];
          active = {
            macro,
            bucket,
            delay,
            frame: state.frame,
            startAction: p.actionId,
            startPose: p.poseId,
          };
          increment('chosen', macro, bucket);
        },
        onMacroOutcome(_, state, outcome) {
          assert(active, 'Macro outcome had no tracked frozen policy selection');
          assert.equal(outcome.macroId, active.macro);
          assert.equal(outcome.delayBucket, active.delay);
          const status = outcome.committed
            ? 'committed'
            : outcome.interruptReason === 'command-rejected'
              ? 'commandRejected'
              : 'interrupted';
          increment(status, active.macro, active.bucket);
          if (status !== 'committed') {
            const key = [status, MACRO_NAMES[active.macro], active.startAction].join('/');
            const row = (failureCases[key] ??= { count: 0, examples: [] });
            row.count++;
            if (row.examples.length < 3)
              row.examples.push({
                ...active,
                side,
                seed,
                reason: outcome.interruptReason,
                finalAction: state.players[side].actionId,
                finalFrame: state.frame,
              });
          }
          active = undefined;
        },
      }),
    );
    let frame = 0;
    for (
      ;
      frame < 8_000 && state.matchState === MATCH_PHASE.FIGHTING && total.chosen < count;
      frame++
    ) {
      const y = youmuPlayer.word(state, frame);
      const r = spy!.watch(() => rivalPlayer.word(state, frame));
      tick(side === 0 ? r : y, side === 0 ? y : r);
    }
    frames += frame;
    if (state.matchState !== MATCH_PHASE.FIGHTING) spy!.watch(() => rivalPlayer.word(state, frame));
    // A trajectory can end mid-command. Preserve pending counts separately.
    if (active) increment('pending', active.macro, active.bucket);
    requireNoSimulation();
    console.error(
      `${rivals[character]} shard ${shard} seed ${seed} decisions ${total.chosen}/${count}, ${frames} frames, ${((performance.now() - started) / 1000).toFixed(1)} s`,
    );
  }
  assert.equal(
    total.chosen,
    total.committed + total.commandRejected + total.interrupted + total.pending,
  );
  assert.deepEqual(
    await staticMaskSourceSha256(),
    sourceSha256,
    'Planner changed during execution validation',
  );
  await writeFile(
    file('live.json'),
    JSON.stringify(
      {
        character,
        shard,
        total,
        scenarios,
        perMacro,
        failureCases,
        frames,
        seeds,
        simulatorCalls: spy!.counts,
        sourceSha256,
      },
      null,
      2,
    ) + '\n',
  );
  console.log(JSON.stringify({ character, shard, total, scenarios }));
}

try {
  if (operation === 'collect') await collect();
  if (operation === 'dump') await dump();
  if (operation === 'score') await score();
  if (operation === 'live') await live();
} finally {
  spy?.dispose();
}
