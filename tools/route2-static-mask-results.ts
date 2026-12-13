import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { staticMaskSourceSha256 } from './static-mask-provenance.ts';

const root = 'output/route2/bench/static_mask';
const { values } = parseArgs({
  options: {
    corpus: { type: 'string', default: resolve(root, 'corpus') },
    live: { type: 'string', default: resolve(root, 'execution') },
    output: { type: 'string', default: resolve(root, 'validation.json') },
    'score-shards': { type: 'string', default: '3' },
    'live-shards': { type: 'string', default: '3' },
  },
});
const rivals = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const minimumStates = 100_000;
const gates = { jaccard: 0.95, delayAgreement: 0.93, executionSuccess: 0.98 };
const scoreShards = Number(values['score-shards']);
const liveShards = Number(values['live-shards']);
assert(Number.isSafeInteger(scoreShards) && scoreShards > 0);
assert(Number.isSafeInteger(liveShards) && liveShards > 0);

function zeros() {
  return {
    states: 0,
    truePositive: 0,
    trueNegative: 0,
    falsePositive: 0,
    falseNegative: 0,
    matchingDelayMasks: 0,
  };
}
function noOutcomes() {
  return { chosen: 0, committed: 0, commandRejected: 0, interrupted: 0, pending: 0 };
}
type MaskCounts = ReturnType<typeof zeros>;
type ExecutionCounts = ReturnType<typeof noOutcomes>;
interface Score {
  character: number;
  shard: number;
  total: MaskCounts;
  scenarios: Record<string, MaskCounts>;
  simulatorCalls: Record<string, number>;
  seeds: number[];
  sourceSha256: Record<string, string>;
}
interface Live {
  character: number;
  shard: number;
  total: ExecutionCounts;
  scenarios: Record<string, ExecutionCounts>;
  simulatorCalls: Record<string, number>;
  frames: number;
  seeds: number[];
  sourceSha256: Record<string, string>;
}

function merge<T extends Record<string, number>>(target: T, source: T) {
  for (const name in target) {
    const key = name as Extract<keyof T, string>;
    target[key] = (target[key] + source[key]) as T[typeof key];
  }
}
function group<T extends Record<string, number>>(
  lhs: Record<string, T>,
  rhs: Record<string, T>,
  zero: () => T,
) {
  for (const [key, row] of Object.entries(rhs)) merge((lhs[key] ??= zero()), row);
}
const fraction = (n: number, d: number) => (d ? n / d : null);
function row(masks: MaskCounts, execution: ExecutionCounts) {
  const { truePositive, trueNegative, falsePositive, falseNegative, matchingDelayMasks } = masks;
  const union = truePositive + falsePositive + falseNegative;
  const settled = execution.chosen - execution.pending;
  assert.equal(settled, execution.committed + execution.commandRejected + execution.interrupted);
  return {
    ...masks,
    jaccard: fraction(truePositive, union),
    falsePositiveRate: fraction(falsePositive, falsePositive + trueNegative),
    falseNegativeRate: fraction(falseNegative, falseNegative + truePositive),
    delayAgreement: fraction(matchingDelayMasks, union),
    delayAgreementShared: fraction(matchingDelayMasks, truePositive),
    execution: {
      ...execution,
      successRate: fraction(execution.committed, settled),
    },
  };
}

async function read<T>(file: string) {
  return JSON.parse(await readFile(file, 'utf8')) as T;
}
type Row = ReturnType<typeof row>;
const total = zeros();
const execution = noOutcomes();
const scenarios: Record<string, MaskCounts> = {};
const executionScenarios: Record<string, ExecutionCounts> = {};
const byCharacter: Record<string, Row> = {};
const byCharacterScenario: Record<string, Record<string, Row>> = {};
const simulatorCalls: Record<string, number> = {};
const forecastSeeds: Record<string, number[]> = {};
const executionSeeds: Record<string, number[]> = {};
const executionFrames: Record<string, number> = {};
const sourceSha256 = await staticMaskSourceSha256();
for (const [rival, character] of Object.entries(rivals)) {
  const charMasks = zeros();
  const charExecution = noOutcomes();
  const charScenarios: Record<string, MaskCounts> = {};
  const charExecutionScenarios: Record<string, ExecutionCounts> = {};
  const seeds = new Set<number>();
  const liveSeeds = new Set<number>();
  let frames = 0;
  for (let shard = 0; shard < Math.max(scoreShards, liveShards); shard++) {
    const phaseResults: (Score | Live)[] = [];
    if (shard < scoreShards) {
      const score = await read<Score>(resolve(values.corpus, `${rival}-${shard}.score.json`));
      for (const seed of score.seeds) {
        assert(!seeds.has(seed), `Repeated trajectory seed for ${rival}: ${seed}`);
        seeds.add(seed);
      }
      merge(charMasks, score.total);
      group(charScenarios, score.scenarios, zeros);
      phaseResults.push(score);
    }
    if (shard < liveShards) {
      const live = await read<Live>(resolve(values.live, `${rival}-${shard}.live.json`));
      for (const seed of live.seeds) {
        assert(!liveSeeds.has(seed), `Repeated execution seed for ${rival}: ${seed}`);
        liveSeeds.add(seed);
      }
      frames += live.frames;
      merge(charExecution, live.total);
      group(charExecutionScenarios, live.scenarios, noOutcomes);
      phaseResults.push(live);
    }
    for (const result of phaseResults) {
      assert.equal(result.character, character);
      assert.equal(result.shard, shard);
      assert.deepEqual(
        result.sourceSha256,
        sourceSha256,
        `Different planner revision for ${rival} shard ${shard}`,
      );
      assert(Object.keys(result.simulatorCalls).length > 0, 'Missing simulator spy results');
      for (const [name, count] of Object.entries(result.simulatorCalls))
        simulatorCalls[name] = (simulatorCalls[name] ?? 0) + count;
    }
  }
  forecastSeeds[rival] = [...seeds];
  executionSeeds[rival] = [...liveSeeds];
  executionFrames[rival] = frames;
  merge(total, charMasks);
  merge(execution, charExecution);
  group(scenarios, charScenarios, zeros);
  group(executionScenarios, charExecutionScenarios, noOutcomes);
  byCharacter[rival] = row(charMasks, charExecution);
  byCharacterScenario[rival] = Object.fromEntries(
    Object.entries(charScenarios).map(([name, result]) => [
      name,
      row(result, charExecutionScenarios[name] ?? noOutcomes()),
    ]),
  );
}

const overall = row(total, execution);
const byScenario = Object.fromEntries(
  Object.entries(scenarios).map(([name, result]) => [
    name,
    row(result, executionScenarios[name] ?? noOutcomes()),
  ]),
);
const failures: string[] = [];
if (overall.states < minimumStates) failures.push(`Expected at least ${minimumStates} real states`);
if (overall.execution.chosen < minimumStates)
  failures.push(`Expected at least ${minimumStates} live selections`);
if (Object.values(simulatorCalls).some((count) => count !== 0))
  failures.push('Simulator spy recorded a static-path call');
const groups: Record<string, Row> = {
  overall,
  ...byCharacter,
  ...byScenario,
};
// Also enforce the four requested scenarios within each rival's own sample.
const requiredScenarios = ['groundNeutral', 'airNeutral', 'postContactCancel', 'techBeCard'];
for (const [character, rows] of Object.entries(byCharacterScenario)) {
  for (const scenario of requiredScenarios) {
    const name = character + '/' + scenario;
    if (rows[scenario]) groups[name] = rows[scenario];
    else failures.push(`Missing scenario ${name}`);
  }
}
for (const [group, result] of Object.entries(groups)) {
  for (const [metric, minimum] of Object.entries(gates)) {
    const value =
      metric === 'jaccard'
        ? result.jaccard
        : metric === 'delayAgreement'
          ? result.delayAgreement
          : result.execution.successRate;
    if (value === null || value < minimum)
      failures.push(
        `${group} ${metric} ${value === null ? 'unavailable' : (100 * value).toFixed(3) + '%'} (minimum ${100 * minimum}%)`,
      );
  }
}
const result = {
  minimumStates,
  rollout: {
    temperature: 0.55,
    deckPolicy: 'mainstream',
    sides: 'both',
    youmu: 'models/youmu_ppo_macro_v5_3_final.json',
    rivals: Object.keys(rivals).map((name) => `models/${name}_ppo_macro_v3_4_normal_final.json`),
    forecastSeeds,
    executionSeeds,
    executionFrames,
  },
  methodology: {
    decisionStates:
      'One recording per forecast frozen rival policy selection in real matches versus frozen neural Youmu. Replay verifies saved forecast masks at regular intervals.',
    scenarios:
      'Tech, border escape or card selections and defensive or card actions take precedence. Remaining attacks split by recorded contact. The grounded query divides the remaining neutral states.',
    jaccard:
      'Intersection over union pooled across decisions. False-positive rate uses forecast-illegal slots and false-negative rate uses forecast-legal slots.',
    delayAgreement:
      'Identical delay bitfields on the legal union. A secondary rate uses the shared legal macros as denominator.',
    execution:
      'Live selected macro commits divided by settled selections. Command rejects and interruptions both count as failures. Episodes ending with an outcome still pending are shown separately.',
  },
  metrics: { overall, byCharacter, byScenario, byCharacterScenario },
  simulatorCalls,
  gate: { passed: failures.length === 0, thresholds: gates, groups: Object.keys(groups), failures },
};
await writeFile(values.output, JSON.stringify({ ...result, sourceSha256 }, null, 2) + '\n');
console.log(JSON.stringify({ overall, byCharacter, byScenario, gate: result.gate }, null, 2));
process.exitCode = failures.length ? 1 : 0;
