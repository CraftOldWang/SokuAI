// V4.1 整场实战评测入口。
// 读取旧排行榜选取对手，按种子和场数运行对局。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, readFile } from 'node:fs/promises';
import { availableParallelism } from 'node:os';
import { basename } from 'node:path';
import { mainstreamDeck } from '../ml/youmu-decks.mjs';
import { loadMatchData } from '../battle/engine.mjs';

const output = 'output/analysis/ppo-macro-v4-1-combat';
const stem = 'youmu_ppo_macro_v4_1';
const allround = 'youmu_ppo_macro_v3_allround1_final';
const humanopp = 'youmu_ppo_macro_v3_humanopp1_final';
const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
const leaderboard = await json('output/analysis/model-leaderboard.json');
const boardMatches = (model) => leaderboard.models.find((row) => row.model === model).bo3.opponents;
const controls = boardMatches(allround);
const label = (entry) => basename(entry.source, '.json').split('-vs-').at(-1);
const common = boardMatches(humanopp).filter((entry) =>
  controls.some((control) => label(control) === label(entry)),
);
const reference = await Promise.all(
  controls.map(async (entry) => ({ key: label(entry), ...(await json(entry.source)) })),
);
const humanReference = await Promise.all(
  common.map(async (entry) => ({ key: label(entry), ...(await json(entry.source)) })),
);
assert.equal(
  reference.reduce((sum, row) => sum + row.matches, 0),
  100,
);
assert.equal(
  humanReference.reduce((sum, row) => sum + row.matches, 0),
  90,
);

const rivals = {
  'sakuya-final': ['sakuya_ppo_macro_v1_final', 2],
  'remilia-best': ['remilia_ppo_macro_v1_best', 6],
  'remilia-final': ['remilia_ppo_macro_v1_final', 6],
  'allround1-final': [allround, 5],
};
const data = await loadMatchData([2, 5, 6]);
const modelOf = (id) => inferenceModelPath(id);
const rivalCases = Object.entries(rivals).map(([key, [id, char]]) => ({
  key,
  opponent: modelOf(id),
  difficulty: null,
  matches: 10,
  deckMode: 'auto',
  decks: [mainstreamDeck(data, 5, 0), mainstreamDeck(data, char, 0)],
  temp: 0.6,
  btnTemp: 0.6,
  oppTemp: 0.6,
  oppBtnTemp: 0.6,
  maxFramesPerRound: 20000,
}));
const cases = [
  ...['best', 'final'].flatMap((checkpoint) => {
    const model = checkpoint === 'best' ? stem : stem + '_final';
    return [
      ...reference.map((row) => ({ ...row, suite: 'standard' })),
      ...rivalCases.map((row) => ({ ...row, suite: 'rivals' })),
    ].map((row) => ({ ...row, checkpoint, model }));
  }),
  ...reference.map((row) => ({
    ...row,
    suite: 'standard',
    checkpoint: 'allround1',
    model: allround,
  })),
  ...humanReference.map((row) => ({
    ...row,
    suite: 'standard',
    checkpoint: 'humanopp1',
    model: humanopp,
  })),
  ...rivalCases
    .filter((row) => ['sakuya-final', 'remilia-final'].includes(row.key))
    .map((row) => ({ ...row, suite: 'rivals', checkpoint: 'allround1', model: allround })),
];
await mkdir(output, { recursive: true });

const firstSeed = Number(process.argv[3] ?? 1);
const lastSeed = Number(process.argv[4] ?? 19);
assert.ok(
  [firstSeed, lastSeed].every(
    (seed) => Number.isInteger(seed) && seed % 2 === 1 && seed >= 1 && seed <= 19,
  ),
);
const seedStarts = Array.from({ length: 10 }, (_, i) => i * 2 + 1).filter(
  (seed) => seed >= firstSeed && seed <= lastSeed,
);
if (process.argv[5] === 'reverse') seedStarts.reverse();
const jobs = seedStarts.flatMap((seed) =>
  cases
    .filter((row) => seed <= row.matches)
    .map((row) => ({ row, seed, count: Math.min(2, row.matches - seed + 1) })),
);
async function evaluate({ row, seed, count }) {
  const out = `${output}/${row.checkpoint}-${row.suite}-${row.key}-${seed}.json`;
  try {
    const previous = await json(out);
    assert.equal(previous.completeMatches, count);
    assert.deepEqual(
      previous.matchResults.map((match) => match.seed),
      Array.from({ length: count }, (_, i) => seed + i),
    );
    assert.ok(previous.matchResults.every((match) => match.combatAudit && match.neutralCounts));
    return;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const foe =
    row.difficulty === null
      ? ['--opponent', row.opponent]
      : row.opponent === 'lua'
        ? ['--difficulty', row.difficulty]
        : ['--script-id', row.opponent];
  const flags = [
    '--model',
    modelOf(row.model),
    '--mode',
    'full-match',
    '--matches',
    count,
    '--seed',
    seed,
    '--temp',
    row.temp,
    '--btn-temp',
    row.btnTemp ?? 1,
    '--opp-temp',
    row.oppTemp ?? 0.5,
    '--opp-btn-temp',
    row.oppBtnTemp ?? 0.8,
    '--deck',
    row.deckMode,
    '--p1-deck',
    row.decks[0].join(','),
    '--p2-deck',
    row.decks[1].join(','),
    '--max-frames',
    row.maxFramesPerRound ?? row.matchFrameLimit,
    '--match-frame-limit',
    row.matchFrameLimit ?? 25000,
    '--audit',
    '--neutral',
    '--out',
    out,
    ...foe,
  ];
  await new Promise((done, fail) => {
    const proc = spawn(
      process.execPath,
      ['--import', './analysis/pressure/pressure-engine.mjs', 'ml/eval-bot.mjs', ...flags],
      { stdio: ['ignore', 'inherit', 'inherit'], windowsHide: true },
    );
    proc.on('error', fail);
    proc.on('exit', (code) => (code === 0 ? done() : fail(Error(`${out} exited with ${code}`))));
  });
  console.log(`Complete ${out}`);
}

const workers = Number(process.argv[2] ?? Math.min(12, availableParallelism()));
assert.ok(Number.isInteger(workers) && workers > 0);
let errors = 0;
await Promise.all(
  Array.from({ length: workers }, async () => {
    while (jobs.length) {
      try {
        await evaluate(jobs.shift());
      } catch (error) {
        console.error(error);
        errors++;
      }
    }
  }),
);
assert.equal(errors, 0, 'Failed BO3 jobs');
