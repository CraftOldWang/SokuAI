// V4.2 整场实战评测入口。
// 沿用旧版对手配置，按检查点、套件和种子保存批次。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { loadMatchData } from './pressure/pressure-engine.mjs';
const { main } = await import('../ml/eval-bot.mjs');
const { mainstreamDeck } = await import('../ml/youmu-decks.mjs');

export const root = 'output/analysis';
export const directory = root + '/ppo-macro-v4-2-combat';
export const modelOf = (id) => inferenceModelPath(id);
export const rivals = {
  'sakuya-final': ['sakuya_ppo_macro_v1_final', 2],
  'remilia-best': ['remilia_ppo_macro_v1_best', 6],
  'remilia-final': ['remilia_ppo_macro_v1_final', 6],
  'allround1-final': ['youmu_ppo_macro_v3_allround1_final', 5],
  'yuyuko-best': ['yuyuko_ppo_macro_v1', 7],
  'reimu-final': ['reimu_ppo_macro_v1_final', 0],
  'iku-bc': ['iku_bc_macro_v1', 13],
  'iku-final': ['iku_ppo_macro_v1_final', 13],
  'v4-1-final': ['youmu_ppo_macro_v4_1_final', 5],
};
const audited = ['sakuya-final', 'remilia-final', 'yuyuko-best', 'iku-bc', 'iku-final'];
const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
const [lane, lanes] = process.argv.slice(2).map(Number);
assert.ok(Number.isInteger(lane) && lane >= 0 && lane < lanes);
const data = await loadMatchData([0, 2, 5, 6, 7, 13]);
const prior = await json(root + '/ppo-macro-v4-1-report.json');
const board = await json(root + '/model-leaderboard.json');
const controls = board.models.find((row) => row.model === rivals['allround1-final'][0]).bo3
  .opponents;
const standard = await Promise.all(
  controls.map(async ({ source }) => {
    const key = basename(source, '.json').split('-vs-').at(-1);
    const row = await json(source);
    const historical = await json(root + '/full-match-v4-1-best-vs-' + key + '.json');
    assert.deepEqual(row.decks, historical.decks, key);
    assert.deepEqual(
      row.matchResults.map((r) => r.seed),
      historical.matchResults.map((r) => r.seed),
      key,
    );
    return { ...historical, key, suite: 'standard' };
  }),
);
const matchup = Object.entries(rivals).map(([key, [id, char]]) => ({
  key,
  suite: 'rivals',
  opponent: modelOf(id),
  difficulty: null,
  deckMode: 'auto',
  matches: 10,
  decks: [mainstreamDeck(data, 5, 0), mainstreamDeck(data, char, 0)],
  temp: 0.6,
  btnTemp: 0.6,
  oppTemp: 0.6,
  oppBtnTemp: 0.6,
  maxFramesPerRound: 20000,
  matchFrameLimit: 25000,
}));
for (const [id, char] of Object.values(rivals))
  assert.equal((await json(modelOf(id))).charId ?? 5, char, id);
const cases = ['best', 'final'].flatMap((checkpoint) =>
  [...standard, ...matchup].map((row) => ({
    ...row,
    checkpoint,
    model: modelOf('youmu_ppo_macro_v4_2' + (checkpoint === 'final' ? '_final' : '')),
  })),
);
for (const [checkpoint, model] of [
  ['v41-final', 'youmu_ppo_macro_v4_1_final'],
  ['v41-best', 'youmu_ppo_macro_v4_1'],
  ['allround1', 'youmu_ppo_macro_v3_allround1_final'],
]) {
  const keys = checkpoint === 'v41-final' ? audited : ['sakuya-final', 'remilia-final'];
  cases.push(
    ...matchup
      .filter((row) => keys.includes(row.key))
      .map((row) => ({ ...row, checkpoint, model: modelOf(model) })),
  );
}
assert.equal(
  standard.reduce((sum, row) => sum + row.matches, 0),
  100,
);
assert.ok(prior.combat);
await mkdir(directory, { recursive: true });
const jobs = cases
  .sort(
    (a, b) =>
      Number(a.suite === 'standard') - Number(b.suite === 'standard') ||
      Number(!audited.includes(a.key)) - Number(!audited.includes(b.key)),
  )
  .flatMap((row) => Array.from({ length: row.matches / 5 }, (_, i) => ({ row, seed: i * 5 + 1 })));
let failures = 0;
for (const [index, { row, seed }] of jobs.entries()) {
  if (index % lanes !== lane) continue;
  const out = directory + '/' + [row.checkpoint, row.suite, row.key, seed].join('-') + '.json';
  let previous;
  try {
    previous = await json(out);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const record = audited.includes(row.key) || row.key === 'sakuya';
  if (previous) {
    assert.deepEqual(
      previous.matchResults.map((r) => r.seed),
      Array.from({ length: 5 }, (_, i) => seed + i),
    );
    assert.ok(
      previous.matchResults.every((r) => r.neutralCounts && (!record || r.inputPairs?.length)),
    );
    if (previous.matchResults.every((r) => r.neutralCounts.projectile)) continue;
  }
  const foe =
    row.difficulty === null
      ? ['--opponent', row.opponent]
      : row.opponent === 'lua'
        ? ['--difficulty', row.difficulty]
        : ['--script-id', row.opponent];
  try {
    await main(
      [
        '--model',
        row.model,
        '--mode',
        'full-match',
        '--matches',
        '5',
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
        row.maxFramesPerRound,
        '--match-frame-limit',
        row.matchFrameLimit ?? 25000,
        '--audit',
        '--neutral',
        '--projectile-neutral',
        '--out',
        out,
        ...(record ? ['--record-inputs'] : []),
        ...foe,
      ].map(String),
    );
    console.log('Complete', out);
  } catch (error) {
    console.error(out, error);
    failures++;
  }
}
assert.equal(failures, 0, 'Failed BO3 batches');
