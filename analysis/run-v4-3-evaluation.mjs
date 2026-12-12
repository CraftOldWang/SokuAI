// V4.3 历史评测入口。
// 组织整场对局、专项基准和压制对照组。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { auditCombat, currentAudit } from './forensic-v4-3.mjs';

const root = 'output/analysis/';
export const work = root + 'ppo-macro-v4-3-evaluation/';
export const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
export const read = (name) =>
  json((name === 'pressure-benchmark-baseline' ? 'benchmarks/held-out/' : root) + name + '.json');
export const hash = async (file) =>
  createHash('sha256')
    .update(await readFile(file))
    .digest('hex');
export const model = (id) => inferenceModelPath(id);
export const models = {
  best: model('youmu_ppo_macro_v4_3'),
  final: model('youmu_ppo_macro_v4_3_final'),
  v42: model('youmu_ppo_macro_v4_2_final'),
};
export const pressureControls = {
  v42: models.v42,
  'v41-best': model('youmu_ppo_macro_v4_1'),
  'v41-final': model('youmu_ppo_macro_v4_1_final'),
  allround1: model('youmu_ppo_macro_v3_allround1_final'),
};
export const prior = await read('ppo-macro-v4-2-report');
export const original = ['sakuya-final', 'remilia-best', 'remilia-final', 'allround1-final'];
export const legacy = ['sakuya-final', 'remilia-final', 'yuyuko-best', 'iku-bc', 'iku-final'];
export const common = Object.keys((await read('ppo-macro-v4-1-report')).combat.humanopp1.standard);
export const v2 = {
  'sakuya-v2': ['sakuya_ppo_macro_v2_final', 2],
  'yuyuko-v2': ['yuyuko_ppo_macro_v2_final', 7],
  'reimu-v2': ['reimu_ppo_macro_v2_final', 0],
  'remilia-v2': ['remilia_ppo_macro_v2_final', 6],
  'iku-v2': ['iku_ppo_macro_v2', 13],
  'iku-boss': ['iku_ppo_macro_v1_final', 13],
};

export async function write(file, value) {
  await writeFile(file + '.tmp', JSON.stringify(value) + '\n');
  await rename(file + '.tmp', file);
}

export async function cases() {
  const { loadMatchData } = await import('./pressure/pressure-engine.mjs');
  const { mainstreamDeck } = await import('../ml/youmu-decks.mjs');
  const data = await loadMatchData([0, 2, 5, 6, 7, 13]);
  const decks = (char) => [mainstreamDeck(data, 5, 0), mainstreamDeck(data, char, 0)];
  const neural = (opponent, char) => ({
    opponent,
    oppChar: char,
    difficulty: null,
    deckMode: 'auto',
    decks: decks(char),
    matches: 10,
    temp: 0.6,
    btnTemp: 0.6,
    oppTemp: 0.6,
    oppBtnTemp: 0.6,
    maxFramesPerRound: 20000,
    matchFrameLimit: 25000,
  });
  const rows = [];
  const add = (id, suite, key, row) => rows.push({ ...row, id, suite, key, model: models[id] });
  assert.equal(
    await hash(model('remilia_ppo_macro_v1')),
    await hash(model('remilia_ppo_macro_v1_best')),
  );
  for (const [key, [name, char]] of Object.entries(v2))
    for (const id of ['best', 'final', 'v42']) add(id, 'v2', key, neural(model(name), char));
  for (const id of ['best', 'final']) {
    for (const key of new Set([...original, ...legacy])) {
      if (key === 'iku-final') continue; // Identical to the V2 suite boss on all settings.
      const row = prior.combat.final.rivals[key];
      add(id, 'legacy', key, {
        ...row,
        opponent: key === 'remilia-best' ? model('remilia_ppo_macro_v1') : row.opponent,
      });
    }
    for (const [key, row] of Object.entries(prior.combat.final.standard)) {
      add(id, 'standard', key, row);
      if (row.difficulty === null)
        add(id, 'standard-06', key, { ...row, btnTemp: 0.6, oppTemp: 0.6, oppBtnTemp: 0.6 });
    }
    add(id, 'direct', 'v42', neural(models.v42, 5));
  }
  add('best', 'direct', 'final', neural(models.final, 5));
  assert.deepEqual(prior.combat.final.rivals['iku-final'].decks, decks(13));
  return rows;
}

export const batch = (row, seed) => work + [row.id, row.suite, row.key, seed].join('-') + '.json';
export const matches = (row) => Array.from({ length: row.matches / 5 }, (_, i) => i * 5 + 1);

async function combat(lane, lanes) {
  await import('./pressure/pressure-engine.mjs');
  const { main } = await import('../ml/eval-bot.mjs');
  const jobs = (await cases()).flatMap((row) => matches(row).map((seed) => ({ row, seed })));
  const failures = [];
  for (const [index, { row, seed }] of jobs.entries()) {
    if (index % lanes !== lane) continue;
    const out = batch(row, seed);
    try {
      await evaluateBatch(main, row, seed, out);
    } catch (error) {
      failures.push(out);
      console.error(out, error);
    }
  }
  assert.deepEqual(failures, [], 'Failed BO3 batches');
}

async function evaluateBatch(main, row, seed, out) {
  const record = row.suite === 'v2' || row.suite === 'legacy';
  const audit = work + 'audit-' + out.split('/').at(-1);
  const refreshAudit = async (chunk) => {
    const current = await json(audit).catch((error) => {
      if (error.code !== 'ENOENT') throw error;
      return [];
    });
    if (current.length === 5 && current.every(currentAudit)) return;
    await write(audit, await auditCombat(chunk));
  };
  let previous;
  try {
    previous = await json(out);
    assert.equal(previous.matchResults.length, 5);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  if (previous) {
    if (record) await refreshAudit(previous);
    return;
  }
  const foe =
    row.difficulty === null
      ? ['--opponent', row.opponent]
      : row.opponent === 'lua'
        ? ['--difficulty', row.difficulty]
        : ['--script-id', row.opponent];
  await main(
    [
      '--model',
      row.model,
      '--mode',
      'full-match',
      '--matches',
      5,
      '--seed',
      seed,
      '--owned-playback',
      '--temp',
      row.temp,
      '--btn-temp',
      row.btnTemp,
      '--opp-temp',
      row.oppTemp,
      '--opp-btn-temp',
      row.oppBtnTemp,
      '--deck',
      row.deckMode,
      '--p1-deck',
      row.decks[0].join(','),
      '--p2-deck',
      row.decks[1].join(','),
      '--max-frames',
      row.maxFramesPerRound,
      '--match-frame-limit',
      row.matchFrameLimit,
      '--audit',
      '--neutral',
      '--projectile-neutral',
      '--out',
      out + '.partial',
      ...(record ? ['--record-inputs'] : []),
      ...foe,
    ].map(String),
  );
  await rename(out + '.partial', out);
  if (record) await refreshAudit(await json(out));
  console.log('Complete', out);
}

async function capability(kind) {
  const paths = [models.best, models.final].map((p) => resolve(p));
  const base = await read(kind + '-benchmark-v4-2');
  const prior = await read(kind + '-benchmark-v4-1');
  const out = resolve(work + kind);
  const evaluator = await import(
    './' + kind + '/eval-' + (kind === 'tech-catch' ? 'tech' : kind) + '-benchmark.mjs'
  );
  let report;
  if (kind === 'combo') {
    report = await evaluator.run(paths, { save: false, pinned: base.snapshots, audit: true });
  } else {
    await evaluator.run(
      kind === 'pressure'
        ? {
            paths,
            out,
            baselinePath: resolve(root + kind + '-benchmark-v4-2.json'),
            humanBandsPath: resolve('benchmarks/baselines/human-elo-pressure-bands.json'),
          }
        : { modelPaths: paths, out },
    );
    report = await json(out + '.json');
  }
  for (const key of [
    'snapshots',
    'heldSets',
    'heldReplays',
    'seed',
    'horizon',
    'version',
    'protocol',
  ]) {
    assert.deepEqual(report[key], base[key], kind + '.' + key);
    assert.deepEqual(report[key], prior[key], kind + '.' + key);
  }
  if (kind === 'pressure')
    assert.deepEqual(report.snapshots, (await read('pressure-benchmark-baseline')).snapshots);
  for (const [i, path] of paths.entries()) report.models[i].sha256 = await hash(path);
  await write(work + kind + '-verified.json', report);
}

async function pressureControlRuns() {
  const evaluator = await import('./pressure/eval-pressure-benchmark.mjs');
  const base = await read('pressure-benchmark-v4-2');
  const out = resolve(work + 'pressure-controls');
  const paths = Object.values(pressureControls).map((p) => resolve(p));
  await evaluator.run({ paths, out, baselinePath: resolve(root + 'pressure-benchmark-v4-2.json') });
  const report = await json(out + '.json');
  for (const key of ['snapshots', 'seed', 'horizon', 'version', 'protocol'])
    assert.deepEqual(report[key], base[key], key);
  for (const [index, id] of Object.keys(pressureControls).entries()) {
    report.models[index].sha256 = await hash(paths[index]);
    const old = prior.benchmarks[id === 'v42' ? 'final' : id].pressure;
    const current = report.models[index].pressure;
    for (const key of ['n', 'spiritDamage', 'hit', 'counter', 'catches', 'activated', 'stuffed'])
      assert.equal(current[key], old[key], id + '/' + key);
  }
  await write(work + 'pressure-controls-verified.json', report);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve('analysis/run-v4-3-evaluation.mjs')) {
  await mkdir(work, { recursive: true });
  const [mode, arg, lanes] = process.argv.slice(2);
  if (mode === 'combat') await combat(Number(arg), Number(lanes));
  else if (mode === 'pressure-controls') await pressureControlRuns();
  else await capability(mode);
}
