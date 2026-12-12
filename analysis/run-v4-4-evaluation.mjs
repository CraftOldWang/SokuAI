// V4.4 历史评测的单项任务入口。
// 运行对局、审计批次及留出集核验，供同版本调度脚本调用。
import assert from 'node:assert/strict';
import { mkdir, writeFile, rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import {
  cases,
  matches,
  model,
  json,
  read,
  hash,
  original,
  work as archive,
} from './run-v4-3-evaluation.mjs';

const root = 'output/analysis/';
const out = root + 'ppo-macro-v4-4-evaluation/';
const scratch = out + 'work/';
const v3Archive = root + 'generic-macro-rivals-v3/bo3/';
const selected = {
  reimu: 'final',
  sakuya: 'best',
  remilia: 'final',
  yuyuko: 'final',
  iku: 'final',
};
const model44 = (id) => model('youmu_ppo_macro_v4_4' + (id === 'final' ? '_final' : ''));
const model43 = (id) => model('youmu_ppo_macro_v4_3' + (id === 'final' ? '_final' : ''));

await mkdir(scratch, { recursive: true });

async function save(path, value) {
  await writeFile(path + '.partial', JSON.stringify(value) + '\n');
  await rename(path + '.partial', path);
}

async function combatJobs() {
  const reference = await cases();
  const jobs = [];
  for (const row of reference.filter((r) => r.id === 'final')) {
    const suite = row.suite === 'legacy' && original.includes(row.key) ? 'original' : row.suite;
    if (!['standard', 'standard-06', 'original', 'v2', 'direct'].includes(suite)) continue;
    const prefix = archive + 'final-' + row.suite + '-' + row.key;
    const archived = await json(prefix + '-1.json');
    const base = { ...row, suite, decks: archived.decks };
    checkBatch(archived, { ...base, seed: 1 });
    for (const seed of matches(row).slice(1))
      checkBatch(await json(prefix + '-' + seed + '.json'), { ...base, seed });
    if (suite === 'direct') {
      base.opponent = model43('final');
      base.key = 'v43-final';
    }
    const append = (r) => {
      for (const seed of matches(r)) jobs.push({ ...r, seed });
    };
    for (const id of ['best', 'final']) append({ ...base, id, model: model44(id) });
    if (suite !== 'v2') continue;
    append({ ...base, id: 'v43-final', baseline: archive + 'final-v2-' + row.key });
    const name = row.key.replace(/-v2$/, '');
    if (!Object.hasOwn(selected, name)) continue;
    const label = selected[name];
    const v3 = {
      ...base,
      suite: 'v3',
      key: name,
      opponent: model(name + '_ppo_macro_v3' + (label === 'final' ? '_final' : '')),
    };
    const baseline = v3Archive + name + '-' + label;
    for (const seed of matches(v3))
      checkBatch(await json(baseline + '-' + seed + '.json'), { ...v3, seed });
    for (const id of ['best', 'final']) append({ ...v3, id, model: model44(id) });
    append({ ...v3, id: 'v43-final', baseline });
  }
  return jobs;
}

function checkBatch(batch, job) {
  const {
    model,
    opponent,
    oppChar,
    deckMode,
    decks,
    temp,
    btnTemp,
    oppTemp,
    oppBtnTemp,
    maxFramesPerRound,
    matchFrameLimit,
    seed,
  } = job;
  assert.deepEqual(
    [
      batch.mode,
      batch.p1Char,
      batch.oppChar,
      batch.model,
      batch.deckMode,
      batch.decks,
      batch.temp,
      batch.btnTemp,
      batch.oppTemp,
      batch.oppBtnTemp,
      batch.maxFramesPerRound,
      batch.matchFrameLimit,
      batch.matches,
      batch.completeMatches,
    ],
    [
      'bo3',
      5,
      oppChar,
      model,
      deckMode,
      decks,
      temp,
      btnTemp,
      oppTemp,
      oppBtnTemp,
      maxFramesPerRound,
      matchFrameLimit,
      5,
      5,
    ],
  );
  if (job.difficulty === null) assert.equal(batch.opponent, opponent);
  assert.deepEqual(
    batch.matchResults.map((m) => m.seed),
    Array.from({ length: 5 }, (_, i) => seed + i),
  );
  assert.ok(batch.matchResults.every((m) => m.stop === 'match-complete'));
}

async function combat(job) {
  const key = [job.id, job.suite, job.key, job.seed].join('-');
  const output = scratch + 'combat-' + key + '.json';
  const forensic = ['v2', 'v3'].includes(job.suite);
  if (!job.baseline) {
    const { main } = await import('../ml/eval-bot.mjs');
    const {
      model,
      opponent,
      difficulty,
      seed,
      temp,
      btnTemp,
      oppTemp,
      oppBtnTemp,
      decks,
      deckMode,
      maxFramesPerRound,
      matchFrameLimit,
    } = job;
    const foe =
      difficulty === null
        ? ['--opponent', opponent]
        : opponent === 'lua'
          ? ['--difficulty', difficulty]
          : ['--script-id', opponent];
    await main(
      [
        '--model',
        model,
        '--mode',
        'full-match',
        '--matches',
        5,
        '--seed',
        seed,
        '--owned-playback',
        '--temp',
        temp,
        '--btn-temp',
        btnTemp,
        '--opp-temp',
        oppTemp,
        '--opp-btn-temp',
        oppBtnTemp,
        '--deck',
        deckMode,
        '--p1-deck',
        decks[0].join(','),
        '--p2-deck',
        decks[1].join(','),
        '--max-frames',
        maxFramesPerRound,
        '--match-frame-limit',
        matchFrameLimit,
        '--audit',
        ...(job.suite === 'v3' ? [] : ['--neutral', '--projectile-neutral']),
        ...(forensic ? ['--record-inputs'] : []),
        ...foe,
        '--out',
        output + '.raw',
      ].map(String),
    );
  }
  const batch = await json(
    job.baseline ? job.baseline + '-' + job.seed + '.json' : output + '.raw',
  );
  checkBatch(batch, job);
  await save(output, { job, batch });
  if (forensic) await auditBatch(key, batch);
}

async function auditBatch(key, batch) {
  const { auditCombat } = await import('./forensic-v4-4.mjs');
  await save(scratch + 'audit-' + key + '.json', await auditCombat(batch));
}

async function heldOut(kind) {
  const paths = [model43('best'), model43('final'), model44('best'), model44('final')].map((p) =>
    resolve(p),
  );
  const prior = await json(archive + kind + '-verified.json');
  const evaluator = await import(
    './' + kind + '/eval-' + (kind === 'tech-catch' ? 'tech' : kind) + '-benchmark.mjs'
  );
  const base = resolve(scratch + kind);
  let report;
  if (kind === 'combo') {
    report = await evaluator.run(paths, { save: false, pinned: prior.snapshots, audit: true });
  } else if (kind === 'tech-catch') {
    report = await evaluator.run({ modelPaths: paths, out: base });
  } else {
    await evaluator.run({
      paths,
      out: base,
      baselinePath: resolve('benchmarks/held-out/pressure-benchmark-baseline.json'),
      humanBandsPath: resolve('benchmarks/baselines/human-elo-pressure-bands.json'),
    });
    report = await json(base + '.json');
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
    assert.deepEqual(report[key], prior[key], kind + '.' + key);
  }
  for (const [index, path] of paths.entries()) report.models[index].sha256 = await hash(path);
  await save(scratch + 'held-' + kind + '.json', report);
}

async function holdoutProvenance() {
  const { readSplit, highRoot } = await import('./combo/split.mjs');
  const { protectedReplayIndex, verifyGrpoRows } =
    await import('./pressure/grpo-snapshot-pool.mjs');
  const split = await readSplit();
  const index = await protectedReplayIndex();
  const pins = [];
  for (const { id, set, sha256, file } of split.benchmark) {
    assert.equal(await hash(resolve(highRoot, file)), sha256, id);
    pins.push({ id, set, sha256 });
  }
  const training = await json(root + 'ppo-macro-v4-4/holdout-audit.json');
  const poolChecks = {};
  for (const [name, row] of Object.entries(training)) {
    assert.equal(await hash(row.path), row.sha256, row.path);
    const { snapshots } = await json(row.path);
    assert.equal(snapshots.length, row.snapshots);
    const checks = name === 'grpo' ? await verifyGrpoRows(snapshots) : index.verify(snapshots);
    for (const key of ['pressure', 'combo']) {
      assert.deepEqual(checks[key], { set: 0, replayId: 0, sha256: 0 });
      assert.deepEqual(row.verifiedProvenance[key], checks[key]);
    }
    poolChecks[name] = { ...row, checks };
  }
  const inherited = await json(archive + 'holdout.json');
  for (const row of Object.values({ ...inherited.pools, ...inherited.bcData })) {
    assert.deepEqual(row.overlap, { sets: 0, replayIds: 0, sha256: 0 });
  }
  await save(scratch + 'holdout.json', {
    heldSets: split.sets.size,
    heldReplayIds: pins.length,
    pins,
    poolChecks,
    inherited,
  });
}

const [mode, arg] = process.argv.slice(2);
if (mode === 'plan') {
  const jobs = await combatJobs();
  await save(scratch + 'jobs.json', jobs);
  console.log(jobs.length);
} else if (mode === 'held') {
  await heldOut(arg);
} else if (mode === 'combat') {
  await combat((await json(scratch + 'jobs.json'))[Number(arg)]);
} else if (mode === 'audit') {
  const { batch } = await json(scratch + 'combat-' + arg + '.json');
  await auditBatch(arg, batch);
} else if (mode === 'holdout') {
  await holdoutProvenance();
} else if (mode === 'report') {
  await import('./report-v4-4.mjs');
} else {
  throw Error('Expected plan, held, combat, audit, holdout or report');
}
