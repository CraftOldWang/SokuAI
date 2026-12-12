// V5 系列历史评测任务入口。
// 构建 V5 与 V5.1 计划，处理整场对局、行为审计和留出基准。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { access, mkdir, readFile, readdir, rename, unlink, writeFile } from 'node:fs/promises';
import { constants, getPriority, setPriority } from 'node:os';
import { basename, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';

export const root = 'output/analysis/';
export const out = root + 'ppo-macro-v5/';
export const work = out + 'evaluation-work/';
export const v51Out = root + 'ppo-macro-v5-1/';
const workFor = (variant) => (variant === 'v5-1' ? v51Out : out) + 'evaluation-work/';
export const archive = root + 'ppo-macro-v4-4-evaluation/summary.json';
const v43Archive = root + 'ppo-macro-v4-3-evaluation/';
const humanArchive = root + 'generic-macro-rivals-v3_1/v3_1-human-bo3/';
const modelDir = 'output/ml-models/';
const model = (name) => inferenceModelPath(name);
export const checkpoints = {
  'v43-final': { path: model('youmu_ppo_macro_v4_3_final'), update: 360 },
  'v44-final': { path: model('youmu_ppo_macro_v4_4_final'), update: 480 },
  'v5-best': { path: model('youmu_ppo_macro_v5'), update: 210 },
  'v5-final': { path: model('youmu_ppo_macro_v5_final'), update: 240 },
};
const current = ['v5-best', 'v5-final'];
const ids = Object.keys(checkpoints);
export const forensicSuites = ['v2', 'v3', 'v31', 'v2-requested'];
export const heldKinds = ['pressure', 'combo', 'tech-catch'];
export const read = async (path) =>
  JSON.parse((await readFile(path, 'utf8')).replace(/^\uFEFF/, ''));
export const keyFor = (job) => [job.id, job.suite, job.key, job.seed].join('-');
export const combatPath = (job, folder = work) => folder + 'combat-' + keyFor(job) + '.json';
export const auditPath = (job, folder = work) => folder + 'audit-' + keyFor(job) + '.json';
const heldPath = (kind, folder = work) => folder + 'held-' + kind + '.json';

export async function save(path, value) {
  await writeFile(path + '.partial', JSON.stringify(value) + '\n');
  await rename(path + '.partial', path);
}

export async function hash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}

async function inventory() {
  const entries = await readdir(modelDir, { recursive: true, withFileTypes: true });
  const paths = entries
    .filter((entry) => entry.isFile())
    .map((entry) => resolve(entry.parentPath, entry.name).replaceAll('\\', '/'))
    .sort();
  const prefix = resolve('.').replaceAll('\\', '/') + '/';
  assert.ok(paths.every((path) => path.startsWith(prefix)));
  const hashes = {};
  for (const path of paths) hashes[path.slice(prefix.length)] = await hash(path);
  return hashes;
}

export function checkBatch(batch, job) {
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
    difficulty,
  } = job;
  assert.deepEqual(
    [
      batch.mode,
      batch.p1Char,
      batch.oppChar,
      batch.model,
      batch.opponent,
      batch.difficulty,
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
      opponent,
      difficulty,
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
    keyFor(job),
  );
  assert.deepEqual(
    batch.matchResults.map((row) => row.seed),
    Array.from({ length: 5 }, (_, i) => seed + i),
  );
  assert.equal(batch.wins, batch.matchResults.filter((row) => row.win).length);
  for (const row of batch.matchResults) {
    const score = row.rounds.at(-1).score;
    assert.ok(
      row.stop === 'match-complete' && Math.max(...score) === 2 && row.win === (score[0] === 2),
      keyFor(job),
    );
  }
}

async function buildPlan(before) {
  const [prior, training] = await Promise.all([read(archive), read(out + 'summary.json')]);
  assert.deepEqual([training.ppo.selectedUpdate, training.ppo.finalUpdate], [210, 240]);
  const hashes = Object.fromEntries(
    Object.entries(checkpoints).map(([id, { path, update }]) => {
      const recorded = current.includes(id)
        ? training.ppo.exportsSha256[path.replaceAll('/', '\\')]
        : prior.checkpoints[id === 'v44-final' ? 'final' : id].sha256;
      assert.ok(recorded && before[path] === recorded, path);
      return [id, { path, update, sha256: recorded }];
    }),
  );
  const jobs = [];
  const add = (row, id, extra = {}) => {
    const path = checkpoints[id].path;
    assert.ok(before[path]);
    if (row.difficulty === null) assert.ok(before[row.opponent], row.opponent);
    jobs.push({
      ...row,
      id,
      model: path,
      modelSha256: before[path],
      opponentSha256: row.difficulty === null ? before[row.opponent] : null,
      ...extra,
    });
  };
  for (const record of prior.raw.filter((record) => record.job.id === 'final')) {
    const { job: row, batch } = record;
    checkBatch(batch, row);
    if (row.difficulty === null)
      assert.equal(before[row.opponent], prior.integrity.after[row.opponent], row.opponent);
    add(row, 'v44-final', { cache: 'v44' });
    if (row.suite === 'direct') {
      for (const id of current)
        add({ ...row, key: 'v44-final', opponent: checkpoints['v44-final'].path }, id);
      continue;
    }
    for (const id of current) add(row, id);
    if (row.suite !== 'v3') {
      const suite = row.suite === 'original' ? 'legacy' : row.suite;
      add(row, 'v43-final', {
        cache: v43Archive + ['final', suite, row.key, row.seed].join('-') + '.json',
      });
    } else add(row, 'v43-final', { cache: 'v44-v43' });
    if (row.suite === 'v2' && row.key === 'iku-boss') {
      const variant = {
        ...row,
        suite: 'v2-requested',
        key: 'iku-v2-final',
        opponent: model('iku_ppo_macro_v2_final'),
      };
      for (const id of ids) add(variant, id);
    }
    if (row.suite === 'v3') {
      const source = humanArchive + row.key + '-v3_human_final.json';
      const { identity, matches } = await read(source);
      const variant = {
        ...row,
        suite: 'v31',
        opponent: model(row.key + '_ppo_macro_v3_human_final'),
      };
      assert.equal(identity.model, variant.opponent);
      assert.equal(identity.modelSha256, before[variant.opponent]);
      assert.equal(identity.youmu, checkpoints['v44-final'].path);
      assert.equal(identity.youmuSha256, before[identity.youmu]);
      assert.deepEqual(identity.decks, row.decks);
      assert.deepEqual(identity.config, {
        mode: 'full-match',
        ownedPlayback: true,
        combatStats: true,
        temp: row.temp,
        btnTemp: row.btnTemp,
        oppTemp: row.oppTemp,
        oppBtnTemp: row.oppBtnTemp,
        maxFrames: row.maxFramesPerRound,
        matchFrameLimit: row.matchFrameLimit,
      });
      assert.deepEqual(
        matches.map((match) => match.seed),
        Array.from({ length: 10 }, (_, i) => i + 1),
      );
      for (const id of ids) add(variant, id, id === 'v44-final' ? { scoreReference: source } : {});
    }
  }
  const { loadMatchData } = await import('../battle/engine.mjs');
  const { godDeck } = await import('../battle/god-ai-decks.mjs');
  const { godOpponent } = await import('../battle/god-ai.mjs');
  const iku = godOpponent('13_iku_main');
  const data = await loadMatchData(5, iku.charId);
  const godDeckIku = godDeck(data, iku.charId, iku.defaultDeck);
  for (const { job: row } of prior.raw.filter(
    (record) =>
      record.job.id === 'final' && record.job.suite === 'standard' && record.job.key === 'tenshi',
  )) {
    for (const id of ids)
      add(
        {
          ...row,
          suite: 'iku-god',
          key: 'iku-god',
          opponent: iku.id,
          oppChar: iku.charId,
          decks: [row.decks[0], godDeckIku],
        },
        id,
      );
  }
  assert.equal(new Set(jobs.map(keyFor)).size, jobs.length);
  return { jobs, checkpoints: hashes, sourceSha256: await hash(archive) };
}

async function buildV51Plan(before) {
  const legacy = out + 'eval-summary.json';
  const legacyPlan = work + 'plan.json';
  const [prior, oldPlan, training, holdout] = await Promise.all([
    read(legacy),
    read(legacyPlan),
    read(v51Out + 'summary.json'),
    read(v51Out + 'holdout.json'),
  ]);
  assert.equal(await hash(archive), oldPlan.sourceSha256);
  assert.equal(holdout.heldOutOverlap, 0);
  assert.equal(training.modelIntegrity.changed, 0);
  assert.deepEqual([training.ppo.firstUpdate, training.ppo.finalUpdate], [241, 420]);
  assert.ok(training.ppo.selectedUpdate >= 241 && training.ppo.selectedUpdate <= 420);
  const candidates = {
    'v51-best': { path: model('youmu_ppo_macro_v5_1'), update: training.ppo.selectedUpdate },
    'v51-final': { path: model('youmu_ppo_macro_v5_1_final'), update: 420 },
  };
  for (const row of Object.values(candidates)) {
    row.sha256 = training.ppo.exportsSha256[row.path];
    assert.ok(row.sha256 && before[row.path] === row.sha256, row.path);
  }
  assert.deepEqual(prior.checkpoints, oldPlan.checkpoints);
  const pins = { ...prior.checkpoints, ...candidates };
  for (const row of Object.values(pins)) assert.equal(before[row.path], row.sha256, row.path);
  const jobFor = (row, id, opponent = row.opponent, key = row.key) => {
    const { cache, scoreReference, ...config } = row;
    const opponentSha256 = row.difficulty === null ? before[opponent] : null;
    if (row.difficulty === null) assert.ok(opponentSha256, opponent);
    return {
      ...config,
      id,
      key,
      opponent,
      model: pins[id].path,
      modelSha256: pins[id].sha256,
      opponentSha256,
    };
  };
  const jobs = [];
  for (const row of oldPlan.jobs.filter((job) => job.id === 'v5-final')) {
    if (row.difficulty === null)
      assert.equal(before[row.opponent], row.opponentSha256, row.opponent);
    for (const id of Object.keys(candidates)) {
      if (row.suite === 'direct') {
        for (const opponent of ['v44-final', 'v43-final', 'v5-final']) {
          jobs.push(jobFor(row, id, pins[opponent].path, opponent));
        }
      } else jobs.push(jobFor(row, id));
    }
  }
  assert.equal(new Set(jobs.map(keyFor)).size, jobs.length);
  const baselineAudits = oldPlan.jobs.filter(
    (job) => job.id === 'v43-final' && forensicSuites.includes(job.suite),
  );
  return {
    jobs,
    baselineAudits,
    checkpoints: pins,
    sourceSha256: oldPlan.sourceSha256,
    references: Object.fromEntries(
      await Promise.all(
        [legacy, legacyPlan, v51Out + 'holdout.json'].map(async (path) => [path, await hash(path)]),
      ),
    ),
  };
}

async function evaluate(job, folder) {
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
  const recordInputs = forensicSuites.includes(job.suite);
  const output = combatPath(job, folder);
  const raw = output + '.raw';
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
      ...(['v3', 'v31'].includes(job.suite) ? [] : ['--neutral', '--projectile-neutral']),
      ...(recordInputs ? ['--record-inputs'] : []),
      ...foe,
      '--out',
      raw,
    ].map(String),
  );
  const batch = await read(raw);
  checkBatch(batch, job);
  if (job.scoreReference) {
    const { matches } = await read(job.scoreReference);
    assert.deepEqual(
      batch.matchResults.map((row) => [row.seed, row.rounds.at(-1).score]),
      matches.slice(seed - 1, seed + 4).map((row) => [row.seed, row.score.toReversed()]),
      keyFor(job),
    );
  }
  await save(output, { job, batch });
  await unlink(raw);
}

async function heldOut(kind, checkpointPins, variant) {
  const { benchmarks } = await read(archive);
  const prior = benchmarks[kind];
  const selected = ['v44-final', ...(variant === 'v5-1' ? ['v51-best', 'v51-final'] : current)];
  const paths = selected.map((id) => resolve(checkpointPins[id].path));
  const evaluator = await import(
    './' + kind + '/eval-' + (kind === 'tech-catch' ? 'tech' : kind) + '-benchmark.mjs'
  );
  const folder = workFor(variant);
  const base = resolve(folder + kind);
  let report;
  if (kind === 'combo')
    report = await evaluator.run(paths, { save: false, pinned: prior.snapshots, audit: true });
  else {
    await evaluator.run(
      kind === 'tech-catch'
        ? { modelPaths: paths, out: base }
        : {
            paths,
            out: base,
            baselinePath: resolve('benchmarks/held-out/pressure-benchmark-baseline.json'),
            humanBandsPath: resolve('benchmarks/baselines/human-elo-pressure-bands.json'),
          },
    );
    report = await read(base + '.json');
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
  assert.equal(report.snapshots.length, { pressure: 80, combo: 60, 'tech-catch': 40 }[kind]);
  for (const [i, id] of selected.entries()) {
    assert.equal(report.models[i].model, basename(checkpointPins[id].path, '.json'));
    report.models[i].sha256 = await hash(paths[i]);
    assert.equal(report.models[i].sha256, checkpointPins[id].sha256);
  }
  const property = kind === 'pressure' ? 'pressure' : 'summary';
  for (const [key, value] of Object.entries(report.models[0][property])) {
    assert.deepEqual(value, prior.models[3][property][key], kind + '.' + key);
  }
  await save(heldPath(kind, folder), report);
}

export async function loadCombat(job, prior, folder = work) {
  let batch;
  if (job.cache === 'v44' || job.cache === 'v44-v43') {
    const id = job.cache === 'v44' ? 'final' : 'v43-final';
    batch = prior.raw.find(
      ({ job: row }) =>
        row.id === id && row.suite === job.suite && row.key === job.key && row.seed === job.seed,
    )?.batch;
  } else if (job.cache) batch = await read(job.cache);
  else {
    const record = await read(combatPath(job, folder));
    assert.deepEqual(record.job, job);
    batch = record.batch;
  }
  assert.ok(batch, 'Missing combat batch ' + keyFor(job));
  checkBatch(batch, job);
  return batch;
}

async function audit(job, prior, folder) {
  const batch = await loadCombat(job, prior, job.id === 'v43-final' ? work : folder);
  const { auditCombat } = await import('./forensic-v5.mjs');
  await save(auditPath(job, folder), { job, matches: await auditCombat(batch) });
}

async function pool(tasks, variant) {
  const parallelism = 5;
  let next = 0;
  const errors = [];
  const workers = Array.from(
    { length: Math.min(parallelism, tasks.length) },
    () => new Worker(new URL(import.meta.url), { workerData: { variant } }),
  );
  await Promise.all(
    workers.map(
      (worker) =>
        new Promise((done, reject) => {
          let task;
          function dispatch() {
            task = tasks[next++];
            if (task) worker.postMessage(task);
            else worker.postMessage(null);
          }
          worker.on('error', reject);
          worker.on('exit', (code) => (code ? reject(Error('Worker exit ' + code)) : done()));
          worker.on('message', (message) => {
            const label = task.job ? keyFor(task.job) : task.kind;
            if (message.error) {
              console.error(task.type, label, message.error);
              errors.push(label);
            } else console.log('complete', task.type, label);
            dispatch();
          });
          dispatch();
        }),
    ),
  ).finally(() => Promise.all(workers.map((worker) => worker.terminate())));
  assert.deepEqual(errors, [], 'Failed jobs');
  console.log('Finished', tasks.length, 'jobs with all worker threads joined.');
}

const missing = async (path) => {
  try {
    await access(path);
    return false;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    return true;
  }
};

async function run(mode, variant) {
  const priority = constants.priority.PRIORITY_BELOW_NORMAL;
  setPriority(0, priority);
  assert.equal(getPriority(), priority);
  const folder = workFor(variant);
  const v51 = variant === 'v5-1';
  await mkdir(folder, { recursive: true });
  const beforePath = folder + 'models-before.json';
  if (await missing(beforePath)) await save(beforePath, await inventory());
  const before = await read(beforePath);
  const planPath = folder + 'plan.json';
  if (await missing(planPath)) await save(planPath, await (v51 ? buildV51Plan : buildPlan)(before));
  const plan = await read(planPath);
  assert.equal(await hash(archive), plan.sourceSha256);
  for (const [path, expected] of Object.entries(plan.references ?? {}))
    assert.equal(await hash(path), expected, path);
  for (const row of Object.values(plan.checkpoints))
    assert.equal(await hash(row.path), row.sha256, row.path);
  console.log('PID', process.pid, 'Below Normal priority', getPriority(), mode);
  if (mode === 'combat' || mode === 'all') {
    const tasks = [];
    for (const kind of heldKinds)
      if (await missing(heldPath(kind, folder))) {
        tasks.push({ type: 'held', kind, checkpoints: plan.checkpoints });
      }
    for (const job of plan.jobs)
      if (!job.cache && (await missing(combatPath(job, folder))))
        tasks.push({ type: 'combat', job });
    await pool(tasks, variant);
  }
  if (mode === 'audit' || mode === 'all' || mode === 'audit-ready') {
    const tasks = [];
    for (const job of [...plan.jobs, ...(plan.baselineAudits ?? [])])
      if (
        (v51 || job.id !== 'v43-final') &&
        forensicSuites.includes(job.suite) &&
        (await missing(auditPath(job, folder))) &&
        (mode !== 'audit-ready' ||
          job.cache ||
          !(await missing(combatPath(job, job.id === 'v43-final' ? work : folder))))
      ) {
        tasks.push({ type: 'audit', job });
      }
    if (mode === 'audit-ready') {
      const previous = await read(archive);
      await import('./pressure/pressure-engine.mjs');
      for (const { job } of tasks) {
        await audit(job, previous, folder);
        console.log('complete audit', keyFor(job));
      }
    } else await pool(tasks, variant);
  }
  if (mode === 'finish' || mode === 'all') {
    const after = await inventory();
    assert.deepEqual(after, before, 'Model directory inventory changed');
    await save(folder + 'integrity.json', {
      checked: Object.keys(before).length,
      changed: [],
      sha256: after,
      priority: 'BELOW_NORMAL_PRIORITY_CLASS',
      maxWorkers: 5,
      childProcesses: 0,
    });
    const { report } = await import(v51 ? './report-v5-1.mjs' : './report-v5.mjs');
    await report();
  }
}

if (!isMainThread) {
  // The pressure engine must install its observation taps before any evaluator
  // loads the battle rules, including the rules imported by the policy runtime.
  await import('./pressure/pressure-engine.mjs');
  const variant = workerData?.variant;
  const folder = workFor(variant);
  let prior;
  const log = console.log;
  console.log = (...args) => {
    if (args[0] !== 'BO3') log(...args);
  };
  parentPort.on('message', async (task) => {
    if (!task) return parentPort.close();
    try {
      if (task.type === 'combat') await evaluate(task.job, folder);
      else if (task.type === 'audit')
        await audit(task.job, task.job.cache ? (prior ??= await read(archive)) : null, folder);
      else await heldOut(task.kind, task.checkpoints, variant);
      parentPort.postMessage({});
    } catch (error) {
      parentPort.postMessage({ error: error.stack });
    }
  });
} else if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const mode = process.argv[2] ?? 'all';
  const variant = process.argv[3];
  assert.ok(['plan', 'combat', 'audit', 'audit-ready', 'finish', 'all'].includes(mode));
  assert.ok(!variant || variant === 'v5-1');
  // The report imports this module's verification helpers.
  run(mode, variant).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
