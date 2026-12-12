// 链路五 · 按对手、套件和种子安排 V5.2 整场对局，复用经核验的对照并保存赛果和输入。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, statfs, writeFile } from 'node:fs/promises';
import { constants, getPriority, setPriority } from 'node:os';
import { parseArgs } from 'node:util';
import { isMainThread, parentPort, Worker } from 'node:worker_threads';
import { pathToFileURL } from 'node:url';
import * as decks from '../ml/opponent-decks.mjs';
import { opponents } from '../battle/god-ai.mjs';

const root = 'output/analysis/v5-2-youmu';
const round3Root = 'output/analysis/v5-3-youmu';
const modelPath = inferenceModelPath;
const candidates = {
  bc: modelPath('youmu_bc_macro_v5_2'),
  best: modelPath('youmu_ppo_macro_v5_2'),
  v52: modelPath('youmu_ppo_macro_v5_2_final'),
  v53: modelPath('youmu_ppo_macro_v5_3_final'),
  v51: modelPath('youmu_ppo_macro_v5_1_final'),
  v44: modelPath('youmu_ppo_macro_v4_4_final'),
};
const rivals = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const styles = [
  'masher',
  'patient_punisher',
  'be_2dd_escaper',
  'hj_28_escaper',
  'adaptive_switcher',
];
const suites = ['normal', 'style', 'standard20', 'legacy', 'mirror', 'direct44', 'iku'];
const standard = {
  mode: 'full-match',
  ownedPlayback: true,
  combatStats: true,
  temp: 0.6,
  btnTemp: 0.6,
  oppTemp: 0.6,
  oppBtnTemp: 0.6,
  maxFrames: 20000,
  matchFrameLimit: 25000,
};
const read = async (path) => JSON.parse(await readFile(path, 'utf8'));
const sha = async (path) =>
  createHash('sha256')
    .update(await readFile(path))
    .digest('hex');
const hashes = new Map();
const runtimeHash = 'c4fb1539b9da15b58d8cb63f2431130670df0ccc12b25da6ad2abca4967d3ba4';
const pin = (path) => {
  if (!hashes.has(path)) hashes.set(path, sha(path));
  return hashes.get(path);
};
const jobId = (j) => [j.id, j.suite, j.key, j.seed].join('-');
const tapeDirectory = (round3) => (round3 ? round3Root + '/eval-tapes' : root + '/eval-tapes-wide');
const tapePath = (j) =>
  tapeDirectory(j.round3) + '/' + jobId(j) + (j.suite === 'legacy' ? '-fixed' : '') + '.json';
const save = async (path, row) => {
  await writeFile(path + '.partial', JSON.stringify(row) + '\n');
  await rename(path + '.partial', path);
};

function modern(char, index = 0) {
  if (decks.getModernOpponentDeck) return decks.getModernOpponentDeck(char, index);
  assert.ok(decks.hasMainstreamOpponentDeck(char), 'No verified modern deck for character ' + char);
  return decks.getMainstreamOpponentDeck(char, index);
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export async function plan({ id, model, selected, seeds, extendCaps = false, round3 = false }) {
  assert.equal(await pin('ml/macros.mjs'), runtimeHash, 'Youmu runtime changed; re-pin the suite');
  assert.ok(Object.hasOwn(candidates, id) || id === 'u60', 'Unknown candidate');
  assert.ok(
    selected.length && selected.every((s) => suites.includes(s) || (round3 && s === 'normal34')),
  );
  const jobs = [];
  function add(suite, key, char, count, fixture) {
    if (!selected.includes(suite)) return;
    const { cards = [modern(5), modern(char)], ...rest } = fixture;
    assert.ok(cards.every((d) => d.length === 20));
    for (let seed = 1; seed <= count; seed++)
      if (!seeds || seeds.includes(seed)) {
        jobs.push({
          id,
          model,
          suite,
          key,
          char,
          seed,
          decks: cards,
          settings: standard,
          extendCaps,
          round3,
          ...rest,
        });
      }
  }
  for (const [rival, char] of Object.entries(rivals)) {
    if (round3)
      add('normal34', rival, char, 10, {
        opponent: modelPath(rival + '_ppo_macro_v3_4_normal_final'),
      });
    add('normal', rival, char, 10, { opponent: modelPath(rival + '_ppo_macro_v3_3_normal_final') });
  }
  for (const style of styles) add('style', style, 5, 10, { style, scriptId: 'local-youmu-hard' });
  for (let char = 0; char < 20; char++) {
    const script = opponents.find((o) => o.charId === char && /^\d\d_[a-z]+_main$/.test(o.id));
    assert.ok(script, 'No canonical Lua driver for char ' + char);
    add('standard20', script.id, char, 5, { scriptId: script.id });
  }
  add('mirror', 'v51', 5, 10, { opponent: candidates.v51 });
  add('direct44', 'v44', 5, 10, { opponent: candidates.v44 });
  if (selected.some((s) => s === 'legacy' || s === 'iku')) {
    // Match plan contains jobs, model pins and deck arrays. No replay identities.
    const { jobs: archive } = await read('benchmarks/manifests/v5-1-eval-plan.json');
    const { legacyDecks } = await read('benchmarks/manifests/deck-audit.json');
    for (const j of archive.filter(
      (j) =>
        j.id === 'v51-final' && j.seed === 1 && ['v2', 'v3', 'v31', 'iku-god'].includes(j.suite),
    )) {
      const suite = j.suite === 'iku-god' ? 'iku' : 'legacy';
      if (!selected.includes(suite)) continue;
      const expected = [5, j.oppChar].map((c, i) => {
        if (i === 1 && legacyDecks[j.suite]?.[j.key] > 0) return j.decks[i];
        for (let k = 0; k < 3; k++) if (same(modern(c, k), j.decks[i])) return j.decks[i];
        return modern(c);
      });
      const fixture =
        j.suite === 'iku-god'
          ? { scriptId: j.opponent }
          : { opponent: inferenceModelPath(j.opponent), archivedHash: j.opponentSha256 };
      add(suite, j.suite + '-' + j.key, j.oppChar, 10, {
        cards: expected,
        archiveKey: j.key,
        archiveSuite: j.suite,
        historicalDecks: same(expected, j.decks),
        ...fixture,
        settings: {
          ...standard,
          temp: j.temp,
          btnTemp: j.btnTemp,
          oppTemp: j.oppTemp,
          oppBtnTemp: j.oppBtnTemp,
          maxFrames: j.maxFramesPerRound,
          matchFrameLimit: j.matchFrameLimit,
        },
      });
    }
  }
  assert.ok(jobs.length);
  assert.equal(new Set(jobs.map(jobId)).size, jobs.length);
  const playerHash = await pin(model);
  for (const j of jobs) {
    j.hashes = [playerHash, j.opponent ? await pin(j.opponent) : null];
    if (j.archivedHash) assert.equal(j.hashes[1], j.archivedHash);
  }
  return jobs;
}
function cacheKey(j) {
  return {
    protocol: 3,
    macroRuntimeSha256: runtimeHash,
    chars: [5, j.char],
    paths: [j.model, j.opponent ?? j.scriptId],
    hashes: j.hashes,
    seed: j.seed,
    decks: j.decks,
    settings: j.settings,
    style: j.style ?? null,
  };
}
const cachedModels = new Map(),
  cachedData = new Map();
async function get(cache, key, fn) {
  if (!cache.has(key)) {
    if (cache.size >= 3) cache.delete(cache.keys().next().value);
    cache.set(key, await fn());
  }
  return cache.get(key);
}
function brief(t, j, source) {
  return {
    id: j.id,
    suite: j.suite,
    key: j.key,
    seed: j.seed,
    score: t.score,
    stop: t.stop,
    frames: t.finalFrame,
    source,
    historicalDecks: j.historicalDecks,
    hashes: j.hashes,
    decks: j.decks,
    ...(t.retainedFrom ? { retainedFrom: t.retainedFrom } : {}),
    ...(t.extension ? { extension: t.extension } : {}),
  };
}
const oldNormal34 = 'output/analysis/v3-4-normal-rivals/eval-tapes';
function oldReceipt(j) {
  if (j.suite === 'normal34') {
    const edition = { v52: 'u200', v51: 'u420' }[j.id];
    return edition ? oldNormal34 + '/' + edition + '-' + j.key + '-s' + j.seed + '.json' : null;
  }
  return tapePath({ ...j, round3: false });
}
async function validatedControl(path, j) {
  const t = await read(path),
    key = cacheKey(j);
  if (j.suite === 'normal34') {
    // Round 3A's format 4 omits the optional style field. Match every other
    // field (including runtime, models, seed, both decks and frame caps).
    assert.equal(t.key.protocol, 4);
    assert.deepEqual({ ...t.key, protocol: 3, style: null }, key);
  } else assert.deepEqual(t.key, key);
  return t;
}
async function selectControlGroups(jobs) {
  const groups = new Set();
  for (const j of jobs.filter((j) => j.seed === 1)) {
    const old = oldReceipt(j);
    if (!old) continue;
    const a = await validatedControl(old, j);
    let b;
    try {
      b = await read(tapePath(j));
    } catch (e) {
      if (e.code === 'ENOENT') continue;
      throw e;
    }
    assert.deepEqual(b.key, cacheKey(j));
    assert.ok(!b.retainedFrom, 'Paired control seed must be freshly simulated');
    const sample = (t) => [
      t.score,
      t.stop,
      t.finalFrame,
      t.rounds,
      t.macros,
      t.switches ?? [],
      a.input ? t.input : null,
    ];
    if (same(sample(a), sample(b))) groups.add(j.suite + '-' + j.key);
    else console.log('Control seed differs; playing all seeds live:', jobId(j));
  }
  return groups;
}
async function play(j) {
  const file = tapePath(j),
    key = cacheKey(j);
  let priorTape, retained;
  try {
    const tape = await read(file);
    assert.deepEqual(tape.key, key);
    if (j.refresh && tape.retainedFrom) retained = tape;
    else {
      if (!j.extendCaps || tape.stop === 'match-complete' || tape.extension)
        return brief(tape, j, file);
      priorTape = tape;
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  if (j.retainedFrom) {
    const old = await validatedControl(j.retainedFrom, j);
    const tape = { ...old, key, retainedFrom: j.retainedFrom };
    await save(file, tape);
    return brief(tape, j, file);
  }
  const { loadMatchData } = await import('../battle/engine.mjs');
  const { playerMetadata, simulate } = await import('../ml/export-replay.mjs');
  const { loadModel, makeRng } = await import('../ml/policy-runtime.mjs');
  const { createDefenseSparringAgent } = await import('../ml/defense-sparring.mjs');
  const policy = async (path, digest) =>
    get(cachedModels, digest, async () => {
      assert.equal(await sha(path), digest);
      return loadModel(path);
    });
  const [data, p1, p2] = await Promise.all([
    get(cachedData, j.char, () => loadMatchData(5, j.char)),
    policy(j.model, j.hashes[0]),
    j.opponent ? policy(j.opponent, j.hashes[1]) : null,
  ]);
  // 开打前核对策略角色与座位，未声明角色的旧模型按妖梦处理。
  assert.equal(p1.charId ?? 5, 5);
  if (p2) assert.equal(p2.charId ?? 5, j.char);
  const replay = {
    player1: playerMetadata(j.decks[0], 0, 5),
    player2: playerMetadata(j.decks[1], 1, j.char),
    stageId: 14,
    musicId: 43,
    postPlayer: 1,
    randomSeed: j.seed,
  };
  const macros = [
    Array(p1.macroRuntime.MACRO_COUNT).fill(0),
    Array(p2?.macroRuntime?.MACRO_COUNT ?? 0).fill(0),
  ];
  const switches = [];
  const options = {
    ...j.settings,
    seed: j.seed,
    scriptId: j.scriptId,
    onMacro(side, state, k) {
      macros[side][k]++;
    },
    decorateOpponent: j.style
      ? (normalPolicy, roundSeed) =>
          createDefenseSparringAgent({
            side: 1,
            charId: j.char,
            data,
            rng: makeRng(roundSeed * 1315423911),
            profile: j.style,
            normalPolicy,
            onStyleSwitch: (event) => switches.push(event),
          })
      : undefined,
  };
  const sim = await simulate(options, replay, data, p1, p2);
  const { rounds, stop, finalFrame } = sim;
  const score = rounds.at(-1).score;
  const tape = { key, score, rounds, stop, finalFrame, macros, switches };
  if (retained) {
    tape.reproducedFrom = retained.retainedFrom;
    const fields = ['score', 'rounds', 'stop', 'finalFrame', 'macros'];
    tape.archiveDifferences = fields.filter((f) => !same(tape[f], retained[f]));
    if (tape.archiveDifferences.length)
      console.log('Current match changed:', jobId(j), tape.archiveDifferences);
  }
  if (priorTape)
    assert.deepEqual(
      [tape.score, tape.rounds, tape.finalFrame, tape.stop],
      [priorTape.score, priorTape.rounds, priorTape.finalFrame, priorTape.stop],
    );
  if (stop !== 'match-complete' && j.extendCaps) {
    const longer = { maxFrames: 60000, matchFrameLimit: 90000 };
    const extended = await simulate(
      {
        ...options,
        ...longer,
        onMacro: undefined,
        decorateOpponent: j.style
          ? (normalPolicy, roundSeed) =>
              createDefenseSparringAgent({
                side: 1,
                charId: j.char,
                data,
                rng: makeRng(roundSeed * 1315423911),
                profile: j.style,
                normalPolicy,
              })
          : undefined,
      },
      replay,
      data,
      p1,
      p2,
    );
    assert.ok(
      extended.inputPairs.length >= sim.inputPairs.length &&
        sim.inputPairs.every(
          ([a, b], i) => extended.inputPairs[i][0] === a && extended.inputPairs[i][1] === b,
        ),
      'Extended input prefix mismatch',
    );
    tape.extension = {
      settings: longer,
      score: extended.rounds.at(-1).score,
      stop: extended.stop,
      finalFrame: extended.finalFrame,
      matchingPrefixFrames: sim.inputPairs.length,
    };
  }
  if (j.round3 || j.suite === 'normal' || j.suite === 'style') {
    const bytes = Buffer.allocUnsafe(4 * sim.inputPairs.length);
    sim.inputPairs.forEach(([a, b], i) => {
      bytes.writeUInt16LE(a, 4 * i);
      bytes.writeUInt16LE(b, 4 * i + 2);
    });
    tape.input = bytes.toString('base64');
  }
  await save(file, tape);
  return brief(tape, j, file);
}

export async function run(argv) {
  const opts = parseArgs({
    args: argv,
    options: {
      candidate: { type: 'string', default: 'v52' },
      model: { type: 'string' },
      suites: { type: 'string', default: suites.join(',') },
      seeds: { type: 'string' },
      workers: { type: 'string', default: '8' },
      'extend-caps': { type: 'boolean', default: false },
      round3b: { type: 'boolean', default: false },
      'pinned-controls': { type: 'boolean', default: false },
      'refresh-controls': { type: 'boolean', default: false },
    },
  }).values;
  const selected = opts.suites.split(','),
    seeds = opts.seeds?.split(',').map(Number),
    id = opts.candidate;
  if (opts.round3b && !argv.includes('--suites')) selected.unshift('normal34');
  const n = Number(opts.workers);
  assert.ok(
    Number.isInteger(n) &&
      n > 0 &&
      n <= 32 &&
      (!seeds || seeds.every((s) => Number.isInteger(s) && s >= 1 && s <= 10)),
  );
  const jobs = await plan({
    id,
    model: opts.model ?? candidates[id],
    selected,
    seeds,
    extendCaps: opts['extend-caps'],
    round3: opts.round3b,
  });
  if (opts['refresh-controls']) {
    assert.ok(opts.round3b && ['v44', 'v51', 'v52'].includes(id) && !opts['pinned-controls']);
    for (const j of jobs) j.refresh = true;
    const priority = [
      'normal34',
      'mirror',
      'direct44',
      'standard20',
      'iku',
      'normal',
      'style',
      'legacy',
    ];
    jobs.sort((a, b) => priority.indexOf(a.suite) - priority.indexOf(b.suite));
  }
  if (opts.round3b && id === 'v53') {
    const priority = [
      'normal34',
      'mirror',
      'iku',
      'normal',
      'style',
      'standard20',
      'direct44',
      'legacy',
    ];
    jobs.sort((a, b) => priority.indexOf(a.suite) - priority.indexOf(b.suite));
  }
  if (opts['pinned-controls']) {
    assert.ok(opts.round3b && ['v44', 'v51', 'v52'].includes(id) && !seeds && !opts['extend-caps']);
    const verified = await selectControlGroups(jobs);
    for (const j of jobs)
      if (j.seed !== 1 && verified.has(j.suite + '-' + j.key)) j.retainedFrom = oldReceipt(j);
  }
  const destination = opts.round3b ? round3Root : root;
  await mkdir(tapeDirectory(opts.round3b), { recursive: true });
  if (opts.round3b) {
    const { bsize, bavail } = await statfs(destination);
    assert.ok(
      bsize * bavail > 200 * 1024 ** 2,
      'At least 200 MiB of free disk is required for tapes',
    );
  }
  setPriority(0, constants.priority.PRIORITY_NORMAL);
  assert.equal(getPriority(), 0);
  const rows = [],
    workers = [],
    t0 = Date.now();
  let next = 0;
  try {
    for (let i = 0; i < Math.min(jobs.length, n); i++)
      workers.push(new Worker(new URL(import.meta.url)));
    await Promise.all(
      workers.map(async (w) => {
        while (next < jobs.length) {
          const j = jobs[next++];
          const r = await new Promise((accept, reject) => {
            const finish = () => {
              w.off('message', message);
              w.off('error', error);
              w.off('exit', exit);
            };
            const error = (e) => {
              finish();
              reject(e);
            };
            const exit = (code) => error(Error('Eval worker exited ' + code));
            const message = (m) => {
              finish();
              m.error ? reject(Error(m.error)) : accept(m.row);
            };
            w.once('message', message);
            w.once('error', error);
            w.once('exit', exit);
            w.postMessage(j);
          });
          rows.push(r);
          if (rows.length % 10 === 0 || rows.length === jobs.length)
            console.log(
              id,
              rows.length + '/' + jobs.length,
              Math.round((Date.now() - t0) / 1000) + 's',
              jobId(j),
              r.stop,
              r.score.join('-'),
            );
        }
      }),
    );
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
  const totals = {};
  for (const r of rows) {
    const t = (totals[r.suite] ??= { scheduled: 0, wins: 0, losses: 0, caps: 0, rounds: [0, 0] });
    t.scheduled++;
    t.rounds[0] += r.score[0];
    t.rounds[1] += r.score[1];
    if (r.stop !== 'match-complete') t.caps++;
    else if (r.score[0] === 2) t.wins++;
    else {
      assert.equal(r.score[1], 2);
      t.losses++;
    }
  }
  rows.sort((a, b) => jobId(a).localeCompare(jobId(b)));
  const target =
    destination +
    '/matches-' +
    id +
    '-' +
    selected.join('_') +
    '-wide' +
    (seeds ? '-s' + seeds.join('_') : '') +
    '.json';
  await save(target, {
    id,
    model: jobs[0].model,
    modelSha256: jobs[0].hashes[0],
    selected,
    seeds,
    totals,
    rows,
    macroRuntimeSha256: runtimeHash,
    seconds: (Date.now() - t0) / 1000,
  });
  console.log(JSON.stringify(totals), target);
}
if (!isMainThread)
  parentPort.on('message', async (j) => {
    try {
      parentPort.postMessage({ row: await play(j) });
    } catch (e) {
      parentPort.postMessage({ error: e.stack });
    }
  });
else if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url)
  await run(process.argv.slice(2));
