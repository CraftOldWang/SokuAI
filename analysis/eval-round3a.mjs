// 链路五 · 按 Round 3A 评测模式安排原始、补跑或最终对局，按套件保存单场结果和录像来源。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { constants, getPriority, setPriority } from 'node:os';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { getModernOpponentDeck } from '../ml/opponent-decks.mjs';

const out = 'output/analysis/v3-4-normal-rivals';
const archive = 'output/analysis/v5-2-youmu/eval-tapes-wide';
const first = 'output/analysis/v3-3-normal-rivals/eval-tapes';
const names = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const generations = { u420: 'v51', u200: 'v52' };
const original = Array.from({ length: 10 }, (_, i) => i + 1),
  fresh = [30001, 30002, 30003];
const settings = {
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
const read = async (p) => JSON.parse(await readFile(p, 'utf8'));
const exists = async (p) => {
  try {
    return await read(p);
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return null;
  }
};
async function save(p, value) {
  await writeFile(p + '.partial', JSON.stringify(value) + '\n');
  await rename(p + '.partial', p);
}
const sha = (b) => createHash('sha256').update(b).digest('hex');
const pins = new Map();
const pin = async (p) => {
  if (!pins.has(p)) pins.set(p, sha(await readFile(p)));
  return pins.get(p);
};
const runtimeHash = await pin('ml/macros.mjs');
const coachHash = await pin('analysis/coach/combat-metrics.mjs');
const revision = await pin(new URL(import.meta.url));
const model = (n) => inferenceModelPath(n);
const rival = (name, version) => model(name + '_ppo_macro_v3_' + version + '_normal_final');
const youmu = (g) => model('youmu_ppo_macro_v5_' + (g === 'u420' ? '1' : '2') + '_final');

async function activeRunners(kind) {
  const pattern = new RegExp('^eval-active-' + kind + '-([0-9]+)$');
  for (const filename of await readdir(out)) {
    const hit = filename.match(pattern);
    if (!hit) continue;
    try {
      process.kill(Number(hit[1]), 0);
      return true;
    } catch (e) {
      if (e.code !== 'ESRCH') throw e;
    }
  }
  return false;
}

function plan(mode, selected) {
  const jobs = [];
  for (const [g, v] of Object.entries(generations))
    for (const [n, c] of Object.entries(names)) {
      if (!selected.includes(n)) continue;
      const origin = mode === 'original33',
        old = origin || mode === 'fresh33';
      for (const seed of origin ? original : old ? fresh : [...original, ...fresh]) {
        const isFresh = seed > 10;
        const suite = origin
          ? 'originalV33' + g.toUpperCase()
          : old
            ? 'probeV33' + g.toUpperCase()
            : isFresh
              ? 'fresh' + g.toUpperCase()
              : g;
        jobs.push({
          suite,
          name: n,
          seed,
          chars: [5, c],
          paths: [youmu(g), rival(n, old ? 3 : 4)],
          key: suite + '-' + n + '-s' + seed,
          source: archive + '/' + v + '-normal-' + n + '-' + (isFresh ? 1 : seed) + '.json',
          origin,
          compare:
            !isFresh && g === 'u420' ? first + '/v33-' + n + '-u420-s' + seed + '.json' : null,
        });
      }
    }
  if (mode === 'final') {
    for (const a of selected)
      for (const b of selected)
        if (a !== b)
          for (const seed of [1, 2]) {
            jobs.push({
              suite: 'rr',
              name: a + '-' + b,
              seed,
              chars: [names[a], names[b]],
              paths: [rival(a, 4), rival(b, 4)],
              key: 'rr-' + a + '-' + b + '-s' + seed,
              source: first + '/rr-' + a + '-' + b + '-s' + seed + '.json',
            });
          }
  }
  assert.equal(new Set(jobs.map((j) => j.key)).size, jobs.length);
  return jobs;
}

const models = new Map();
async function match(job) {
  // Register observer hooks before loading the simulator in this worker.
  const { analyzeReplay } = await import('./coach/combat-metrics.mjs');
  const { dataFor } = await import('./forensic-v4-3.mjs');
  const { playerMetadata, simulate } = await import('../ml/export-replay.mjs');
  const { loadModel } = await import('../ml/policy-runtime.mjs');
  const fixture = await read(job.source);
  if (job.compare) {
    const earlier = await read(job.compare);
    assert.deepEqual(earlier.key.decks, fixture.key.decks);
    assert.deepEqual(earlier.key.hashes, fixture.key.hashes);
    assert.equal(earlier.input, fixture.input, job.compare);
  }
  const { chars, paths, seed } = job,
    hashes = await Promise.all(paths.map(pin));
  assert.deepEqual(fixture.key.chars, chars);
  assert.deepEqual(fixture.key.settings, settings);
  const decks = chars.map((c) => getModernOpponentDeck(c, 0));
  assert.deepEqual(decks, fixture.key.decks);
  if (job.suite !== 'rr') {
    assert.equal(fixture.key.hashes[0], hashes[0]);
    assert.equal(fixture.key.macroRuntimeSha256, runtimeHash);
    assert.equal(fixture.key.seed, seed > 10 ? 1 : seed);
  } else assert.equal(fixture.key.seed, seed);
  const key = {
    protocol: 4,
    chars,
    paths,
    hashes,
    seed,
    decks,
    settings,
    macroRuntimeSha256: runtimeHash,
  };
  // 来自档案的对局沿用原录像路径，新对局的输入写到本轮评测目录。
  const tapePath = job.origin ? job.source : out + '/eval-tapes/' + job.key + '.json';
  const rowPath = out + '/eval-rows/' + job.key + '.json';
  const cached = await exists(rowPath);
  if (cached && cached.revision === revision && cached.coachHash === coachHash) {
    assert.deepEqual(cached.hashes, hashes);
    const stored = await readFile(tapePath);
    assert.equal(cached.tapeSha256, sha(stored));
    return cached;
  }
  const replay = {
    player1: playerMetadata(decks[0], 0, chars[0]),
    player2: playerMetadata(decks[1], 1, chars[1]),
    stageId: 14,
    musicId: 43,
    postPlayer: 1,
    randomSeed: seed,
  };
  const data = await dataFor(chars);
  let tape = job.origin ? fixture : await exists(tapePath);
  if (job.origin) assert.deepEqual(hashes, tape.key.hashes);
  else if (tape) assert.deepEqual(tape.key, key);
  else {
    const policies = [];
    for (const p of paths) {
      if (!models.has(p)) {
        if (models.size >= 3) models.delete(models.keys().next().value);
        models.set(p, await loadModel(p));
      }
      policies.push(models.get(p));
    }
    assert.deepEqual(
      policies.map((x) => x.charId),
      chars,
    );
    const macros = policies.map((p) => Array(p.macroRuntime.MACRO_COUNT).fill(0));
    const sim = await simulate(
      {
        ...settings,
        seed,
        onMacro(side, state, k) {
          macros[side][k]++;
        },
      },
      replay,
      data,
      ...policies,
    );
    const { rounds, finalFrame, stop, inputPairs } = sim;
    const bytes = Buffer.alloc(4 * inputPairs.length);
    inputPairs.forEach(([a, b], i) => {
      bytes.writeUInt16LE(a, 4 * i);
      bytes.writeUInt16LE(b, 4 * i + 2);
    });
    tape = {
      key,
      rounds,
      finalFrame,
      stop,
      score: rounds.at(-1).score,
      macros,
      input: bytes.toString('base64'),
    };
    if (stop !== 'match-complete') {
      const longer = { maxFrames: 60000, matchFrameLimit: 90000 };
      const ext = await simulate({ ...settings, ...longer, seed }, replay, data, ...policies);
      assert.ok(
        ext.inputPairs.length >= inputPairs.length &&
          inputPairs.every(([a, b], i) => ext.inputPairs[i][0] === a && ext.inputPairs[i][1] === b),
        'Extended tape prefix changed',
      );
      tape.extension = {
        ...longer,
        score: ext.rounds.at(-1).score,
        stop: ext.stop,
        finalFrame: ext.finalFrame,
        matchingPrefixFrames: inputPairs.length,
      };
    }
    await save(tapePath, tape);
  }
  const { macros, rounds, score, stop, extension, finalFrame } = tape;
  const input = Buffer.from(tape.input, 'base64');
  assert.equal(input.length % 4, 0);
  replay.frameCount = input.length / 4;
  for (const i of [0, 1])
    replay['player' + (i + 1)].inputWords = Array.from({ length: replay.frameCount }, (_, f) =>
      input.readUInt16LE(4 * f + 2 * i),
    );
  const block623 = [];
  const measured = analyzeReplay(replay, data, job.key, finalFrame, {
    collectClips: false,
    requireActionHooks: true,
    macroCountsBySide: macros,
    onBlocked623C: (x) => block623.push(x),
  });
  assert.deepEqual(measured.score, score);
  assert.equal(measured.consumed, replay.frameCount);
  assert.equal(
    measured.sides[1].frames,
    rounds.reduce((sum, r) => sum + r.frames, 0),
  );
  const sides = measured.sides.map(({ charId, frames, counts }) => ({ charId, frames, counts }));
  for (const [i, s] of sides.entries()) {
    const observed = block623.filter(
      (b) => b.defender === i && !['cancelled', 'censored'].includes(b.outcome),
    );
    assert.equal(observed.length, s.counts.blocked623CWindows ?? 0);
    assert.equal(observed.filter((o) => o.chainHits > 0).length, s.counts.blocked623CHits ?? 0);
  }
  const row = {
    key: job.key,
    suite: job.suite,
    name: job.name,
    seed,
    chars,
    paths,
    hashes,
    tape: tapePath,
    tapeSha256: sha(await readFile(tapePath)),
    revision,
    coachHash,
    score,
    stop,
    extension,
    rounds,
    finalFrame,
    macros,
    sides,
    block623,
  };
  await save(rowPath, row);
  return row;
}

if (!isMainThread) {
  parentPort.on('message', async (job) => {
    try {
      parentPort.postMessage({ row: await match(job) });
    } catch (e) {
      parentPort.postMessage({ error: e.stack });
    }
  });
} else {
  const opts = parseArgs({
    options: {
      mode: { type: 'string', default: 'final' },
      workers: { type: 'string', default: '8' },
      chars: { type: 'string' },
    },
  }).values;
  assert.ok(['final', 'original33', 'fresh33'].includes(opts.mode));
  const selected = opts.chars?.split(',') ?? Object.keys(names);
  assert.ok(
    selected.length &&
      selected.every((n) => Object.hasOwn(names, n)) &&
      new Set(selected).size === selected.length,
  );
  const jobs = plan(opts.mode, selected),
    workers = [],
    results = Array(jobs.length),
    t0 = Date.now();
  const concurrency = Number(opts.workers);
  assert.ok(Number.isInteger(concurrency) && concurrency > 0 && concurrency <= 32);
  setPriority(0, constants.priority.PRIORITY_NORMAL);
  assert.equal(getPriority(), 0);
  await Promise.all(
    ['eval-tapes', 'eval-rows'].map((d) => mkdir(out + '/' + d, { recursive: true })),
  );
  const rolling = opts.mode === 'final' && selected.length < 5;
  const marker =
    opts.mode === 'final'
      ? out + '/eval-active-' + (rolling ? 'rolling' : 'full') + '-' + process.pid
      : null;
  if (marker)
    await writeFile(marker, JSON.stringify({ selected, started: new Date().toISOString() }));
  let next = 0,
    done = 0,
    handedOff = false;
  try {
    if (marker && !rolling) while (await activeRunners('rolling')) await delay(1000);
    for (let i = 0; i < Math.min(concurrency, jobs.length); i++)
      workers.push(new Worker(new URL(import.meta.url)));
    await Promise.all(
      workers.map(async (w) => {
        while (next < jobs.length) {
          if (rolling && (await activeRunners('full'))) {
            handedOff = true;
            break;
          }
          if (next === jobs.length) break;
          const i = next++;
          results[i] = await new Promise((ok, fail) => {
            const clear = () => {
              w.off('message', onMessage);
              w.off('error', onError);
              w.off('exit', onExit);
            };
            const onMessage = (r) => {
              clear();
              r.error ? fail(Error(r.error)) : ok(r.row);
            };
            const onError = (e) => {
                clear();
                fail(e);
              },
              onExit = (c) => onError(Error('Worker exit ' + c));
            w.once('message', onMessage);
            w.once('error', onError);
            w.once('exit', onExit);
            w.postMessage(jobs[i]);
          });
          if (++done % 5 === 0 || done === jobs.length)
            console.log(
              opts.mode,
              done + '/' + jobs.length,
              Math.round((Date.now() - t0) / 1000) + 's',
              results[i].key,
              results[i].stop,
              results[i].score.join('-'),
            );
        }
      }),
    );
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
    if (marker) await unlink(marker);
  }
  if (handedOff) {
    console.log('Full evaluation took over after', done, 'fixtures');
    process.exit(0);
  }
  const groups = Object.groupBy(results, (r) => r.suite);
  const target =
    { original33: 'probe-original-v33', fresh33: 'probe-fresh-v33', final: 'eval-matches' }[
      opts.mode
    ] + (selected.length === 5 ? '' : '-' + selected.join('-'));
  await save(out + '/' + target + '.json', groups);
  console.log(
    target,
    JSON.stringify(Object.fromEntries(Object.entries(groups).map(([s, r]) => [s, r.length]))),
  );
}
