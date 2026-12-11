// 链路五 · 把 V5.2 整场对局的双侧输入还原为教练可分析的录像，并缓存逐场观测结果。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, workerData } from 'node:worker_threads';

const root = resolve(import.meta.dirname, '../..');
export const output = join(root, 'output/analysis/v5-2-youmu');
export const rivals = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
export const styles = [
  'masher',
  'patient_punisher',
  'be_2dd_escaper',
  'hj_28_escaper',
  'adaptive_switcher',
];
export const models = {
  bc: 'youmu_bc_macro_v5_2',
  v51: 'youmu_ppo_macro_v5_1_final',
  v52: 'youmu_ppo_macro_v5_2_final',
  u60: 'youmu_ppo_macro_v5_2_u60',
  v44: 'youmu_ppo_macro_v4_4_final',
};
const json = async (path) => JSON.parse(await readFile(path, 'utf8'));
const sha = (b) => createHash('sha256').update(b).digest('hex');
export const cachePath = (id) => join(output, 'coach-matches', id + '.json');
export async function atomic(path, value) {
  const tmp = path + '.' + process.pid + '.partial';
  await writeFile(tmp, value);
  await rename(tmp, path);
}
export function matchList(candidate, suites, seeds) {
  assert.ok(Object.hasOwn(models, candidate));
  return suites.flatMap((suite) => {
    assert.ok(['normal', 'style'].includes(suite));
    return (suite === 'normal' ? Object.keys(rivals) : styles).flatMap((key) =>
      seeds.map((seed) => {
        assert.ok(Number.isSafeInteger(seed) && seed >= 1);
        const id = [candidate, suite, key, seed].join('-');
        const tape = join(output, 'eval-tapes-wide', id + '.json');
        return { candidate, suite, key, seed, id, tape };
      }),
    );
  });
}
async function runBatch(jobs, revision) {
  // Install the Soku action hooks before loading any model or engine module.
  const { analyzeReplay } = await import('./combat-metrics.mjs');
  const { dataFor } = await import('../forensic-v4-3.mjs');
  const { playerMetadata } = await import('../../ml/export-replay.mjs');
  const { getMainstreamOpponentDeck } = await import('../../ml/opponent-decks.mjs');
  const pins = new Map(),
    runtimeHash = sha(await readFile(join(root, 'ml/macros.mjs')));
  async function verify(path, expected) {
    if (!pins.has(path)) pins.set(path, sha(await readFile(resolve(root, path))));
    assert.equal(pins.get(path), expected, path);
  }
  for (const job of jobs) {
    const bytes = await readFile(job.tape),
      hash = sha(bytes),
      path = cachePath(job.id);
    const t = JSON.parse(bytes),
      { key: k } = t;
    assert.equal(k.macroRuntimeSha256, runtimeHash, 'Wrong macro-runtime digest in ' + job.tape);
    try {
      const prior = await json(path);
      if (prior.tape === job.tape && prior.tapeSha256 === hash && prior.revision === revision)
        continue;
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    assert.equal(k.seed, job.seed);
    assert.equal(basename(k.paths[0], '.json'), models[job.candidate]);
    await verify(k.paths[0], k.hashes[0]);
    assert.equal(k.chars[0], 5);
    if (job.suite === 'normal') {
      assert.equal(k.chars[1], rivals[job.key]);
      assert.equal(basename(k.paths[1], '.json'), job.key + '_ppo_macro_v3_3_normal_final');
      await verify(k.paths[1], k.hashes[1]);
    }
    for (const [i, deck] of k.decks.entries()) {
      assert.equal(deck.length, 20);
      assert.ok(
        [0, 1, 2].some(
          (j) => JSON.stringify(getMainstreamOpponentDeck(k.chars[i], j)) === JSON.stringify(deck),
        ),
        'Unknown deck',
      );
    }
    const input = Buffer.from(t.input, 'base64');
    assert.equal(input.length % 4, 0);
    const replay = {
      randomSeed: k.seed,
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      frameCount: input.length / 4,
    };
    for (let i = 0; i < 2; i++)
      replay['player' + (i + 1)] = {
        ...playerMetadata(k.decks[i], i, k.chars[i]),
        inputWords: Array.from({ length: replay.frameCount }, (_, f) =>
          input.readUInt16LE(f * 4 + i * 2),
        ),
      };
    const observed = analyzeReplay(replay, await dataFor(k.chars), job.id, t.finalFrame, {
      collectClips: true,
      requireActionHooks: true,
      macroCountsBySide: t.macros?.map((counts) => (counts?.length ? counts : null)),
    });
    assert.deepEqual(observed.score, t.score);
    // 缓存结果前，用原始输入长度及各回合战斗帧数核对重放进度。
    assert.equal(observed.consumed, replay.frameCount);
    assert.equal(
      observed.sides[0].frames,
      t.rounds.reduce((sum, r) => sum + r.frames, 0),
      'Fighting frame parity',
    );
    const [youmu, foe] = observed.sides;
    const row = {
      ...job,
      tapeSha256: hash,
      revision,
      keyInfo: k,
      stop: t.stop,
      score: t.score,
      rounds: t.rounds,
      macros: t.macros?.[0],
      youmu,
      opponentCounts: foe.counts,
    };
    await atomic(path, JSON.stringify(row) + '\n');
    console.log('coach', job.id, observed.score.join('–'), youmu.frames);
  }
}
if (!isMainThread && workerData?.coachTape) await runBatch(workerData.jobs, workerData.revision);
export async function ensureCache(jobs, workersRequested = 2) {
  const count = Math.min(workersRequested, jobs.length);
  assert.ok(Number.isInteger(count) && count > 0);
  const versionInputs = [
    'combat-metrics.mjs',
    'normal-play.mjs',
    'normal-branches.mjs',
    'v52-tapes.mjs',
    '../pressure/pressure-engine.mjs',
    '../../battle/game-rules.mjs',
  ];
  const revision = sha(
    Buffer.concat(
      await Promise.all(versionInputs.map((f) => readFile(resolve(import.meta.dirname, f)))),
    ),
  );
  await mkdir(join(output, 'coach-matches'), { recursive: true });
  const workers = Array.from(
    { length: count },
    (_, n) =>
      new Worker(new URL(import.meta.url), {
        workerData: { coachTape: true, jobs: jobs.filter((_, j) => j % count === n), revision },
      }),
  );
  try {
    await Promise.all(
      workers.map(
        (w) =>
          new Promise((ok, fail) => {
            w.once('error', fail);
            w.once('exit', (code) => (code ? fail(Error('Coach worker exit ' + code)) : ok()));
          }),
      ),
    );
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
if (
  isMainThread &&
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const { values: a } = parseArgs({
    options: {
      candidate: { type: 'string' },
      suites: { type: 'string', default: 'normal,style' },
      seeds: { type: 'string', default: '1,2,3,4,5,6,7,8,9,10' },
      workers: { type: 'string', default: '2' },
    },
  });
  await ensureCache(
    matchList(a.candidate, a.suites.split(','), a.seeds.split(',').map(Number)),
    Number(a.workers),
  );
}
