// 链路五 · 收集实战评测批次和历史审计结果，为教练诊断提供当前对局及版本对照。
import { inferenceModelPath } from '../../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { json, out, sha } from './replay-selection.mjs';
import { pool } from './statistics.mjs';
import { withWorkers } from './worker-pool.mjs';
const work = join(out, 'ppo-macro-v5-1/evaluation-work');
export async function collectSuite({ model, opponent, matches = 2, seed = 101 } = {}) {
  const jobs = model
    ? [
        {
          model,
          opponent: opponent ?? 'models/youmu_ppo_macro_v5_1_final.json',
          suite: 'custom',
          key: 'custom',
          decks: null,
          seed,
          deckMode: 'auto',
          temp: 0.6,
          btnTemp: 0.6,
          oppTemp: 0.6,
          oppBtnTemp: 0.6,
          maxFramesPerRound: 20000,
          matchFrameLimit: 25000,
        },
      ]
    : (await json(join(out, '../../benchmarks/manifests/v5-1-eval-plan.json'))).jobs.filter(
        (j) =>
          j.id === 'v51-final' &&
          j.seed === 1 &&
          (['v2', 'v3', 'v31'].includes(j.suite) ||
            (j.suite === 'direct' && j.key === 'v44-final')),
      ).map((job) => ({
        ...job,
        model: inferenceModelPath(job.model),
        opponent: inferenceModelPath(job.opponent),
      }));
  const hashes = {},
    groups = {},
    manifest = [],
    historical = [];
  for (const j of jobs)
    for (const [p, expected] of [
      [j.model, j.modelSha256],
      [j.opponent, j.opponentSha256],
    ]) {
      hashes[p] ??= sha(await readFile(p));
      if (expected) assert.equal(hashes[p], expected, p);
    }
  function collect(result, task) {
    const j = task.job;
    for (const m of result.matches) {
      manifest.push({
        matchLabel: m.matchLabel,
        source: task.type,
        suite: j.suite,
        model: j.model,
        opponent: j.opponent,
        score: m.score,
        frames: m.frames,
        seed: m.seed,
        decks: m.decks,
        temperature: [j.temp, j.btnTemp, j.oppTemp, j.oppBtnTemp],
      });
      if (task.type === 'archive') historical.push({ ...m.sides[0], clips: {} });
      for (const [i, p] of [j.model, j.opponent].entries()) {
        const group = (groups[p] ??= { matches: 0, side: m.sides[i], wins: 0 });
        if (group.matches) group.side = pool([group.side, m.sides[i]], true);
        group.matches++;
        group.wins += Number(m.score[i] === 2);
      }
    }
  }
  await withWorkers(async (map) => {
    const tasks = [];
    for (const job of jobs) {
      if (!model && job.suite !== 'direct')
        for (const n of [1, 6]) {
          const file = join(
            work,
            'combat-v51-final-' + job.suite + '-' + job.key + '-' + n + '.json',
          );
          const record = await json(file).catch((error) => {
            if (error.code === 'ENOENT') return null;
            throw error;
          });
          if (!record) continue;
          assert.equal(record.job.modelSha256, hashes[job.model]);
          assert.equal(record.job.opponentSha256, hashes[job.opponent]);
          tasks.push({ type: 'archive', job, file, label: 'U420 ' + job.suite + ' ' + job.key });
        }
      tasks.push({
        type: 'live',
        job: { ...job, seed },
        matches,
        label: 'Live ' + basename(job.model, '.json') + ' vs ' + basename(job.opponent, '.json'),
      });
    }
    tasks.sort((a, b) => Number(a.type === 'live') - Number(b.type === 'live'));
    for (let i = 0; i < tasks.length; i += 3) {
      const batch = tasks.slice(i, i + 3),
        results = await map(batch);
      results.forEach((r, k) => collect(r, batch[k]));
      console.log('coach suite', Math.min(i + 3, tasks.length), '/', tasks.length);
    }
  }, 3);
  for (const [path, before] of Object.entries(hashes))
    assert.equal(sha(await readFile(path)), before, 'Checkpoint changed: ' + path);
  return { hashes, groups, manifest, historical: historical.length ? pool(historical) : null };
}
// Locate the two historical damage receipts that changed class under the strict hitstun gate.
// 重查旧记录中受严格受击判定影响的两个伤害事件。
export async function noStunReceipts() {
  const { measureForensics } = await import('../forensic-v4-2.mjs');
  const { dataFor } = await import('../forensic-v4-3.mjs');
  const { playerMetadata } = await import('../../ml/export-replay.mjs');
  const cases = [];
  for (const [tag, seed, spell, start] of [
    ['v2-iku-boss', 7, 603, 3048],
    ['v3-yuyuko', 9, 604, 4603],
  ]) {
    const { batch } = await json(join(work, 'combat-v51-final-' + tag + '-6.json'));
    const m = batch.matchResults.find((m) => m.seed === seed);
    const replay = {
      frameCount: m.inputPairs.length,
      randomSeed: seed,
      stageId: 14,
      musicId: 43,
      postPlayer: 1,
    };
    for (const i of [0, 1])
      replay['player' + (i + 1)] = {
        ...playerMetadata(batch.decks[i], i, [5, batch.oppChar][i]),
        inputWords: m.inputPairs.map((p) => p[i]),
      };
    const receipts = [];
    let tick = [];
    measureForensics(replay, await dataFor([5, batch.oppChar]), [], m.finalFrame, {
      farInput() {},
      action() {},
      block() {},
      event(e, origin, frame, round, players, state) {
        if (e.kind === 'comboHit' && e.side === 0 && origin?.id === spell && origin.frame === start)
          tick.push({
            frame,
            round,
            damage: e.amount,
            weather: state.weather.active,
            before: players[1].actionId,
          });
      },
      frame(before, after) {
        for (const hit of tick) receipts.push({ ...hit, after: after.players[1].actionId });
        tick = [];
      },
    });
    assert.ok(
      receipts.length &&
        receipts.every((h) => h.weather === 13 && !(h.after >= 50 && h.after < 90)),
    );
    cases.push({ tag, seed, spell, start, receipts });
  }
  return cases;
}
export async function championComparison() {
  const games = [];
  for (const seed of [1, 6]) {
    const { batch } = await json(join(work, 'combat-v51-final-direct-v44-final-' + seed + '.json'));
    assert.ok(
      batch.opponent.endsWith('youmu_ppo_macro_v4_4_final.json') &&
        batch.matches === batch.completeMatches,
    );
    for (const m of batch.matchResults) games.push({ seed: m.seed, score: m.rounds.at(-1).score });
  }
  return games;
}
export async function previousForensics() {
  const files = await readdir(work),
    rows = {};
  for (const phase of ['best', 'final']) {
    const stats = { matches: 0, starts: {}, charges: {}, instant: {}, spells: {}, suites: {} };
    for (const file of files.filter(
      (f) =>
        ['v2', 'v3', 'v31'].some((s) => f.startsWith('audit-v51-' + phase + '-' + s + '-')) &&
        !f.includes('requested'),
    )) {
      const { job, matches } = await json(join(work, file));
      for (const m of matches) {
        stats.matches++;
        for (const id of [302, 304]) {
          stats.starts[id] = (stats.starts[id] ?? 0) + (m.extension[0].attackCounts[id] ?? 0);
          const charges = m.details.charges.filter((x) => x.id === id);
          stats.charges[id] = (stats.charges[id] ?? 0) + charges.length;
          stats.instant[id] =
            (stats.instant[id] ?? 0) + charges.reduce((n, x) => n + x.instantCrushes, 0);
          if (id === 302) stats.suites[job.suite] = (stats.suites[job.suite] ?? 0) + charges.length;
        }
        for (const spell of m.extension[0].spells.filter((s) => [603, 604].includes(s.id))) {
          const r = (stats.spells[spell.id] ??= {});
          const k = spell.hit
            ? 'hit'
            : spell.crushed
              ? 'crush'
              : spell.chip
                ? 'chip'
                : spell.blocked
                  ? 'emptyBlock'
                  : 'whiff';
          r[k] = (r[k] ?? 0) + 1;
        }
      }
    }
    assert.equal(stats.matches, 160);
    rows[phase] = stats;
  }
  return rows;
}
