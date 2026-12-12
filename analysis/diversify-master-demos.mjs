// 链路六 · 从妖梦锚点补搜不同路线，把通过回放与宏映射验证的候选加入已有演示集。
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rename, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { constants, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { loadMatchData } from '../battle/engine.mjs';
import { auditDemoPool, buildCleistaDemos } from './combo/build-cleista-demos.mjs';
import { prepareCleistaSearch, playCleistaRoute } from './combo/cleista-searcher.mjs';
import { mapCleistaRoute, exportCleistaDemos } from './combo/cleista-macro-mapper.mjs';
import { json, out } from './coach/replay-selection.mjs';

const poolPath = join(out, 'grpo-snapshots-v5-2.json'),
  dir = join(out, 'cleista-demos-v5-2');
const destination = join(dir, 'youmu'),
  source = existsSync(join(destination, 'routes.json'))
    ? join(destination, 'routes.json')
    : join(out, '../../benchmarks/demos/cleista-demos-v5-2/youmu/routes.json'),
  schema = 'youmu-allchar-macro-v5';
// Test the attack families underrepresented when taking the highest damage per anchor.
const seeds = [
  '2c',
  'd623b',
  '2c d623c',
  '5a 2c',
  '5aa 2c',
  'hj9 j2a:16 2c',
  'hj8 j2a:12 2c',
  'j2a 2c',
  '5a d623b',
  '3a d623c',
  '5a 3a',
  '5aa 3a',
  '4a 3a',
  '2a 3a',
  '2a d623b',
  'sc203',
  'sc204',
  '236b',
  '236c',
  '6c',
  '66a',
  '66a d623c',
  'j6a',
  'j5a',
  'j2a',
  'j6c',
  'j66 j6a',
  'hj9 j6a:11',
  'hj9 j66 j2a:15',
  'j66 j5a:23',
  '5aa 5aaa 3a',
  '6a',
  '4a 4a 3a',
];
const idOf = (r) => [r.sha256, r.side, r.round, r.frame].join('/');

async function findRoutes(seeds, base) {
  const pool = await auditDemoPool(poolPath);
  const used = new Set(base.map((r) => r.anchorId));
  const rows = pool.rows.filter(
    ({ row }) =>
      ['22b_crush', 'remilia_22b', 'combo_confirm'].includes(row.tag) && !used.has(idOf(row)),
  );
  const data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i)),
    cache = new Map(),
    results = [];
  for (const seed of seeds) {
    let found = 0;
    for (const { row, digest } of rows) {
      const id = idOf(row);
      if (!cache.has(id))
        cache.set(id, await prepareCleistaSearch({ snapshot: pool.restore(row), data }));
      const prepared = cache.get(id);
      let trial;
      try {
        trial = playCleistaRoute(prepared, seed);
      } catch (error) {
        if (/Invalid Cleista route/i.test(error.message)) continue;
        throw error;
      }
      if (!trial.verified) continue;
      const mapped = await mapCleistaRoute(
        { prepared, schema, macroBeam: 4, maxStates: 100 },
        trial,
      );
      // 原始输入路线与映射后的宏路线分别验证，训练样本采用后者的决策。
      if (!mapped?.verified) continue;
      results.push({
        ...mapped,
        expected: trial.expected,
        anchorId: id,
        tag: row.tag,
        replayId: row.replay,
        group: String(row.set),
        oppChar: row.opponent,
        round: row.round,
        sha256: digest,
      });
      if (++found === 2) break;
    }
  }
  return results;
}

if (isMainThread) {
  setPriority(0, constants.priority.PRIORITY_BELOW_NORMAL);
  const base = (await json(source)).routes;
  const notations = new Set(base.map((r) => r.cleistaRoute)),
    workers = [];
  try {
    const remaining = seeds.filter((seed) => !notations.has(seed));
    const proposals = (
      await Promise.all(
        Array.from(
          { length: 8 },
          (_, i) =>
            new Promise((ok, fail) => {
              const w = new Worker(new URL(import.meta.url), {
                workerData: { seeds: remaining.filter((_, j) => j % 8 === i), base },
              });
              workers.push(w);
              w.once('error', fail);
              w.once('message', ok);
            }),
        ),
      )
    ).flat();
    // Bipartite matching gives each distinct notation its own independent anchor.
    const choices = Map.groupBy(proposals, (r) => r.expected),
      byAnchor = new Map();
    function assign(name, seen) {
      for (const candidate of choices.get(name)) {
        if (seen.has(candidate.anchorId)) continue;
        seen.add(candidate.anchorId);
        const prior = byAnchor.get(candidate.anchorId);
        if (!prior || assign(prior.expected, seen)) {
          byAnchor.set(candidate.anchorId, candidate);
          return true;
        }
      }
      return false;
    }
    for (const name of choices.keys()) assign(name, new Set());
    if (byAnchor.size) {
      const replay = await buildCleistaDemos({
        poolPath,
        outDir: destination,
        charId: 5,
        schema,
        fromRoutes: source,
        collectDemos: true,
      });
      const demos = [...replay.results[0].demos, ...byAnchor.values()];
      await mkdir(dir, { recursive: true });
      const staging = await mkdtemp(join(dir, '.youmu-diversity-'));
      const next = join(staging, 'verified'),
        prior = join(staging, 'previous');
      await exportCleistaDemos(next, demos, {
        schema,
        audit: replay.audit,
        trimTrailingWaits: true,
      });
      const replacing = existsSync(destination);
      if (replacing) await rename(destination, prior);
      try {
        await rename(next, destination);
      } catch (error) {
        if (replacing) await rename(prior, destination);
        throw error;
      }
      assert.equal(resolve(staging, '..'), resolve(dir));
      await rm(staging, { recursive: true, force: true });
    }
    console.log(
      JSON.stringify({
        added: [...byAnchor.values()].map((r) => [r.expected, r.damage]),
        total: base.length + byAnchor.size,
      }),
    );
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
} else {
  parentPort.postMessage(await findRoutes(workerData.seeds, workerData.base));
}
