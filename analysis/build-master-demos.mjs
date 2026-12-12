// 链路六 · 按角色从 V5.2 快照池或锚点清单生成 Cleista 演示，妖梦的搜索分片执行后统一导出。
import { existsSync } from 'node:fs';
import assert from 'node:assert/strict';
import { constants, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { join } from 'node:path';
import { names, out, json } from './coach/replay-selection.mjs';
import { exportCleistaDemos } from './combo/cleista-macro-mapper.mjs';
import { buildCleistaDemos } from './combo/build-cleista-demos.mjs';
const folder = join(out, 'cleista-demos-v5-2');
if (isMainThread) {
  setPriority(0, constants.priority.PRIORITY_BELOW_NORMAL);
  const workers = [];
  try {
    const ids = process.argv.slice(2).length
      ? process.argv.slice(2).map(Number)
      : [5, 0, 2, 6, 7, 13];
    function run(task) {
      return new Promise((ok, fail) => {
        const w = new Worker(new URL(import.meta.url), { workerData: task });
        workers.push(w);
        w.once('error', fail);
        w.once('message', ok);
      });
    }
    const results = await Promise.allSettled(
      ids.map(async (char) => {
        if (char !== 5) return run({ char });
        const count = 8;
        const batches = await Promise.all(
          Array.from({ length: count }, (_, index) => run({ char, shard: { index, count } })),
        );
        // 先按原顺序合并各分片，再截取前 65 条，避免分片完成顺序影响入选路线。
        const demos = batches
          .flatMap((b) => b.results[0].demos)
          .sort((a, b) => a.order - b.order)
          .slice(0, 65);
        const audit = batches[0].audit;
        for (const b of batches) assert.deepEqual(b.audit, audit);
        assert.equal(new Set(demos.map((d) => d.anchorId)).size, demos.length);
        await exportCleistaDemos(join(folder, 'youmu'), demos, {
          schema: 'youmu-allchar-macro-v5',
          valGroups: 1,
          audit,
          trimTrailingWaits: true,
        });
        return {
          name: 'youmu',
          routes: demos.length,
          topDamage: Math.max(...demos.map((d) => d.damage)),
        };
      }),
    );
    for (const r of results) if (r.status === 'rejected') throw r.reason;
    console.log(results.map((r) => r.value));
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
} else {
  const { char, shard } = workerData,
    name = names[char].toLowerCase();
  const generated = join(out, 'v5-2-master-manifests', name + '-anchors.json');
  const poolPath =
    char === 5
      ? join(out, 'grpo-snapshots-v5-2.json')
      : existsSync(generated) ? generated : join(out, '../../benchmarks/manifests/v5-2-master-manifests', name + '-anchors.json');
  let attempted = 0,
    verified = 0;
  const result = await buildCleistaDemos({
    poolPath,
    outDir: join(folder, name),
    charId: char,
    schema: char === 5 ? 'youmu-allchar-macro-v5' : 'generic-macro-v3',
    tags: char === 5 ? ['combo_confirm', 'remilia_22b', '22b_crush'] : ['combo_confirm'],
    onAnchor(row) {
      attempted++;
      verified += Number(row.damage > 0);
      if (attempted % 10 === 0)
        console.log(name, shard?.index ?? '', attempted + ' anchors', verified + ' routes');
    },
    preferCombo: true,
    trimTrailingWaits: true,
    maxTicks: 4000,
    maxLength: 4,
    maxDemos: shard ? 12 : 32,
    shard,
    collectDemos: Boolean(shard),
  });
  if (shard) parentPort.postMessage(result);
  else {
    assert.ok(result.results[0]?.folder);
    const { routes } = await json(join(folder, name, 'routes.json'));
    assert.ok(routes.every((r) => r.decisions.at(-1).macroId !== 0));
    parentPort.postMessage({
      name,
      ...result.results[0],
      topDamage: Math.max(...routes.map((r) => r.damage)),
    });
  }
}
