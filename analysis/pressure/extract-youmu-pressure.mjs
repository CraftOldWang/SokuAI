// 链路六 · 并行回放录像并缓存压制轨迹，再调用报告模块汇总妖梦的压制行为。
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { readFile, writeFile, mkdir, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve, join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { loadMatchData, ids, readReplay, observer, walk } from './pressure-engine.mjs';

async function mine({ items, root, cache }) {
  const data = await loadMatchData(ids);
  for (const item of items) {
    const replay = await readReplay(resolve(root, item.file), item);
    const obs = observer(data);
    const end = walk(replay, data, obs);
    if (end.inputIndex !== replay.frameCount && end.matchState !== 5)
      throw Error('Incomplete replay: ' + item.id);
    const sides = obs.sides.map(({ actions, contacts, events, exits, coverage }) => ({
      actions,
      contacts,
      events,
      exits,
      coverage,
    }));
    await writeFile(
      join(cache, item.id + '.json'),
      JSON.stringify({
        version: 3,
        rounds: obs.rounds,
        sides,
        frames: end.frame,
        inputs: end.inputIndex,
        score: end.players.map((p) => p.score),
      }),
    );
    parentPort.postMessage(item.id);
  }
}
async function pool(items, count, params) {
  let done = 0;
  await Promise.all(
    Array.from(
      { length: count },
      (_, i) =>
        new Promise((ok, fail) => {
          const worker = new Worker(new URL(import.meta.url), {
            workerData: { ...params, items: items.filter((_, j) => j % count === i) },
          });
          worker.on('message', () => {
            if (++done % 25 === 0) console.log(done + '/' + items.length + ' replays');
          });
          worker.on('error', fail);
          worker.on('exit', (code) => (code ? fail(Error('Worker exited ' + code)) : ok()));
        }),
    ),
  );
}
async function main() {
  const argv = process.argv.slice(2),
    arg = (key, def) => (argv.includes(key) ? argv[argv.indexOf(key) + 1] : def);
  const workers = Number(arg('--workers', 4));
  if (!Number.isInteger(workers) || workers < 1 || workers > 4)
    throw Error('--workers must be 1..4');
  const manifestPath = resolve(
    arg('--manifest', 'output/external-replays/soku-top10-high/manifest.json'),
  );
  const manifest = JSON.parse(await readFile(manifestPath));
  const root = dirname(manifestPath),
    items = manifest.replays;
  if (
    items.length !== 250 ||
    new Set(items.map((r) => r.id)).size !== 250 ||
    items.flatMap((r) => r.characters).filter((c) => c === 5).length !== 275 ||
    !ids.every((id) => items.filter((r) => r.oppId === id).length === 25)
  )
    throw Error('Unexpected Top-10 corpus');
  const cache = arg('--cache', null) ?? (await mkdtemp(join(tmpdir(), 'youmu-pressure-')));
  await mkdir(cache, { recursive: true });
  const fingerprint = createHash('sha256')
    .update(JSON.stringify(manifest))
    .update(await readFile(new URL('./pressure-engine.mjs', import.meta.url)))
    .digest('hex');
  if (!argv.includes('--resume')) {
    await pool(items, workers, { root, cache });
    await writeFile(join(cache, 'corpus.sha256'), fingerprint);
  } else if ((await readFile(join(cache, 'corpus.sha256'), 'utf8')) !== fingerprint)
    // 恢复任务时，缓存指纹必须与本次语料一致。
    throw Error('Stale cache');
  if (argv.includes('--mine-only') && argv.includes('--cache')) return;
  const { report } = await import('./pressure-report.mjs');
  await report({ manifest, root, cache, out: resolve(arg('--out', 'output/analysis')) });
  if (!argv.includes('--cache')) await rm(cache, { recursive: true });
}
if (!isMainThread) await mine(workerData);
else if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1]))
  await main();
