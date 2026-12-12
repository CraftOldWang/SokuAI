// 链路五 · 为教练分析分发录像和对局任务，工作线程回传指标或拒收原因。
import assert from 'node:assert/strict';
import { constants, getPriority, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
const workerEntry = new URL(import.meta.url);
export function quiet() {
  const p = constants.priority.PRIORITY_BELOW_NORMAL;
  setPriority(0, p);
  assert.equal(getPriority(), p);
}
export async function withWorkers<T>(
  run: (dispatch: (tasks: readonly object[]) => Promise<Record<string, any>[]>) => Promise<T>,
  count = 1,
  entry = workerEntry,
) {
  quiet();
  const workers: Worker[] = [];
  try {
    for (let i = 0; i < count; i++)
      workers.push(
        new Worker(entry, {
          execArgv: [],
          workerData: { coachWorker: entry.href === workerEntry.href },
        }),
      );
    return await run(async (tasks) => {
      const results = new Array<Record<string, any>>(tasks.length);
      let next = 0;
      const completed = await Promise.allSettled(
        workers.map(async (worker) => {
          while (next < tasks.length) {
            const i = next++;
            results[i] = await new Promise((ok, fail) => {
              const clear = () => {
                worker.off('message', message);
                worker.off('error', error);
                worker.off('exit', exit);
              };
              const error = (e: unknown) => {
                  clear();
                  fail(e);
                },
                exit = (code: number) => error(Error('worker exit ' + code));
              const message = (r: Record<string, any>) => {
                clear();
                r.error ? fail(Error(r.error)) : ok(r);
              };
              worker.once('message', message);
              worker.once('error', error);
              worker.once('exit', exit);
              worker.postMessage(tasks[i]);
            });
          }
        }),
      );
      const failure = completed.find((r) => r.status === 'rejected');
      if (failure) throw failure.reason;
      return results;
    });
  } finally {
    await Promise.all(
      workers
        .filter((w) => w.threadId !== -1)
        .map(
          (w) =>
            new Promise((done) => {
              w.once('exit', done);
              w.postMessage({ type: 'close' });
            }),
        ),
    );
  }
}
if (!isMainThread && workerData?.coachWorker) {
  const { analyzeReplay, analyzeBO3 } = await import('./combat-metrics.ts');
  const { dataFor } = await import('../../datasets/snapshots/match-data.ts');
  const { parseReplayBinary } = await import('../../datasets/replay-io.ts');
  const { loadFence, safeRead, json } = await import('./replay-selection.ts');
  let fence;
  parentPort!.on('message', async (t) => {
    if (t.type === 'close') return parentPort!.close();
    try {
      if (t.type === 'human') {
        const read = await safeRead(t.row, (fence ??= await loadFence()));
        // 未通过来源筛查的录像直接拒收，避免送入解析和统计。
        if (!read || typeof read.bytes === 'number')
          return parentPort!.postMessage({ reject: 'pre-read fence' });
        const { bytes, digest } = read;
        let rep;
        try {
          rep = parseReplayBinary(bytes);
        } catch {
          return parentPort!.postMessage({ reject: 'parser', digest });
        }
        assert.deepEqual(t.row.characters, [rep.player1.character.id, rep.player2.character.id]);
        if (t.row.verified) assert.equal(rep.frameCount, t.row.verified.frameCount);
        if (
          [rep.player1, rep.player2].some(
            (p) => !p.inputWords.some((w) => w & 112) || new Set(p.inputWords).size <= 2,
          )
        )
          return parentPort!.postMessage({ reject: 'single-side-idle', digest });
        const result = analyzeReplay(rep, await dataFor(t.row.characters), t.row.id, undefined, {
          collectClips: false,
        });
        if (Math.max(...result.score) !== 2)
          return parentPort!.postMessage({ reject: 'unfinished', digest });
        assert.ok(
          result.sides.every((s) => Object.keys(s.hist).length),
          'Missing action taps',
        );
        for (const s of result.sides) delete s.clips;
        parentPort!.postMessage({ digest, result });
      } else {
        let batch;
        if (t.type === 'live') {
          const { main } = await import('../benchmarks/eval-bot.ts');
          const j = t.job;
          const { mkdtemp, rm } = await import('node:fs/promises');
          const { join } = await import('node:path');
          const { tmpdir } = await import('node:os');
          const dir = await mkdtemp(join(tmpdir(), 'th123-live-coach-'));
          try {
            const filename = join(dir, 'match.json');
            await main(
              [
                '--model',
                j.model,
                '--opponent',
                j.opponent,
                '--mode',
                'full-match',
                '--matches',
                t.matches,
                '--seed',
                j.seed,
                '--owned-playback',
                '--temp',
                j.temp,
                '--btn-temp',
                j.btnTemp,
                '--opp-temp',
                j.oppTemp,
                '--opp-btn-temp',
                j.oppBtnTemp,
                '--deck',
                j.deckMode,
                ...(j.decks
                  ? ['--p1-deck', j.decks[0].join(','), '--p2-deck', j.decks[1].join(',')]
                  : []),
                '--max-frames',
                j.maxFramesPerRound,
                '--match-frame-limit',
                j.matchFrameLimit,
                '--audit',
                '--record-inputs',
                ...(['v2', 'direct'].includes(j.suite)
                  ? ['--neutral', '--projectile-neutral']
                  : []),
                '--out',
                filename,
              ].map(String),
            );
            batch = await json(filename);
          } finally {
            await rm(dir, { force: true, recursive: true });
          }
        } else batch = (await json(t.file)).batch;
        const data = await dataFor([batch.p1Char, batch.oppChar]);
        const matches = batch.matchResults.map((m: Record<string, any>) => ({
          ...analyzeBO3(batch, m, data, t.label + ' seed ' + m.seed),
          seed: m.seed,
          decks: batch.decks,
        }));
        parentPort!.postMessage({ matches });
      }
    } catch (e) {
      parentPort!.postMessage({ error: e instanceof Error ? e.stack : String(e) });
    }
  });
}
