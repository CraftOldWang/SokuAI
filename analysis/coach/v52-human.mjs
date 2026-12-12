// 链路五 · 为 V5.2 教练校准选择妖梦人类录像，回放后汇总指标并记录各对手样本的来源。
import { resolveReplayPath } from '../../ml/replay-io.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { constants, getPriority, setPriority } from 'node:os';
import { atomic, output } from './v52-tapes.mjs';

const sha = (b) => createHash('sha256').update(b).digest('hex');
const read = async (path) => JSON.parse(await readFile(path, 'utf8'));
const pathTo = (name) => join(output, '..', name);
const root = resolve(output, '../../..');
const fields = [
  'uncancelled623C',
  'uncancelledPerCast',
  'uncancelled623CFrames',
  'punished623C',
  'raw603Whiff',
  'raw604Whiff',
  '3[A]Uncovered',
  '6[A]Uncovered',
  'allLoopAttempts',
  'consecutiveLoops',
  'loopStarts',
  'loopRepeats',
  'loopEscapedByFoe',
  'escape2dd',
  'escape28',
];
async function select() {
  const proof = await read(join(output, 'dataset-selection.json'));
  const bytes = await readFile(resolve(root, proof.master.source));
  assert.equal(sha(bytes), proof.master.sourceManifestSha256);
  const master = JSON.parse(bytes);
  assert.equal(master.heldOutOverlap, 0);
  const train = (
    await Promise.all(
      [
        [proof.modern.source, proof.modern.sourceManifestSha256],
        [proof.master.selection, proof.master.selectionManifestSha256],
      ].map(async ([path, digest]) => {
        const bytes = await readFile(resolve(root, path));
        assert.equal(sha(bytes), digest);
        const m = JSON.parse(bytes);
        assert.equal(m.heldOutOverlap, 0);
        return m.replays;
      }),
    )
  ).flat();
  const demo = await read(join(root, 'benchmarks/demos/cleista-demos-v5-2/youmu/routes.json')),
    grpo = await read(pathTo('grpo-snapshots-v5-2.json'));
  const sources = [
    ...train.map((r) => [r.id, r.sha256, r.set]),
    ...demo.routes.map((r) => [r.replayId, r.sha256, r.group]),
    ...grpo.snapshots.map((r) => [r.replay, r.sha256, r.set]),
  ];
  const ids = new Set(sources.map((x) => x[0])),
    hashes = new Set(sources.map((x) => x[1])),
    sets = new Set(sources.map((x) => String(x[2])));
  const byOpponent = Array.from({ length: 20 }, () => []),
    used = new Map(),
    rows = [];
  for (const r of master.replays) {
    // 同时检查训练录像 ID、内容摘要和比赛组，避免同场素材进入校准集。
    if (ids.has(r.id) || hashes.has(r.sha256) || sets.has(String(r.set))) continue;
    assert.ok(r.verified.ok && r.sha256 && r.id && r.set);
    const side = r.characters.indexOf(5);
    assert.ok(side >= 0);
    byOpponent[r.characters[1 - side]].push({
      ...r,
      side,
      file: resolveReplayPath(dirname(resolve(root, proof.master.source)), r.file),
      rank: sha('round2-human-gates/' + r.sha256),
    });
  }
  const available = byOpponent.map((rs) => rs.length);
  while (rows.length < 100) {
    const initial = rows.length;
    for (const options of byOpponent) {
      options.sort(
        (a, b) => (used.get(a.set) ?? 0) - (used.get(b.set) ?? 0) || a.rank.localeCompare(b.rank),
      );
      const r = options.shift();
      if (!r) continue;
      rows.push(r);
      used.set(r.set, (used.get(r.set) ?? 0) + 1);
      if (rows.length === 100) break;
    }
    assert.ok(rows.length > initial, 'Too few disjoint human games');
  }
  assert.equal(new Set(rows.map((r) => r.sha256)).size, 100);
  return {
    rows,
    audit: {
      manifestSha256: proof.master.sourceManifestSha256,
      selectedListSha256: sha(rows.map((r) => r.sha256).join('\n')),
      heldOutOverlap: master.heldOutOverlap,
      trainingIdOverlap: 0,
      trainingPayloadOverlap: 0,
      trainingSetOverlap: 0,
      trainingSources: { bc: train.length, demo: demo.routes.length, grpo: grpo.snapshots.length },
      availableByOpponent: available,
      distinctSets: used.size,
      selectedByOpponent: byOpponent.map(
        (_, id) => rows.filter((r) => r.characters[1 - r.side] === id).length,
      ),
    },
  };
}
async function play(rows) {
  const { analyzeReplay } = await import('./combat-metrics.mjs');
  const { dataFor } = await import('../forensic-v4-3.mjs');
  const { parseReplayBinary } = await import('../../ml/replay-io.mjs');
  const { group } = await import('./v52-report.mjs');
  const rates = [];
  for (const r of rows) {
    const bytes = await readFile(r.file);
    assert.equal(sha(bytes), r.sha256);
    assert.equal(bytes.length, r.bytes);
    const rep = parseReplayBinary(bytes);
    assert.deepEqual([rep.player1.character.id, rep.player2.character.id], r.characters);
    assert.equal(rep.frameCount, r.verified.frameCount);
    const m = analyzeReplay(rep, await dataFor(r.characters), 'calibration', undefined, {
      collectClips: false,
      requireActionHooks: true,
    });
    assert.deepEqual(m.score, r.verified.score);
    const source = {
      candidate: 'human',
      score: [m.score[r.side], m.score[1 - r.side]],
      stop: 'match-complete',
      youmu: m.sides[r.side],
      opponentCounts: m.sides[1 - r.side].counts,
    };
    const raw = group([source], null, null, false).metrics;
    rates.push(Object.fromEntries(fields.map((k) => [k, raw[k]])));
  }
  return rates;
}
if (!isMainThread && workerData?.humanV52) {
  const { parentPort } = await import('node:worker_threads');
  parentPort.postMessage(await play(workerData.rows));
} else if (isMainThread) {
  const { band } = await import('./statistics.mjs');
  const { rows, audit } = await select();
  setPriority(0, constants.priority.PRIORITY_NORMAL);
  assert.equal(getPriority(), 0);
  const workers = [0, 1].map(
    (i) =>
      new Worker(new URL(import.meta.url), {
        workerData: { humanV52: true, rows: rows.filter((_, j) => j % 2 === i) },
      }),
  );
  try {
    const all = (
      await Promise.all(
        workers.map(
          (w) =>
            new Promise((ok, fail) => {
              w.once('message', ok);
              w.once('error', fail);
              w.once('exit', (code) => {
                if (code) fail(Error('Calibration worker exit ' + code));
              });
            }),
        ),
      )
    ).flat();
    assert.equal(all.length, 100);
    const metrics = {};
    for (const k of fields) {
      const v = all.map((r) => r[k]),
        n = v.reduce((s, x) => s + x.n, 0),
        d = v.reduce((s, x) => s + x.d, 0);
      metrics[k] = {
        n,
        d,
        value: d
          ? ((['uncancelled623CFrames', 'allLoopAttempts', 'loopStarts'].includes(k) ? 1000 : 100) *
              n) /
            d
          : null,
        band: band(v.map((x) => x.value)),
      };
    }
    const report = { matches: all.length, audit, metrics };
    await atomic(
      join(output, 'coach-human-calibration.json'),
      JSON.stringify(report, null, 2) + '\n',
    );
    console.log('Calibration', JSON.stringify(audit));
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
