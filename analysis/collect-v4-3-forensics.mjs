// V4.3 取证数据采集入口。
// 分批处理人类录像和模型案例，并汇集留出集核验资料。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { readReplay } from './pressure/pressure-engine.mjs';
import { audit, auditCombat, currentAudit, dataFor } from './forensic-v4-3.mjs';
import {
  batch,
  cases,
  hash,
  json,
  matches,
  prior,
  read,
  work,
  write,
  models,
} from './run-v4-3-evaluation.mjs';
const { readSplit } = await import('./combo/split.mjs');
const root = 'output/analysis/';
const archived = root + 'ppo-macro-v4-2-forensics/';
async function human(lane, lanes) {
  const rows = await json(archived + 'human-2500.json');
  const corpus = 'data/web-collect-rep/soku-elo-tiers/';
  const manifest = await json(corpus + 'manifest.json');
  assert.equal(rows.length, 40);
  for (const [index, row] of rows.entries()) {
    if (index % lanes !== lane) continue;
    const out = work + 'audit-human-' + index + '.json';
    if (await current(out)) continue;
    const item = manifest.replays.find(
      (r) => r.tier === 'elo_2500' && corpus + r.file === row.file,
    );
    assert.ok(item, row.file);
    assert.equal(await hash(row.file), row.sha256);
    const replay = await readReplay(row.file, item);
    const result = audit(
      replay,
      await dataFor(row.ids),
      row.sides.map((s) => s.side),
    );
    const { extension, forensicRevision, ...normal } = result;
    assert.deepEqual(
      normal,
      Object.fromEntries(Object.keys(normal).map((key) => [key, row[key]])),
      row.file,
    );
    await write(out, { file: row.file, sha256: row.sha256, ids: row.ids, ...result });
  }
}
async function exists(file) {
  return json(file).then(
    () => true,
    (e) => {
      if (e.code === 'ENOENT') return false;
      throw e;
    },
  );
}
async function current(file) {
  return json(file).then(
    (r) => (Array.isArray(r) ? r : [r]).every(currentAudit),
    (e) => {
      if (e.code === 'ENOENT') return false;
      throw e;
    },
  );
}
async function newCases(lane, lanes) {
  const jobs = (await cases())
    .filter((row) => ['v2', 'legacy'].includes(row.suite))
    .flatMap((row) => matches(row).map((seed) => batch(row, seed)));
  const archiveKeys = ['sakuya-final', 'remilia-final', 'yuyuko-best', 'iku-bc', 'iku-final'];
  const old = archiveKeys.flatMap((key) => prior.combat.final.rivals[key].sources);
  for (const [i, src] of [...jobs, ...old].entries()) {
    if (i % lanes !== lane || !(await exists(src))) continue;
    const out = work + 'audit-' + src.split('/').at(-1);
    if (await current(out)) continue;
    await write(out, await auditCombat(await json(src)));
    console.log('Audited', src);
  }
}
async function holdout() {
  const split = await readSplit();
  const baseline = await read('pressure-benchmark-baseline');
  const held = (await read('tech-catch-benchmark-v4-2')).heldReplays;
  assert.deepEqual(
    split.benchmark.map(({ id, set, sha256 }) => ({ id, set, sha256 })),
    held,
  );
  const ikuRoot = 'data/web-collect-rep/soku-iku-high/';
  const iku = new Map((await json(ikuRoot + 'manifest.json')).replays.map((row) => [row.id, row]));
  const cleistaRoot = 'data/web-collect-rep/soku-cleista/';
  const cleista = (await json(cleistaRoot + 'manifest.json')).replays;
  for (const row of cleista.filter((r) => split.sets.has(String(r.set)))) {
    split.ids.add(row.id);
    split.hashes.add(await hash(resolve(cleistaRoot, row.file)));
  }
  const rivalRoot = 'data/web-collect-rep/soku-rivals-high/';
  const rivals = new Map(
    (await json(rivalRoot + 'manifest.json')).replays.map((row) => [row.id, row]),
  );
  const sources = new Map();
  for (const [dir, rows] of [
    [ikuRoot, iku],
    [rivalRoot, rivals],
    ['data/web-collect-rep/soku-top10-high/', split.byId],
  ]) {
    for (const [id, row] of rows) {
      if (!sources.has(id))
        sources.set(id, {
          ...row,
          path: resolve(dir, row.file),
          digest: dir.includes('top10') ? row.sha256 : null,
        });
    }
  }
  async function source(id) {
    const row = sources.get(id);
    assert.ok(row, id);
    row.digest ??= await hash(row.path);
    return row;
  }
  const zero = () => ({ sets: 0, replayIds: 0, sha256: 0 });
  const check = (counts, id, set, sha256) => {
    counts.sets += Number(split.sets.has(String(set)));
    counts.replayIds += Number(split.ids.has(id));
    counts.sha256 += Number(split.hashes.has(sha256));
  };
  const pools = {};
  const rivalry = ['sakuya', 'yuyuko', 'reimu', 'remilia', 'iku'];
  const commands = await Promise.all(
    rivalry.map((id) => json(root + 'generic-macro-rivals-v2/' + id + '-train-command.json')),
  );
  const poolNames = [
    'pressure-train-snapshots-top10',
    'combo-train-snapshots-v4-3-top10',
    'specialist-train-snapshots-v4-3-top10',
    'combo-train-snapshots-v4-top10',
    'specialist-train-snapshots-top10',
    ...commands.map((cmd) =>
      cmd[cmd.indexOf('--combo-pool') + 1].split(/[\\/]/).at(-1).slice(0, -5),
    ),
  ];
  for (const name of new Set(poolNames)) {
    const { snapshots } = await read(name),
      overlap = zero();
    let synthetic = 0;
    const sourceKeys = new Set();
    for (const s of snapshots) {
      const row = sources.has(s.replay) ? await source(s.replay) : null;
      if (!row) {
        assert.equal(s.replay, 'v4-3-remilia-seed-' + s.seed);
        assert.equal(s.set, s.replay);
        assert.ok(s.seed >= 101 && s.seed <= 160 && /^[a-f0-9]{64}$/.test(s.sha256));
        synthetic++;
      } else assert.equal(row.set, s.set);
      const sha = row?.digest ?? s.sha256;
      sourceKeys.add(sha);
      check(overlap, s.replay, s.set, sha);
    }
    assert.deepEqual(overlap, zero(), name);
    pools[name] = {
      snapshots: snapshots.length,
      synthetic,
      uniqueSourceHashes: sourceKeys.size,
      overlap,
    };
  }
  const bcData = {};
  const datasets = [
    'youmu-top10-high1500-macro-v4',
    'youmu-iku-high100-macro-v4',
    ...commands.map((cmd) => cmd[cmd.indexOf('--parity-data') + 1].split(/[\\/]/).at(-1)),
  ];
  for (const name of new Set(datasets)) {
    const { replayIds, episodes } = await json('output/ml-data/' + name + '/meta.json'),
      overlap = zero();
    const groups = new Map();
    for (const id of replayIds) {
      const row = await source(id);
      groups.set(id, String(row.set));
      check(overlap, id, row.set, row.digest);
    }
    for (const ep of episodes) assert.equal(String(ep.group), groups.get(ep.replayId), ep.replayId);
    assert.deepEqual(overlap, zero(), name);
    bcData[name] = { replayIds: replayIds.length, episodes: episodes.length, overlap };
  }
  const protectedFiles = [
    root + 'ppo-macro-v4-2-report.md',
    root + 'ppo-macro-v4-2-report.json',
    root + 'neutral-benchmark-v4-2.md',
    ...['youmu_ppo_macro_v4_1', 'youmu_ppo_macro_v4_2'].flatMap((name) =>
      ['', '_final'].map((suffix) => inferenceModelPath(name + suffix)),
    ),
  ];
  const checksums = Object.fromEntries(
    await Promise.all(protectedFiles.map(async (file) => [file, await hash(file)])),
  );
  assert.equal(checksums[models.v42], prior.checkpoints.final.sha256);
  await write(work + 'holdout.json', {
    snapshots: [baseline.snapshots.length, 60, 40],
    heldSets: split.sets.size,
    pinnedReplayIds: held.length,
    protectedReplayIds: split.ids.size,
    protectedReplayHashes: split.hashes.size,
    pools,
    bcData,
    checksums,
  });
}
if (
  process.argv[1] &&
  resolve(process.argv[1]) === resolve('analysis/collect-v4-3-forensics.mjs')
) {
  const [mode, lane = '0', lanes = '1'] = process.argv.slice(2);
  if (mode === 'holdout') await holdout();
  else if (mode === 'human') await human(+lane, +lanes);
  else await newCases(+lane, +lanes);
}
