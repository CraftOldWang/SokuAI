// 链路 2｜从经典录像为目标角色建立训练清单。先排除留出集，再按对手分配名额，重放验证至少一方取得两胜。
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, readdir, appendFile, readFile } from 'node:fs/promises';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { availableParallelism, constants, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { pathToFileURL } from 'node:url';
import { saveMasterJson } from './master-replay-pool.mjs';
import {
  archive,
  excluded,
  loadFence,
  names,
  out,
  root,
  safeRead,
  sha,
  tutorial,
} from './coach/replay-selection.mjs';
const quiet = () => setPriority(0, constants.priority.PRIORITY_BELOW_NORMAL);
import { loadMatchData } from '../battle/engine.mjs';
import { Ma as initialize } from '../battle/game-rules.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import { parseReplayBinary } from '../ml/replay-io.mjs';

const folder = join(out, 'v5-2-master-manifests');
const roster = Array.from({ length: 20 }, (_, i) => i);
const targets = Object.keys(names).map(Number);
const slash = (path) => path.replaceAll('\\', '/');
const save = (file, data) => saveMasterJson(join(folder, file), data, 2);

async function verify(row, fence, data) {
  const source = await safeRead(row, fence);
  if (!source) return { reject: 'fence' };
  let rep;
  try {
    rep = parseReplayBinary(source.bytes);
  } catch {
    return { reject: 'parser' };
  }
  assert.deepEqual(row.characters, [rep.player1.character.id, rep.player2.character.id]);
  if (
    [rep.player1, rep.player2].some(
      (p) => !p.inputWords.some((w) => w & 112) || new Set(p.inputWords).size <= 2,
    )
  )
    return { reject: 'singleSideIdle' };
  const state = initialize(rep, data, {}),
    step = replayStepper(state, data);
  while (
    state.matchState !== 5 &&
    state.inputIndex < rep.frameCount &&
    state.frame < rep.frameCount + 10000
  ) {
    const i = state.inputIndex;
    step(rep.player1.inputWords[i], rep.player2.inputWords[i]);
    if (state.players.some((p) => p.score === 2)) break;
  }
  const score = state.players.map((p) => p.score);
  if (Math.max(...score) !== 2) return { reject: 'unfinished' };
  return { sha256: source.digest, verified: { ok: true, frameCount: rep.frameCount, score } };
}

async function curate(reserve = false) {
  const selectedChars = reserve ? [5] : targets;
  quiet();
  await mkdir(folder, { recursive: true });
  const fence = await loadFence(),
    paths = [],
    counts = { tutorial: 0, headerOrFence: 0, otherCharacters: 0 };
  assert.equal(fence.hashes.size, 27);
  async function list(dir) {
    for (const e of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, e.name);
      if (e.isDirectory()) await list(path);
      else if (e.isFile() && /\.rep$/i.test(e.name)) {
        if (tutorial(path)) counts.tutorial++;
        else paths.push(slash(relative(root, path)));
      }
    }
  }
  await list(archive);
  const ranked = paths
    .map((file) => ({ file, rank: sha('step3a/' + file) }))
    .sort((a, b) => a.rank.localeCompare(b.rank));
  const groups = selectedChars.map(() => roster.map(() => []));
  for (let i = 0; i < ranked.length; i += 128) {
    const batch = await Promise.all(
      ranked.slice(i, i + 128).map(async ({ file }) => {
        const row = { file, id: basename(file, '.rep'), set: dirname(file) };
        const header = await safeRead(row, fence, true);
        if (!header || !header.characters.every((id) => id < 20)) {
          counts.headerOrFence++;
          return;
        }
        if (
          !header.characters.some((id) => selectedChars.includes(id)) ||
          (reserve && !header.characters.includes(6))
        ) {
          counts.otherCharacters++;
          return;
        }
        return { ...row, ...header };
      }),
    );
    for (const row of batch.filter(Boolean))
      for (const char of new Set(row.characters)) {
        if (selectedChars.includes(char))
          groups[selectedChars.indexOf(char)][
            row.characters[1 - row.characters.indexOf(char)]
          ].push(row);
      }
  }
  const workers = [],
    cache = new Map(),
    used = selectedChars.map(() => new Set()),
    manifests = selectedChars.map(() => []);
  const log = join(folder, reserve ? 'remilia-checks.jsonl' : 'match-checks.jsonl');
  // Resume only digest-verified records from this version of the engine, parser and verifier.
  // 缓存签名覆盖校验脚本、解析器及战斗模块的文件内容；签名变化后重新验证。
  const version = sha(
    Buffer.concat(
      await Promise.all(
        [
          'analysis/curate-master-manifests.mjs',
          'ml/replay-io.mjs',
          ...(await readdir(join(root, 'battle')))
            .filter((f) => f.endsWith('.mjs'))
            .map((f) => 'battle/' + f),
        ].map((f) => readFile(join(root, f))),
      ),
    ),
  );
  try {
    for (const line of (await readFile(log, 'utf8')).trim().split('\n').filter(Boolean)) {
      const { file, result, signature } = JSON.parse(line);
      if (signature === version && result.sha256) cache.set(file, result);
    }
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
  }
  const positions = groups.map(() => roster.map(() => 0)),
    filled = groups.map(() => roster.map(() => 0));
  const quota = (c) => (c === 5 ? 2200 : 700),
    cap = (c) => (c === 5 ? 130 : 45);
  try {
    for (let i = 0; i < Math.min(12, availableParallelism()); i++)
      workers.push(new Worker(new URL(import.meta.url)));
    for (let layer = 1; layer <= (reserve ? 1 : 130); layer++) {
      for (;;) {
        const requests = [];
        for (const [k, char] of selectedChars.entries())
          for (const opp of roster) {
            const cell = groups[k][opp];
            if (reserve) {
              for (const row of cell.slice(positions[k][opp], positions[k][opp] + 72))
                requests.push({ k, opp, row });
              positions[k][opp] += 72;
              continue;
            }
            if (
              filled[k][opp] >= Math.min(layer, cap(char)) ||
              manifests[k].length + requests.filter((r) => r.k === k).length >= quota(char) ||
              positions[k][opp] >= cell.length
            )
              continue;
            requests.push({ k, opp, row: cell[positions[k][opp]++] });
          }
        if (!requests.length) break;
        const unique = [...new Map(requests.map(({ row }) => [row.file, row])).values()];
        const jobs = [];
        for (const row of unique) {
          const prior = cache.get(row.file);
          if (prior?.sha256 && !prior.current) {
            const checked = await safeRead({ ...row, sha256: prior.sha256 }, fence);
            assert.ok(checked);
            prior.current = true;
          }
          if (!prior) jobs.push(row);
        }
        let next = 0;
        const logs = [];
        await Promise.all(
          workers.map(async (w) => {
            while (next < jobs.length) {
              const row = jobs[next++];
              const result = await new Promise((ok, fail) => {
                function done(r) {
                  w.off('error', fail);
                  r.error ? fail(Error(r.error)) : ok(r);
                }
                w.once('message', done);
                w.once('error', fail);
                w.postMessage(row);
              });
              logs.push(JSON.stringify({ signature: version, file: row.file, result }));
              cache.set(row.file, { ...result, current: true });
            }
          }),
        );
        if (logs.length) await appendFile(log, logs.join('\n') + '\n');
        for (const { k, opp, row } of requests) {
          const { reject, verified, sha256 } = cache.get(row.file);
          if (reject || used[k].has(sha256)) continue;
          assert.ok(!excluded({ ...row, sha256 }, fence));
          used[k].add(sha256);
          filled[k][opp]++;
          manifests[k].push({
            ...row,
            id: 'classic-' + sha256,
            file: slash(relative(folder, resolve(root, row.file))),
            ratings: [null, null],
            sha256,
            verified,
          });
        }
      }
      if (layer % 10 === 0)
        console.log(
          'verified',
          layer,
          manifests.map((m) => m.length),
        );
    }
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
  if (reserve) {
    await save('youmu-remilia-reserve.json', {
      targetChar: 5,
      opponent: 6,
      heldOutOverlap: 0,
      availableHeaders: groups[0][6].length,
      replays: manifests[0],
    });
    console.log('Verified Youmu vs Remilia reserve', manifests[0].length);
    return;
  }
  const byCharacter = {};
  for (const [k, c] of targets.entries()) {
    const replays = manifests[k];
    await save(names[c].toLowerCase() + '.json', { targetChar: c, heldOutOverlap: 0, replays });
    byCharacter[names[c]] = {
      count: replays.length,
      byOpponent: filled[k],
      availableHeaders: groups[k].map((g) => g.length),
    };
  }
  await save('summary.json', {
    format: 'classic-master-v1',
    verificationSignature: version,
    heldOutOverlap: 0,
    pinnedIds: fence.ids.size,
    pinnedHashes: fence.hashes.size,
    pinnedSizes: fence.sizes.size,
    pinnedSets: fence.sets.size,
    archiveReplays: paths.length + counts.tutorial,
    screening: counts,
    checks: Object.fromEntries(
      [...Map.groupBy([...cache.values()], (r) => r.reject ?? 'twoRoundWinner')].map(([k, v]) => [
        k,
        v.length,
      ]),
    ),
    byCharacter,
  });
}
async function auditManifests(source) {
  quiet();
  const fence = await loadFence(),
    summary = JSON.parse(await readFile(join(source, 'summary.json'), 'utf8'));
  const log = await readFile(join(source, 'match-checks.jsonl'), 'utf8');
  const checks = log
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
  summary.verificationSignature ??= checks.at(-1).signature;
  const results = new Map(
    checks
      .filter((r) => r.signature === summary.verificationSignature)
      .map((r) => [r.file, r.result]),
  );
  const accepted = [...results.values()].filter((r) => r.verified?.ok),
    hashes = new Set(accepted.map((r) => r.sha256));
  summary.verifiedPaths = accepted.length;
  summary.duplicateVerifiedPaths = accepted.length - hashes.size;
  const cache = new Map(),
    unique = new Set();
  for (const char of targets) {
    const name = names[char],
      file = name.toLowerCase() + '.json',
      bytes = await readFile(join(source, file));
    const { replays } = JSON.parse(bytes),
      seen = new Set(),
      counts = Array(20).fill(0);
    for (const item of replays) {
      const row = { ...item, file: resolve(source, item.file) };
      assert.ok(!excluded(row, fence) && !seen.has(row.sha256));
      assert.ok(
        row.id === 'classic-' + row.sha256 &&
          row.verified.ok &&
          Math.max(...row.verified.score) === 2,
      );
      if (!cache.has(row.file)) cache.set(row.file, (await safeRead(row, fence)).digest);
      assert.equal(cache.get(row.file), row.sha256);
      seen.add(row.sha256);
      unique.add(row.sha256);
      const side = row.characters.indexOf(char);
      assert.ok(side >= 0);
      counts[row.characters[1 - side]]++;
    }
    assert.deepEqual(counts, summary.byCharacter[name].byOpponent);
    Object.assign(summary.byCharacter[name], {
      manifestSha256: sha(bytes),
      distinctPayloads: seen.size,
      duplicateRows: 0,
    });
  }
  const reserveBytes = await readFile(join(source, 'youmu-remilia-reserve.json')).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
  });
  if (reserveBytes) {
    const reserve = JSON.parse(reserveBytes),
      seen = new Set();
    for (const item of reserve.replays) {
      const row = { ...item, file: resolve(source, item.file) };
      assert.ok(
        !seen.has(row.sha256) &&
          !excluded(row, fence) &&
          row.characters.includes(5) &&
          row.characters.includes(6),
      );
      assert.ok(Math.max(...row.verified.score) === 2);
      if (!cache.has(row.file)) cache.set(row.file, (await safeRead(row, fence)).digest);
      assert.equal(cache.get(row.file), row.sha256);
      seen.add(row.sha256);
    }
    summary.remiliaReserve = {
      availableHeaders: reserve.availableHeaders,
      distinctPayloads: seen.size,
      manifestSha256: sha(reserveBytes),
      heldOutOverlap: 0,
    };
  }
  Object.assign(summary, {
    heldOutOverlap: 0,
    uniqueSelectedPayloads: unique.size,
    exclusions: {
      sets: [...fence.sets].sort(),
      ids: [...fence.ids].sort(),
      sizes: [...fence.sizes].sort((a, b) => a - b),
      sha256: [...fence.hashes].sort(),
    },
  });
  await save('summary.json', summary);
}
if (!isMainThread) {
  const [data, fence] = await Promise.all([loadMatchData(roster), loadFence()]);
  parentPort.on('message', async (row) => {
    try {
      parentPort.postMessage(await verify(row, fence, data));
    } catch (e) {
      parentPort.postMessage({ error: e.stack });
    }
  });
} else if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  if (process.argv.includes('--remilia-reserve')) await curate(true);
  else {
    if (!process.argv.includes('--audit')) await curate();
    const source = existsSync(join(folder, 'match-checks.jsonl'))
      ? folder
      : join(root, 'benchmarks/manifests/v5-2-master-manifests');
    await auditManifests(source);
  }
}
