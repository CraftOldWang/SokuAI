// 链路 2｜parseReplayBinary 是宏数据导出仍使用的 v210 解析器，selectCharacterReplays 按角色筛选合格视角。
// 直接运行本文件走旧版逐帧样本导出；宏决策样本由 export-macro-dataset.mjs 写入。
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { cpus } from 'node:os';
import { basename, dirname, relative, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { replayStepper } from '../battle/advance-frame.mjs';
import {
  readBenchmarkExclusions,
  readPartition,
} from '../analysis/pressure/training-snapshot-pool.mjs';
import { loadMatchData } from '../battle/engine.mjs';
import { Ha as fighting, Ma as initialize } from '../battle/game-rules.mjs';
import {
  encodeActionMaskByteV2,
  encodeEgoAction,
  ENV_DIM,
  ENV_DIM_V2,
  extractActionIds,
  extractButtonSupervisionMaskV2,
  extractEnvFeatures,
  extractEnvFeaturesV2,
  extractSelfFeatures,
  extractSelfFeaturesV2,
  SELF_DIM,
  SELF_DIM_V2,
} from './features.mjs';

const DEFAULT_REPLAY_ROOT = resolve(
  '【完整包】非想天则整合包2026-10-18/th123/replay/【联机对战Rep】',
);
const DEFAULT_OUT_DIR = resolve('output/ml-data/youmu-mirror');
const SCRIPT_PATH = fileURLToPath(import.meta.url);

const OWN_RE = /^夕熵[^_]*?\(妖梦\)$/;
const TIMESTAMP_RE = /^\d\d-\d\d-\d\d_\d\d-\d\d-\d\d_/;

function parseArgs(argv) {
  const args = {
    replaysRoot: DEFAULT_REPLAY_ROOT,
    outDir: DEFAULT_OUT_DIR,
    mirrorsOnly: true,
    featureVersion: 1,
    limit: 0,
    concurrency: Math.min(6, Math.max(1, cpus().length)),
    workerManifest: null,
    workerOutPrefix: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const t = argv[i];
    if (t === '--replays') args.replaysRoot = resolve(argv[++i]);
    else if (t === '--manifest') args.manifest = resolve(argv[++i]);
    else if (t === '--target-char') args.targetChar = Number(argv[++i]);
    else if (t === '--min-elo') args.minElo = Number(argv[++i]);
    else if (t === '--benchmark-report') args.benchmarkReport = resolve(argv[++i]);
    else if (t === '--out') args.outDir = resolve(argv[++i]);
    else if (t === '--all-matchups') args.mirrorsOnly = false;
    else if (t === '--mirrors-only') args.mirrorsOnly = true;
    else if (t === '--limit') args.limit = Number(argv[++i]);
    else if (t === '--feature-version') args.featureVersion = Number(argv[++i]);
    else if (t === '--concurrency') args.concurrency = Math.max(1, Number(argv[++i]));
    else if (t === '--worker-manifest') args.workerManifest = resolve(argv[++i]);
    else if (t === '--worker-out') args.workerOutPrefix = resolve(argv[++i]);
    else throw Error('Unknown export option: ' + t);
  }
  if (![1, 2].includes(args.featureVersion)) throw new Error('--feature-version must be 1 or 2');
  if (args.featureVersion === 2 && !argv.includes('--out')) {
    args.outDir = resolve('output/ml-data/youmu-mirror-v2');
  }
  if (
    !args.manifest &&
    (args.targetChar !== undefined || args.minElo !== undefined || args.benchmarkReport)
  )
    throw Error('Character and benchmark filters require --manifest');
  if (args.manifest) {
    if (
      !Number.isInteger(args.targetChar) ||
      args.targetChar < 0 ||
      args.targetChar >= 20 ||
      !Number.isInteger(args.minElo ?? 0) ||
      !args.benchmarkReport ||
      !argv.includes('--out')
    )
      throw Error('Manifest export needs --target-char 0..19, --benchmark-report and --out');
    args.featureVersion = 2;
    args.mirrorsOnly = false;
  }
  return args;
}

function detectXishangYoumuSide(fileName) {
  const stem = fileName.replace(/\.rep$/i, '');
  const stripped = stem.replace(TIMESTAMP_RE, '');
  const idx = stripped.lastIndexOf('_(');
  const namesPart = idx >= 0 ? stripped.slice(0, idx) : stripped;
  const parts = namesPart.split('_');
  if (parts.length < 2) return null;
  // Split player1 and player2 at the boundary right after `)`
  const m = namesPart.match(/^(.+?\([^)]+\))_(.+?\([^)]+\))$/);
  if (!m) return null;
  const p1Own = OWN_RE.test(m[1]);
  const p2Own = OWN_RE.test(m[2]);
  if (p1Own === p2Own) return null;
  return p1Own ? 0 : 1;
}

function parseReplayBinary(buf) {
  if (buf.length < 32 || buf.readUInt32LE(0) !== 210) {
    throw new Error('unsupported replay version');
  }
  if (buf[10] !== 0 || buf[11] !== 1 || buf[12] !== 3 || buf[13] !== 0) {
    throw new Error('unsupported replay header');
  }
  let offset = 14;
  const players = [];
  for (let side = 0; side < 2; side++) {
    const charId = buf[offset];
    const palette = buf[offset + 1];
    const deckSize = buf.readUInt32LE(offset + 2);
    if (charId >= 20 || deckSize > 1024) throw new Error('invalid fighter or deck');
    const deck = new Array(deckSize);
    for (let i = 0; i < deckSize; i++) {
      deck[i] = buf.readUInt16LE(offset + 6 + i * 2);
    }
    const trailingZero = buf.readUInt16LE(offset + 6 + deckSize * 2);
    const unknown = buf[offset + 8 + deckSize * 2];
    players.push({
      character: { id: charId },
      palette,
      deckSize,
      deck,
      side,
      trailingZero,
      unknown,
      inputWords: [],
    });
    offset += 9 + 2 * deckSize;
  }
  const postPlayer = buf[offset];
  const stageId = buf[offset + 1];
  const musicId = buf[offset + 2];
  const randomSeed = buf.readUInt32LE(offset + 3);
  const wordCount = buf.readUInt32LE(offset + 7);
  offset += 11;
  if (buf.length !== offset + 2 * wordCount) {
    throw new Error('invalid input stream length');
  }
  // P1、P2 的 16 位小端输入交错存放，每两个字算一帧；奇数个字时末字不计入双方输入。
  const frameCount = Math.floor(wordCount / 2);
  const p1Words = new Array(frameCount);
  const p2Words = new Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    p1Words[i] = buf.readUInt16LE(offset + i * 4);
    p2Words[i] = buf.readUInt16LE(offset + i * 4 + 2);
  }
  players[0].inputWords = p1Words;
  players[1].inputWords = p2Words;
  return {
    stageId,
    musicId,
    randomSeed,
    postPlayer,
    wordCount,
    frameCount,
    player1: players[0],
    player2: players[1],
  };
}

async function listReplays(dir) {
  const out = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop();
    const entries = await readdir(current, { withFileTypes: true });
    for (const entry of entries) {
      const full = resolve(current, entry.name);
      if (entry.isDirectory()) stack.push(full);
      else if (entry.isFile() && entry.name.toLowerCase().endsWith('.rep')) out.push(full);
    }
  }
  out.sort();
  return out;
}

function writeBuffer(stream, buf) {
  // Chunk buffers are reused once the write callback releases their storage.
  return new Promise((res, rej) => stream.write(buf, (err) => (err ? rej(err) : res())));
}

function closeStream(stream) {
  return new Promise((res, rej) => {
    stream.on('error', rej);
    stream.end(res);
  });
}

async function runWorker(manifestPath, outPrefix, featureVersion) {
  const hasMasks = featureVersion === 2;
  const selfDim = hasMasks ? SELF_DIM_V2 : SELF_DIM;
  const envDim = hasMasks ? ENV_DIM_V2 : ENV_DIM;
  const selfFeatures = hasMasks ? extractSelfFeaturesV2 : extractSelfFeatures;
  const envFeatures = hasMasks ? extractEnvFeaturesV2 : extractEnvFeatures;
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  const dataCache = new Map();
  const getMatchData = async (c1, c2) => {
    const k = c1 <= c2 ? `${c1}:${c2}` : `${c2}:${c1}`;
    if (!dataCache.has(k)) dataCache.set(k, await loadMatchData(c1, c2));
    return dataCache.get(k);
  };

  const selfStream = createWriteStream(`${outPrefix}.self.f32`);
  const envStream = createWriteStream(`${outPrefix}.env.f32`);
  const actsStream = createWriteStream(`${outPrefix}.acts.i16`);
  const targetsStream = createWriteStream(`${outPrefix}.targets.u16`);
  const masksStream = hasMasks ? createWriteStream(`${outPrefix}.masks.u8`) : null;
  const supervisionStream = hasMasks ? createWriteStream(`${outPrefix}.supervision.u8`) : null;

  const episodes = [];
  const selfActCounts = {};
  const oppActCounts = {};
  const dirCounts = new Array(9).fill(0);
  const btnCounts = new Array(6).fill(0);
  const maskedBtnCounts = new Array(6).fill(0);
  let totalFrames = 0;
  let replaysProcessed = 0;

  // Flush in batches of up to 4096 frames to keep I/O fast and memory bounded.
  const CHUNK = 4096;
  const selfChunk = new Float32Array(CHUNK * selfDim);
  const envChunk = new Float32Array(CHUNK * envDim);
  const actsChunk = new Int16Array(CHUNK * 2);
  const targetsChunk = new Uint16Array(CHUNK);
  const masksChunk = hasMasks ? Buffer.alloc(CHUNK) : null;
  const supervisionChunk = hasMasks ? Buffer.alloc(CHUNK) : null;
  let chunkLen = 0;

  const flushChunk = async () => {
    if (chunkLen === 0) return;
    const writes = [
      writeBuffer(selfStream, Buffer.from(selfChunk.buffer, 0, chunkLen * selfDim * 4)),
      writeBuffer(envStream, Buffer.from(envChunk.buffer, 0, chunkLen * envDim * 4)),
      writeBuffer(actsStream, Buffer.from(actsChunk.buffer, 0, chunkLen * 2 * 2)),
      writeBuffer(targetsStream, Buffer.from(targetsChunk.buffer, 0, chunkLen * 2)),
    ];
    if (masksStream) {
      writes.push(writeBuffer(masksStream, masksChunk.subarray(0, chunkLen)));
      writes.push(writeBuffer(supervisionStream, supervisionChunk.subarray(0, chunkLen)));
    }
    await Promise.all(writes);
    chunkLen = 0;
  };

  try {
    for (const item of manifest) {
      const raw = await readFile(item.path);
      const replay = parseReplayBinary(raw);
      const c1 = replay.player1.character.id;
      const c2 = replay.player2.character.id;
      const data = await getMatchData(c1, c2);
      let state = initialize(replay, data, {});
      const stepReplay = replayStepper(state, data);
      const side = item.side;

      let activeEp = null;
      let prevEgoWord = 0;

      const closeEpisode = () => {
        if (activeEp && activeEp.length > 0) episodes.push(activeEp);
        activeEp = null;
        prevEgoWord = 0;
      };

      const maxSteps = replay.frameCount + 10000;
      for (let step = 0; step < maxSteps; step++) {
        if (
          state.matchState === 5 ||
          (state.inputIndex >= replay.frameCount && state.matchState !== fighting)
        ) {
          break;
        }
        const idx = state.inputIndex;
        const p1Word = replay.player1.inputWords[idx] ?? 0;
        const p2Word = replay.player2.inputWords[idx] ?? 0;

        if (state.matchState === fighting && idx < replay.frameCount) {
          if (!activeEp || activeEp.round !== state.currentRound) {
            closeEpisode();
            activeEp = {
              start: totalFrames,
              length: 0,
              round: state.currentRound,
              group: item.group,
              replayId: item.replayId,
              side,
              oppChar: side === 0 ? c2 : c1,
            };
          }

          const sFeat = selfFeatures(state, side, prevEgoWord);
          const eFeat = envFeatures(state, side);
          const [sAct, oAct] = extractActionIds(state, side);
          const rawAction = side === 0 ? p1Word : p2Word;
          const { dir9, buttons6, egoWord } = encodeEgoAction(
            rawAction,
            state.players[side].direction,
          );
          const targetWord = dir9 | (buttons6 << 4);
          const maskByte = hasMasks ? encodeActionMaskByteV2(state, side) : 0x3f;

          selfChunk.set(sFeat, chunkLen * selfDim);
          envChunk.set(eFeat, chunkLen * envDim);
          actsChunk[chunkLen * 2] = sAct;
          actsChunk[chunkLen * 2 + 1] = oAct;
          targetsChunk[chunkLen] = targetWord;
          if (masksChunk) {
            masksChunk[chunkLen] = maskByte;
            supervisionChunk[chunkLen] = extractButtonSupervisionMaskV2(state, side);
          }
          chunkLen += 1;
          totalFrames += 1;
          activeEp.length += 1;
          prevEgoWord = egoWord;

          selfActCounts[sAct] = (selfActCounts[sAct] ?? 0) + 1;
          oppActCounts[oAct] = (oppActCounts[oAct] ?? 0) + 1;
          dirCounts[dir9] += 1;
          for (let b = 0; b < 6; b++) {
            const bit = 1 << b;
            if (buttons6 & bit) {
              btnCounts[b] += 1;
              if (!(maskByte & bit)) maskedBtnCounts[b] += 1;
            }
          }

          if (chunkLen >= CHUNK) await flushChunk();
        } else {
          closeEpisode();
        }

        state = stepReplay(p1Word, p2Word);
      }
      closeEpisode();
      replaysProcessed += 1;
    }
    await flushChunk();
  } finally {
    await Promise.all(
      [selfStream, envStream, actsStream, targetsStream, masksStream, supervisionStream]
        .filter(Boolean)
        .map(closeStream),
    );
  }

  const summaryPath = `${outPrefix}.summary.json`;
  await writeFile(
    summaryPath,
    JSON.stringify({
      totalFrames,
      replaysProcessed,
      episodes,
      selfActCounts,
      oppActCounts,
      dirCounts,
      btnCounts,
      ...(hasMasks ? { maskedBtnCounts } : {}),
    }),
  );
}

function spawnWorker(manifestPath, outPrefix, featureVersion) {
  return new Promise((res, rej) => {
    const child = spawn(
      process.execPath,
      [
        SCRIPT_PATH,
        '--worker-manifest',
        manifestPath,
        '--worker-out',
        outPrefix,
        '--feature-version',
        String(featureVersion),
      ],
      { stdio: ['ignore', 'inherit', 'pipe'] },
    );
    let err = '';
    child.stderr.on('data', (d) => {
      err += d;
    });
    child.on('close', (code) => {
      if (code === 0) res();
      else rej(new Error(err.trim() || `Worker exited with code ${code}`));
    });
  });
}

async function appendFile(dstStream, srcPath) {
  for await (const chunk of createReadStream(srcPath)) {
    await writeBuffer(dstStream, chunk);
  }
}

export async function selectCharacterReplays(args) {
  let rows,
    sets,
    heldRows = [],
    heldSizes;
  if (args.verifiedManifest) {
    const data = await readFile(args.manifest);
    if (createHash('sha256').update(data).digest('hex') !== args.verifiedManifest) {
      throw Error('Verified training manifest SHA-256 mismatch');
    }
    ({ replays: rows } = JSON.parse(data));
    if (
      !Array.isArray(rows) ||
      rows.some(
        (row) =>
          !row.verified?.ok ||
          row.set == null ||
          !/^[a-f0-9]{64}$/.test(row.sha256) ||
          !Number.isSafeInteger(row.bytes) ||
          row.bytes <= 0,
      )
    ) {
      throw Error('Expected verified training replay provenance');
    }
    sets = new Set();
  } else if (args.excludePinnedBeforeRead) {
    const pinned = await readBenchmarkExclusions();
    const manifest = JSON.parse(await readFile(args.manifest, 'utf8'));
    const extra = args.benchmarkReport
      ? await readPartition(args.manifest, args.benchmarkReport)
      : undefined;
    sets = new Set([...pinned.sets, ...(extra?.sets ?? [])]);
    heldSizes = new Set([...pinned.heldSizes, ...(extra?.heldRows.map((row) => row.bytes) ?? [])]);
    rows = manifest.replays.filter(
      (row) =>
        row.verified?.ok &&
        row.set != null &&
        !sets.has(String(row.set)) &&
        !pinned.heldIds.has(row.id),
    );
  } else {
    ({ rows, sets, heldRows } = await readPartition(args.manifest, args.benchmarkReport));
  }
  const fileOf = (row) => resolve(dirname(args.manifest), row.file);
  const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
  // Size also excludes renamed byte-identical copies before the first payload read.
  if (heldRows.length) heldSizes = new Set(heldRows.map((row) => row.bytes));
  const heldHashes = new Set(heldRows.map((row) => row.sha256).filter(Boolean));
  // 角色和分数按侧筛选，回放内容按摘要去重；同一录像可能有两个合格视角。
  const selected = [],
    seen = new Set();
  for (const row of rows) {
    const sides = [0, 1].filter((side) => {
      const rating = row.ratings?.[side];
      return (
        row.characters[side] === args.targetChar &&
        (Number.isFinite(rating)
          ? rating >= (args.minElo ?? 0)
          : args.allowUnrated && rating == null)
      );
    });
    if (!sides.length) continue;
    const path = fileOf(row);
    if (args.verifiedManifest && (await stat(path)).size !== row.bytes) {
      throw Error('Verified training replay size mismatch: ' + row.id);
    }
    if (heldSizes && (heldSizes.has(row.bytes) || heldSizes.has((await stat(path)).size))) continue;
    const bytes = await readFile(path),
      hash = digest(bytes);
    if (args.verifiedManifest && hash !== row.sha256)
      throw Error('Verified training replay SHA-256 mismatch: ' + row.id);
    if (seen.has(hash) || heldHashes.has(hash)) continue;
    const replay = parseReplayBinary(bytes),
      players = [replay.player1, replay.player2];
    if (
      bytes.length !== row.bytes ||
      replay.frameCount !== row.verified.frameCount ||
      players.some((p, i) => p.character.id !== row.characters[i])
    )
      throw Error('Manifest mismatch: ' + row.id);
    seen.add(hash);
    for (const side of sides) {
      selected.push({
        path,
        replayId: row.id,
        group: String(row.set),
        side,
        oppCharId: players[1 - side].character.id,
        recordedFrames: replay.frameCount,
        rating: row.ratings[side],
        deck: players[side].deck,
        hash,
      });
      if (args.limit && selected.length >= args.limit) break;
    }
    if (args.limit && selected.length >= args.limit) break;
  }
  if (new Set(selected.map((x) => x.group)).size < 2)
    throw Error('Need at least two qualifying sets');
  return { selected, skipped: { heldOutSets: sets.size }, heldSets: [...sets].sort() };
}

export async function selectReplays(args) {
  if (args.manifest) return selectCharacterReplays(args);
  const hasMasks = args.featureVersion === 2;
  const allFiles = await listReplays(args.replaysRoot);
  const seenHashes = new Set();
  const selected = [];
  let skippedDup = 0;
  let skippedNonMirror = 0;
  let skippedInvalid = 0;
  let skippedOwnChar = 0;

  for (const filePath of allFiles) {
    const name = basename(filePath);
    const side = detectXishangYoumuSide(name);
    if (side === null && args.playerFilter !== 'any') continue;
    const group = basename(dirname(filePath));
    // A capped V2 sample needs two opponent groups for the BC train/validation split.
    const needSecondGroup = hasMasks && args.limit > 1 && selected.length === args.limit;
    if (needSecondGroup && group === selected[0].group) continue;

    const raw = await readFile(filePath);
    const sha = createHash('sha256').update(raw).digest('hex');
    if (seenHashes.has(sha)) {
      skippedDup += 1;
      continue;
    }
    let parsed;
    try {
      parsed = parseReplayBinary(raw);
    } catch {
      skippedInvalid += 1;
      continue;
    }
    const p1 = parsed.player1.character.id;
    const p2 = parsed.player2.character.id;
    const ownChar = side === 0 ? p1 : p2;
    const target = args.targetChar ?? 5;
    if (args.playerFilter === 'any' ? p1 !== target && p2 !== target : ownChar !== 5) {
      skippedOwnChar += 1;
      continue;
    }
    if (args.mirrorsOnly && (p1 !== 5 || p2 !== 5)) {
      skippedNonMirror += 1;
      continue;
    }
    seenHashes.add(sha);
    if (needSecondGroup) selected.pop();
    selected.push({
      path: filePath,
      replayId: sha.slice(0, 16),
      group,
      side: args.playerFilter === 'any' ? (p1 === target ? 0 : 1) : side,
      mirror: p1 === target && p2 === target,
      oppCharId: p1 === target ? p2 : p1,
      recordedFrames: parsed.frameCount,
    });
    if (
      args.limit > 0 &&
      selected.length >= args.limit &&
      (!hasMasks || args.limit === 1 || selected.some((item) => item.group !== group))
    )
      break;
  }

  if (selected.length === 0) {
    throw new Error('No matching replays found for export');
  }

  return { selected, skipped: { skippedDup, skippedNonMirror, skippedInvalid, skippedOwnChar } };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const hasMasks = args.featureVersion === 2;
  if (args.workerManifest && args.workerOutPrefix) {
    await runWorker(args.workerManifest, args.workerOutPrefix, args.featureVersion);
    return;
  }
  const t0 = performance.now();
  const { selected, skipped, heldSets } = await selectReplays(args);
  console.log(
    `Selected ${selected.length} unique replay(s) (mirrorsOnly=${args.mirrorsOnly}, ` +
      Object.entries(skipped)
        .map(([key, count]) => `${key}=${count}`)
        .join(', ') +
      ').',
  );

  await mkdir(args.outDir, { recursive: true });
  const tmpDir = await mkdtemp(resolve(args.outDir, '.tmp-'));

  const workerCount = Math.min(args.concurrency, selected.length);
  const buckets = Array.from({ length: workerCount }, () => []);
  selected.forEach((item, i) => buckets[i % workerCount].push(item));

  const workerPromises = buckets.map(async (bucket, wIdx) => {
    const mPath = resolve(tmpDir, `manifest-${wIdx}.json`);
    const outPrefix = resolve(tmpDir, `shard-${wIdx}`);
    await writeFile(mPath, JSON.stringify(bucket));
    await spawnWorker(mPath, outPrefix, args.featureVersion);
    return outPrefix;
  });

  const prefixes = await Promise.all(workerPromises);

  // Merge shards into final contiguous binary files.
  const outSelf = createWriteStream(resolve(args.outDir, 'self.f32'));
  const outEnv = createWriteStream(resolve(args.outDir, 'env.f32'));
  const outActs = createWriteStream(resolve(args.outDir, 'acts.i16'));
  const outTargets = createWriteStream(resolve(args.outDir, 'targets.u16'));
  const outMasks = hasMasks ? createWriteStream(resolve(args.outDir, 'masks.u8')) : null;
  const outSupervision = hasMasks
    ? createWriteStream(resolve(args.outDir, 'supervision.u8'))
    : null;

  const episodes = [];
  const selfActCounts = {};
  const oppActCounts = {};
  const dirCounts = new Array(9).fill(0);
  const btnCounts = new Array(6).fill(0);
  const maskedBtnCounts = new Array(6).fill(0);
  let totalFrames = 0;
  let totalReplays = 0;

  try {
    for (const prefix of prefixes) {
      const summary = JSON.parse(await readFile(`${prefix}.summary.json`, 'utf8'));
      const baseOffset = totalFrames;
      for (const ep of summary.episodes) {
        episodes.push({ ...ep, start: ep.start + baseOffset });
      }
      for (const [k, v] of Object.entries(summary.selfActCounts)) {
        selfActCounts[k] = (selfActCounts[k] ?? 0) + v;
      }
      for (const [k, v] of Object.entries(summary.oppActCounts)) {
        oppActCounts[k] = (oppActCounts[k] ?? 0) + v;
      }
      for (let i = 0; i < 9; i++) dirCounts[i] += summary.dirCounts[i];
      for (let i = 0; i < 6; i++) {
        btnCounts[i] += summary.btnCounts[i];
        if (hasMasks) maskedBtnCounts[i] += summary.maskedBtnCounts[i];
      }
      totalFrames += summary.totalFrames;
      totalReplays += summary.replaysProcessed;

      await appendFile(outSelf, `${prefix}.self.f32`);
      await appendFile(outEnv, `${prefix}.env.f32`);
      await appendFile(outActs, `${prefix}.acts.i16`);
      await appendFile(outTargets, `${prefix}.targets.u16`);
      if (outMasks) {
        await appendFile(outMasks, `${prefix}.masks.u8`);
        await appendFile(outSupervision, `${prefix}.supervision.u8`);
      }
    }
  } finally {
    await Promise.all(
      [outSelf, outEnv, outActs, outTargets, outMasks, outSupervision]
        .filter(Boolean)
        .map(closeStream),
    );
  }

  await rm(tmpDir, { recursive: true, force: true });

  const elapsedMs = performance.now() - t0;
  const meta = {
    generatedAt: new Date().toISOString(),
    mirrorsOnly: args.mirrorsOnly,
    ...(args.manifest
      ? {
          charId: args.targetChar,
          minElo: args.minElo ?? 0,
          maskPrevInput: true,
          delay: 0,
          heldSets,
          replaySides: selected.map(({ path, deck, ...row }) => row),
        }
      : {}),
    selfDim: hasMasks ? SELF_DIM_V2 : SELF_DIM,
    envDim: hasMasks ? ENV_DIM_V2 : ENV_DIM,
    ...(hasMasks
      ? {
          featureVersion: args.featureVersion,
          hasMasks,
          maskSchema: 'runtime-and-supervision-v2',
          maskedBtnCounts,
          unmaskedBtnCounts: btnCounts.map((count, i) => count - maskedBtnCounts[i]),
          skipped,
        }
      : {}),
    totalFrames,
    totalReplays,
    totalEpisodes: episodes.length,
    uniqueGroups: new Set(episodes.map((e) => e.group)).size,
    elapsedMs: Math.round(elapsedMs),
    exportFps: Math.round(totalFrames / (elapsedMs / 1000)),
    dirCounts,
    btnCounts,
    topSelfActions: Object.entries(selfActCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 30),
    topOppActions: Object.entries(oppActCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 30),
    episodes,
  };

  if (args.manifest) {
    const split = spawnSync(
      'python',
      [fileURLToPath(new URL('./replay_split.py', import.meta.url))],
      { input: JSON.stringify(episodes.map((ep) => ep.group)), encoding: 'utf8' },
    );
    if (split.error || split.status !== 0) throw split.error ?? Error(split.stderr);
    const folds = JSON.parse(split.stdout);
    await writeFile(
      resolve(args.outDir, 'split.json'),
      JSON.stringify({ ...folds, heldOutSets: heldSets }, null, 2) + '\n',
    );
  }
  await writeFile(resolve(args.outDir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n', 'utf8');
  console.log(
    `Export complete: ${totalReplays} replays, ${episodes.length} rounds/episodes, ${totalFrames} fighting frames in ${(elapsedMs / 1000).toFixed(1)}s (${meta.exportFps} FPS)`,
  );
  console.log(`Output written to: ${relative(process.cwd(), args.outDir).replace(/\\/g, '/')}`);
}

export { DEFAULT_REPLAY_ROOT, parseReplayBinary };

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await main();
