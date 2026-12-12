// 链路 2｜从 .rep 重放双方输入，在决策点提取特征、合法掩码和逆推标签。每行对应一个宏步，dt 记录其跨度。
import {
  tapeFor,
  inverse,
  forcedSpan,
  flightDirection,
  flightMacro,
} from './macro-replay-labeler.mjs';
import { selectMacroReplays } from './replay-sets.mjs';
import * as generic from './generic-macros.mjs';
import { spawn } from 'node:child_process';
import { pipeline } from 'node:stream/promises';
import { createReadStream, createWriteStream, closeSync, openSync, writeSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { availableParallelism, endianness } from 'node:os';
import { dirname, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadMacroMatchData } from './macro-match-data.mjs';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { Ha as fighting, Ma as initialize } from '../battle/game-rules.mjs';
import { DEFAULT_REPLAY_ROOT, parseReplayBinary } from './replay-io.mjs';
import {
  MACRO_V5_SCHEMA,
  YOUMU_MACRO_LAYOUTS,
  GENERIC_MACRO_V2_SCHEMA,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  GENERIC_MACRO_ENV_DIM,
  CARD_EMBED_VOCAB,
  CARD_EMBED_DIM,
  HAND_SLOTS,
  ENV_DIM_V2,
  SELF_DIM_V2,
  extractHandCardTokens,
  macroEnvFeatures,
  extractSelfFeaturesV2,
} from './features.mjs';
// Prime the worker's combined provider before loading macro defaults.
if (process.argv[2] === '--worker' && ['all', 'v3', 'v4', 'v5'].includes(process.argv[5]))
  await loadMacroMatchData(true);
const {
  createCancelClock,
  createMacroExecutor,
  DEFAULT_HOLD_CADENCE,
  DELAY_BUCKETS,
  MACRO_COUNT,
  MACRO_EXTRA_DIM,
  MACRO_NAMES,
  CARD_ONLY_CADENCE,
  didCycleHand,
  extractMacroExtraFeatures,
  extractMacroMasks,
  hasMacroDecision,
} = await import('./macros.mjs');

const SELF_DIM = SELF_DIM_V2 + MACRO_EXTRA_DIM;
const CHUNK = 1024;
// 各列独立连续存储，行号相同。self.f32、env.f32 的行宽取自 schema；acts.i16 每行依次存己方、对手 actionId。
// macro_masks.u8 每个宏占一字节；delay_masks.u8 同宽，每字节的第 k 位表示该宏允许第 k 个延迟桶。
// targets.u16 低字节为宏、高字节为延迟桶索引；flags.u8 保存监督标志，dt.u16 为该步跨越的引擎帧数。
const FILES = {
  'self.f32': [Float32Array, SELF_DIM],
  'env.f32': [Float32Array, ENV_DIM_V2],
  'acts.i16': [Int16Array, 2],
  'macro_masks.u8': [Uint8Array, MACRO_COUNT],
  'delay_masks.u8': [Uint8Array, MACRO_COUNT],
  'targets.u16': [Uint16Array, 1],
  'flags.u8': [Uint8Array, 1],
  'dt.u16': [Uint16Array, 1],
};
// 妖梦 v4/v5 和通用 v3 另写 self_card_ids.bin、opp_card_ids.bin，每侧每行按手牌顺序存五个小端 uint16。
const CARD_FILES = {
  ...FILES,
  'self_card_ids.bin': [Uint16Array, HAND_SLOTS],
  'opp_card_ids.bin': [Uint16Array, HAND_SLOTS],
};
const ENTRY = new Map([
  [6, 5],
  [7, 6],
  [8, 7],
  [208, 8],
  [209, 9],
  [210, 10],
  [211, 8],
  [212, 9],
  [200, 11],
  [201, 12],
  [202, 11],
  [203, 12],
  [220, 21],
  [222, 22],
  [223, 23],
  [224, 24],
  [226, 23],
  [225, 24],
  [180, 25],
  [181, 26],
  [197, 25],
  [198, 26],
  [199, 27],
  ...[300, 301, 306, 320, 321, 322, 323].map((id) => [id, 28]),
  [330, 29],
  [303, 30],
  [308, 30],
  [311, 30],
  [304, 31],
  [302, 32],
  [307, 32],
  [309, 33],
  [400, 34],
  [404, 34],
  [402, 35],
  [406, 35],
  [401, 36],
  [410, 37],
  [414, 37],
  [412, 38],
  [416, 38],
  [411, 39],
  [415, 39],
  [305, 40],
  [408, 41],
  [418, 42],
  [690, 54],
]);
for (const [slot, base] of [500, 520, 540, 560].entries()) {
  for (let variant = 0; variant < 3; variant++) {
    const first = base + 5 * variant;
    ENTRY.set(first, 43 + 2 * slot);
    ENTRY.set(first + 1, 44 + 2 * slot);
  }
}
ENTRY.set(572, 49);
ENTRY.set(573, 50);
const REENTRY = new Set([303, 305, 330, 540]);

export function realizedEvent(old, p, actionable = false, v4 = false) {
  const id = p.actionId;
  const cycled = v4
    ? didCycleHand(old, p)
    : p.inputData.keyInput.changeCard === 4 &&
      old.inputData.keyInput.changeCard !== 3 &&
      old.hand.cards.length > 1;
  if (cycled) return { macro: 52, id, kind: 'cycle' };
  if (v4) {
    const kind = generic.cardEvent(old, p);
    if (kind) return { macro: kind === 'upgrade' ? 54 : 51, id, kind };
    if (id === 690 || (id >= 600 && id < 700 && id === old.actionId)) return null;
  }
  if (p.mem[2108] && !old.mem[2108]) return { macro: 51, id, kind: 'penny' };
  const entered =
    id !== old.actionId ||
    (REENTRY.has(id) &&
      p.currentFrame === 0 &&
      (old.currentFrame > 0 || p.sequenceId !== old.sequenceId) &&
      p.poseFrame === 0 &&
      p.poseId === 0);
  if (!entered) return null;
  if (id === 214) return { macro: flightMacro(flightDirection(p)), id, kind: 'entry' };
  if (id === 690) return { macro: 54, id, kind: 'upgrade' };
  if (p.hand.used.length > old.hand.used.length || (id >= 600 && id < 700)) {
    return { macro: 51, id, kind: 'card' };
  }
  if (actionable && id === 540 && old.actionId === 540 && p.sequenceId !== old.sequenceId) {
    const c = p.inputData.keyInput.c > 0 || (p.inputData.commandCombination & 64) !== 0;
    return { macro: c ? 48 : 47, id, kind: 'entry' };
  }
  return ENTRY.has(id)
    ? { macro: ENTRY.get(id), id, kind: 'entry' }
    : id >= 300
      ? { macro: null, id, kind: 'entry' }
      : null;
}

function stats() {
  return {
    steps: 0,
    frames: 0,
    valid: 0,
    cancels: 0,
    validCancels: 0,
    multiDelay: 0,
    commands: 0,
    cancelCommands: 0,
    forcedSteps: 0,
    forcedFrames: 0,
    splitHolds: 0,
    missedPairs: {},
    failures: {},
    macroCounts: Array(MACRO_COUNT).fill(0),
    delayCounts: Array(6).fill(0),
    cancelDelays: Object.fromEntries(
      ['hit', 'block', 'other'].map((key) => [key, Array(6).fill(0)]),
    ),
  };
}

export function compareMacroExports(baseline, current) {
  function counts(meta) {
    const sum = (start, end) => meta.macroCounts.slice(start, end).reduce((a, b) => a + b, 0);
    return {
      steps: meta.steps,
      valid: meta.valid,
      wait: meta.macroCounts[0],
      waitShare: meta.macroCounts[0] / meta.valid,
      attacks: sum(28, 43),
      specials: sum(43, 51),
      cardAndCharge: meta.macroCounts.slice(51, 55),
      commands: meta.commands,
      cancelCommands: meta.cancelCommands,
      failures: meta.failures,
    };
  }
  return {
    baseline: baseline.schema,
    current: current.schema,
    before: counts(baseline),
    after: counts(current),
  };
}

function addStats(to, from) {
  for (const [key, value] of Object.entries(from)) {
    if (typeof value === 'number') to[key] = (to[key] ?? 0) + value;
    else addStats(to[key], value);
  }
}

function writer(folder, envDim, selfDim, files) {
  const columns = Object.entries(files).map(([name, [Type, baseWidth]]) => {
    const width = name === 'env.f32' ? envDim : name === 'self.f32' ? selfDim : baseWidth;
    return { width, buffer: new Type(CHUNK * width), fd: openSync(resolve(folder, name), 'w') };
  });
  let offset = 0;
  function flush() {
    for (const { fd, buffer, width } of columns) {
      const bytes = Buffer.from(buffer.buffer, 0, offset * width * buffer.BYTES_PER_ELEMENT);
      for (let start = 0; start < bytes.length;)
        start += writeSync(fd, bytes, start, bytes.length - start);
    }
    offset = 0;
  }
  return {
    add(values) {
      for (let i = 0; i < values.length; i++) {
        const { buffer, width } = columns[i];
        if (width === 1) buffer[offset] = values[i];
        else buffer.set(values[i], offset * width);
      }
      if (++offset === CHUNK) flush();
    },
    close() {
      try {
        flush();
      } finally {
        for (const c of columns) closeSync(c.fd);
      }
    },
  };
}

export function encodeMacroStep(label, masks) {
  const valid = label.reason === null;
  const cancel = masks.isCancelContext;
  const delayBits = masks.delayMask[label.macro];
  // flags 的位 0 表示标签有效，位 1 表示可取消上下文，位 2 表示所选宏有多个合法延迟桶。
  const multiple = (delayBits & (delayBits - 1)) !== 0;
  if (
    !label.dt ||
    label.dt > 65535 ||
    !(delayBits & (1 << label.bucket)) ||
    (!cancel && masks.delayMask.some((bits) => bits >= 2))
  )
    throw new Error('Invalid generated row');
  return {
    valid,
    cancel,
    multiple,
    flags: Number(valid) | (Number(cancel) << 1) | (Number(multiple) << 2),
    target: label.macro | (label.bucket << 8),
  };
}

function youmuLayout(schema) {
  return YOUMU_MACRO_LAYOUTS['youmu-allchar-macro-' + schema];
}

async function worker(manifestPath, folder, schema, myonDeliveryGate) {
  const genericMode = schema.startsWith('generic-');
  const genericV3 = schema.startsWith('generic-v3:');
  const charId = genericMode
    ? Number(schema.slice(genericV3 ? 'generic-v3:'.length : 'generic-'.length))
    : undefined;
  const v5 = schema === 'v5',
    v4 = schema === 'v4' || v5,
    v3 = schema === 'v3' || v4;
  const hasCardTokens = genericV3 || v4;
  const all = genericMode || v3 || schema === 'all',
    actionable = schema !== 'v1';
  if (hasCardTokens && endianness() !== 'LE')
    throw new Error('Macro card export requires little-endian typed arrays');
  const masksFor = genericMode ? generic.extractMacroMasks : extractMacroMasks;
  const featuresFor = genericMode ? generic.extractMacroExtraFeatures : extractMacroExtraFeatures;
  const items = JSON.parse(await readFile(manifestPath, 'utf8'));
  const summary = stats(),
    episodes = [];
  const data = genericMode
    ? await loadMatchData([...new Set([charId, ...items.map((i) => i.oppCharId)])])
    : await loadMacroMatchData(all);
  const layout = youmuLayout(schema);
  const envDim = layout?.envDim ?? (all ? GENERIC_MACRO_ENV_DIM : ENV_DIM_V2);
  const selfDim = layout?.selfDim ?? (genericV3 ? GENERIC_MACRO_V3_SELF_DIM : SELF_DIM);
  const out = writer(folder, envDim, selfDim, hasCardTokens ? CARD_FILES : FILES);
  const self = new Float32Array(selfDim),
    acts = new Int16Array(2);
  const maskOptions = {
    data,
    generic: genericMode,
    charId,
    actionable,
    v3,
    v4,
    v5,
    exactHold: v3,
    myonDeliveryGate,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint8Array(MACRO_COUNT),
  };
  if (genericV3) maskOptions.macroSchema = GENERIC_MACRO_V3_SCHEMA;
  maskOptions.executor = genericMode ? generic.createMacroExecutor : createMacroExecutor;
  maskOptions.labelEvent = genericMode
    ? (old, p) => generic.labelGenericEvent(old, p, maskOptions)
    : (old, p) => realizedEvent(old, p, actionable, v4);
  const scanOptions = {
    ...maskOptions,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint8Array(MACRO_COUNT),
  };
  const hasChoice = (state, side) =>
    hasMacroDecision(state, side, masksFor(state, side, scanOptions));
  try {
    for (const item of items) {
      const replay = parseReplayBinary(await readFile(item.path));
      let state = initialize(replay, data, {});
      const side = item.side;
      const { inputWords: p1 } = replay.player1,
        { inputWords: p2 } = replay.player2;
      while (
        state.matchState !== 5 &&
        state.inputIndex < replay.frameCount &&
        state.frame < replay.frameCount + 10000
      ) {
        if (state.matchState !== fighting) {
          state = advance(state, p1[state.inputIndex], p2[state.inputIndex], data, {});
          continue;
        }
        const clock = v3 && createCancelClock();
        const tape = tapeFor(state, replay, data, side, actionable, maskOptions);
        const episode = {
          start: summary.steps,
          length: 0,
          frames: 0,
          round: state.currentRound,
          group: item.group,
          replayId: item.replayId,
          side,
          oppChar: state.players[1 - side].characterId,
          valid: 0,
          outOfRange: 0,
        };
        do {
          if (v3) maskOptions.cancelContactAge = clock(state, side);
          const masks = masksFor(state, side, maskOptions);
          const p = state.players[side];
          const forced =
            actionable &&
            !hasMacroDecision(state, side, masks) &&
            !(masks.macroMask[52] && tape.get(1).event?.macro === 52);
          const label = forced
            ? { macro: 0, bucket: 0, ...forcedSpan(tape, side, hasChoice) }
            : inverse(tape, side, data, masks, actionable);
          const { valid, cancel, multiple, flags, target } = encodeMacroStep(label, masks);
          self.set(extractSelfFeaturesV2(state, side));
          self.set(featuresFor(state, side, maskOptions), SELF_DIM_V2);
          const env = macroEnvFeatures(state, side, envDim, data);
          if (!self.every(Number.isFinite) || !env.every(Number.isFinite))
            throw new Error('Nonfinite features');
          acts[0] = p.actionId;
          acts[1] = state.players[1 - side].actionId;
          episode.valid += Number(valid);
          episode.outOfRange += Number(acts[1] < 0 || acts[1] > 1023);
          const row = [self, env, acts, masks.macroMask, masks.delayMask, target, flags, label.dt];
          if (hasCardTokens) {
            const { selfCards, oppCards } = extractHandCardTokens(state, side);
            row.push(selfCards, oppCards);
          }
          out.add(row);
          episode.length++;
          episode.frames += label.dt;
          summary.steps++;
          summary.frames += label.dt;
          if (forced) {
            summary.forcedSteps++;
            summary.forcedFrames += label.dt;
          }
          if (label.split) summary.splitHolds++;
          if (cancel) summary.cancels++;
          if (valid) {
            summary.valid++;
            summary.commands += Number(label.command);
            summary.macroCounts[label.macro]++;
            summary.delayCounts[label.bucket]++;
            if (cancel) {
              summary.validCancels++;
              if (multiple) summary.multiDelay++;
              if (label.command) {
                summary.cancelCommands++;
                const collision = tape.get(label.dt - 1).state.players[side].collisionType;
                summary.cancelDelays[
                  collision === 2 ? 'block' : collision === 1 || collision === 7 ? 'hit' : 'other'
                ][label.bucket]++;
              }
            }
          } else {
            if (!forced || label.missed)
              summary.failures[label.reason] = (summary.failures[label.reason] ?? 0) + 1;
            if (label.missed) {
              const pair = `${label.reason}:${p.actionId}>${label.missed.id}`;
              summary.missedPairs[pair] = (summary.missedPairs[pair] ?? 0) + 1;
            }
          }
          if (v3) for (let i = 1; i < label.dt; i++) clock(tape.get(i).state, side);
          state = tape.get(label.dt).state;
          tape.consume(label.dt);
        } while (!tape.end(state));
        episodes.push(episode);
      }
    }
  } finally {
    out.close();
  }
  await writeFile(resolve(folder, 'summary.json'), JSON.stringify({ summary, episodes }));
  console.log(
    `Shard ${items.length} replays, ${summary.frames} frames, ${summary.steps} steps (${summary.valid} verified)`,
  );
}

function startWorker(manifest, folder, schema, gate) {
  return new Promise((resolveWorker, reject) => {
    const processWorker = spawn(
      process.execPath,
      [fileURLToPath(import.meta.url), '--worker', manifest, folder, schema, String(gate)],
      { stdio: 'inherit', windowsHide: true },
    );
    processWorker.once('error', reject);
    processWorker.once('exit', (code, signal) =>
      code === 0 ? resolveWorker() : reject(new Error(`Worker failed: ${code ?? signal}`)),
    );
  });
}

function perspectives(selected, playerFilter) {
  return selected.flatMap((entry) =>
    entry.eligibleSides
      ? entry.eligibleSides.map((side) => ({ ...entry, side }))
      : playerFilter === 'any' && entry.mirror
        ? [entry, { ...entry, side: 1 }]
        : [entry],
  );
}

export function summarizeAllMatchups(episodes, selected, playerFilter) {
  const sides = perspectives(selected, playerFilter);
  const played = new Set(episodes.map((e) => e.replayId + '/' + e.side));
  const emptyPerspectives = sides
    .filter((e) => !played.has(e.replayId + '/' + e.side))
    .map(({ replayId, side, oppCharId, recordedFrames }) => ({
      replayId,
      side,
      oppCharId,
      recordedFrames,
    }));
  const perCharacter = Array.from({ length: 20 }, (_, id) => {
    const rows = episodes.filter((e) => e.oppChar === id);
    const sum = (key) => rows.reduce((n, e) => n + e[key], 0);
    return {
      id,
      replays: selected.filter((e) => e.oppCharId === id).length,
      decisions: sum('length'),
      valid: sum('valid'),
      outOfRange: sum('outOfRange'),
    };
  });
  return {
    totalPerspectives: sides.length,
    emptyPerspectives,
    perCharacter,
    outOfRangeOppAct: perCharacter.reduce((n, c) => n + c.outOfRange, 0),
  };
}

async function main(argv) {
  if (argv[0] === '--worker') return worker(argv[1], argv[2], argv[3], argv[4] === 'true');
  const args = {
    outDir: resolve('output/ml-data/youmu-mirror-macro-v1'),
    replaysRoot: DEFAULT_REPLAY_ROOT,
    limit: 0,
    concurrency: Math.min(12, availableParallelism()),
    mirrorsOnly: true,
    featureVersion: 2,
    schema: 'v1',
  };
  const keys = {
    '--out': 'outDir',
    '--replays': 'replaysRoot',
    '--limit': 'limit',
    '--concurrency': 'concurrency',
    '--schema': 'schema',
    '--feature-version': 'featureVersion',
  };
  if (argv.includes('--v5')) {
    if (argv.includes('--schema')) throw Error('Choose --v5 or --schema');
    argv = argv.flatMap((arg) => (arg === '--v5' ? ['--schema', 'v5'] : [arg]));
  }
  const explicitSchema = argv.indexOf('--schema');
  if (explicitSchema >= 0 && argv[explicitSchema + 1] === GENERIC_MACRO_V3_SCHEMA) {
    argv.splice(explicitSchema, 2, '--generic-macro-v3');
  }
  const schemaArg = argv.indexOf('--schema');
  if (schemaArg >= 0 && argv[schemaArg + 1] === MACRO_V5_SCHEMA) argv[schemaArg + 1] = 'v5';
  const versionArg = argv.indexOf('--feature-version');
  const genericV3 = argv.includes('--generic-macro-v3');
  if (genericV3 && argv.includes('--generic-macro'))
    throw Error('Choose one generic macro version');
  const genericMode = genericV3 || argv.includes('--generic-macro');
  const all =
    genericMode ||
    argv.includes('--all-matchups') ||
    (schemaArg >= 0 && ['v3', 'v4', 'v5'].includes(argv[schemaArg + 1])) ||
    (versionArg >= 0 && [3, 4, 5].includes(Number(argv[versionArg + 1])));
  if (genericMode) {
    args.concurrency = 1;
    args.targetChar = NaN;
    args.allowUnrated = argv.includes('--allow-unrated');
    keys['--target-char'] = 'targetChar';
    keys['--min-elo'] = 'minElo';
    keys['--manifest'] = 'replaysRoot';
    keys['--verified-manifest-sha256'] = 'verifiedManifest';
    argv = argv.filter(
      (v) => !['--generic-macro', '--generic-macro-v3', '--allow-unrated'].includes(v),
    );
  }
  if (!genericMode && argv[schemaArg + 1] === 'v5') {
    args.targetChar = 5;
    args.allowUnrated = argv.includes('--allow-unrated');
    argv = argv.filter((v) => v !== '--allow-unrated');
    keys['--min-elo'] = 'minElo';
    keys['--manifest'] = 'replaysRoot';
    keys['--verified-manifest-sha256'] = 'verifiedManifest';
  }
  const gateArg = argv.indexOf('--myon-gate');
  let gate;
  if (gateArg >= 0) {
    const value = argv[gateArg + 1];
    const explicit = value && !value.startsWith('--');
    if (explicit && !['true', 'false'].includes(value))
      throw Error('Expected --myon-gate true or false');
    gate = value !== 'false';
    argv.splice(gateArg, explicit ? 2 : 1);
  }
  args.mirrorsOnly = !all;
  args.playerFilter = all ? 'any' : 'default';
  keys['--workers'] = 'concurrency';
  keys['--player-filter'] = 'playerFilter';
  keys['--benchmark-report'] = 'benchmarkReport';
  argv = argv.filter((v) => v !== '--all-matchups');
  for (let i = 0; i < argv.length; i += 2) {
    const key = keys[argv[i]],
      value = argv[i + 1];
    if (!key || !value) throw new Error(`Invalid option ${argv[i]}`);
    args[key] = ['schema', 'playerFilter', 'verifiedManifest'].includes(key)
      ? value
      : key === 'minElo' || typeof args[key] === 'number'
        ? Number(value)
        : resolve(value);
  }
  if (args.replaysRoot === DEFAULT_REPLAY_ROOT && !argv.includes('--player-filter'))
    args.playerFilter = 'any';
  if (
    !Number.isSafeInteger(args.limit) ||
    args.limit < 0 ||
    !Number.isSafeInteger(args.concurrency) ||
    args.concurrency < 1
  ) {
    throw new Error('Invalid limit or concurrency');
  }
  if (versionArg >= 0 && ![2, 3, 4, 5].includes(args.featureVersion))
    throw new Error('Unsupported macro feature version');
  if (!genericMode && args.featureVersion >= 3 && schemaArg < 0)
    args.schema = `v${args.featureVersion}`;
  const v5 = args.schema === 'v5',
    v4 = args.schema === 'v4' || v5,
    v3 = args.schema === 'v3';
  const layout = youmuLayout(args.schema);
  const featureVersion = layout?.featureVersion ?? (genericV3 ? 3 : 2);
  if (!['v1', 'v2', 'v3', 'v4', 'v5'].includes(args.schema))
    throw new Error('Unsupported macro schema');
  if (versionArg >= 0 && featureVersion !== args.featureVersion)
    throw new Error('Macro schema and feature version disagree');
  if (args.schema === 'v2' && !argv.includes('--out'))
    args.outDir = resolve('output/ml-data/youmu-mirror-macro-v2');
  if (!['any', 'default'].includes(args.playerFilter)) throw new Error('Invalid player filter');
  if (all) {
    if (!v3 && !v4) args.schema = 'v2';
    if (!argv.includes('--out'))
      args.outDir = resolve(
        'output/ml-data/youmu-allchar-macro-' + (v3 || v4 ? args.schema : 'v1'),
      );
  }
  const start = performance.now();
  if (
    args.verifiedManifest &&
    (!(genericV3 || v5) ||
      args.benchmarkReport ||
      !argv.includes('--manifest') ||
      !/^[a-f0-9]{64}$/.test(args.verifiedManifest))
  ) {
    throw Error(
      'Verified manifest SHA-256 requires a pre-audited generic V3 or Youmu V5 --manifest',
    );
  }
  if (
    v5 &&
    (args.allowUnrated || argv.includes('--manifest') || args.minElo !== undefined) &&
    (!args.verifiedManifest ||
      !Number.isFinite(args.minElo) ||
      args.minElo < 0 ||
      args.playerFilter !== 'any')
  ) {
    throw Error(
      'Youmu V5 Elo selection requires --manifest, --verified-manifest-sha256, --min-elo and any-player selection',
    );
  }
  if (genericMode) {
    if (args.minElo !== undefined && (!Number.isFinite(args.minElo) || args.minElo < 0))
      throw Error('Invalid --min-elo');
    if (args.allowUnrated && args.minElo === undefined)
      throw Error('--allow-unrated requires --min-elo');
    if (
      !Number.isInteger(args.targetChar) ||
      args.targetChar < 0 ||
      args.targetChar > 19 ||
      args.playerFilter !== 'any' ||
      v3 ||
      v4
    )
      throw Error('Generic macros require --target-char 0..19 and any-player selection');
    if (!argv.includes('--out'))
      args.outDir = resolve(
        `output/ml-data/generic-macro-${genericV3 ? 'v3-' : ''}${args.targetChar}`,
      );
  }
  const { selected, skipped, heldSets } = await selectMacroReplays({
    ...args,
    featureVersion: 2,
    excludePinnedBeforeRead: genericV3,
  });
  const count = Math.min(args.concurrency, selected.length);
  const hasCardTokens = v4 || genericV3;
  const names = Object.keys(hasCardTokens ? CARD_FILES : FILES);
  const workerSchema = genericMode
    ? `${genericV3 ? 'generic-v3:' : 'generic-'}${args.targetChar}`
    : v3 || v4
      ? args.schema
      : all
        ? 'all'
        : args.schema;
  const myonDeliveryGate = gate ?? (v3 || v4);
  console.log(`Selected ${selected.length} unique replays across ${count} workers`);
  await mkdir(args.outDir, { recursive: true });
  const outDir = await realpath(args.outDir);
  const temporary = await realpath(await mkdtemp(resolve(outDir, '.macro-shards-')));
  const child = relative(outDir, temporary);
  if (!child.startsWith('.macro-shards-') || isAbsolute(child) || dirname(child) !== '.')
    throw new Error('Unsafe shard directory');
  try {
    // 按回放轮流分片，同一录像的合格视角留在同一分片；全部 worker 成功后才开始合并。
    const groups = Array.from({ length: count }, () => []);
    selected.forEach((entry, i) => {
      groups[i % count].push(...perspectives([entry], args.playerFilter));
    });
    const shards = await Promise.allSettled(
      groups.map(async (entries, i) => {
        const folder = resolve(temporary, `shard-${i}`);
        const manifest = resolve(folder, 'manifest.json');
        await mkdir(folder);
        await writeFile(manifest, JSON.stringify(entries));
        if (genericMode && count === 1)
          await worker(manifest, folder, workerSchema, myonDeliveryGate);
        else await startWorker(manifest, folder, workerSchema, myonDeliveryGate);
        return folder;
      }),
    );
    const failed = shards.find((result) => result.status === 'rejected');
    if (failed) throw failed.reason;
    const total = stats(),
      episodes = [];
    for (const name of names) await writeFile(resolve(outDir, name), '');
    for (const shard of shards) {
      const folder = shard.value;
      const { summary, episodes: rows } = JSON.parse(
        await readFile(resolve(folder, 'summary.json'), 'utf8'),
      );
      // 所有列按同一分片顺序追加；局内起点加上此前分片的宏步总数，变为全局行号。
      episodes.push(...rows.map((ep) => ({ ...ep, start: ep.start + total.steps })));
      addStats(total, summary);
      await Promise.all(
        names.map(async (name) =>
          pipeline(
            createReadStream(resolve(folder, name)),
            createWriteStream(resolve(outDir, name), { flags: 'a' }),
          ),
        ),
      );
    }
    const elapsedMs = Math.round(performance.now() - start);
    const schema = genericMode
      ? genericV3
        ? GENERIC_MACRO_V3_SCHEMA
        : GENERIC_MACRO_V2_SCHEMA
      : layout
        ? 'youmu-allchar-macro-' + args.schema
        : all
          ? 'youmu-allchar-macro-v2'
          : `youmu-mirror-macro-${args.schema}`;
    const meta = {
      schema,
      actionable: args.schema !== 'v1',
      myonDeliveryGate,
      featureVersion,
      selfDim: layout?.selfDim ?? (genericV3 ? GENERIC_MACRO_V3_SELF_DIM : SELF_DIM),
      envDim: layout?.envDim ?? (all ? GENERIC_MACRO_ENV_DIM : ENV_DIM_V2),
      ...(hasCardTokens
        ? { macroSchema: schema, cardVocabSize: CARD_EMBED_VOCAB, handSlots: HAND_SLOTS }
        : {}),
      ...(genericV3 || v5 ? { arch: 'gru_macro', cardEmbedDim: CARD_EMBED_DIM } : {}),
      macroCount: MACRO_COUNT,
      macroNames: MACRO_NAMES,
      delayBuckets: DELAY_BUCKETS,
      holdCadence: DEFAULT_HOLD_CADENCE,
      ...(args.schema !== 'v1' ? { cardOnlyCadence: CARD_ONLY_CADENCE } : {}),
      targetEncoding: 'macro=low-byte, delay-index=high-byte',
      totalMacroSteps: total.steps,
      totalFightingFrames: total.frames,
      totalReplays: selected.length,
      totalEpisodes: episodes.length,
      uniqueGroups: new Set(episodes.map((ep) => ep.group)).size,
      replayIds: selected.map((item) => item.replayId),
      skipped,
      episodes,
      elapsedMs,
      validLabelRate: total.valid / total.steps,
      validCancelLabelRate: total.validCancels / Math.max(1, total.cancels),
      ...total,
    };
    if (genericMode) Object.assign(meta, { macroMode: 'generic', charId: args.targetChar });
    if (heldSets) Object.assign(meta, { minElo: args.minElo });
    if (args.verifiedManifest) meta.selectionManifestSha256 = args.verifiedManifest;
    else if (heldSets) meta.heldOutSets = heldSets;
    if (all) {
      meta.oppActLayout = 'fixed-1024-unk0';
      Object.assign(meta, summarizeAllMatchups(episodes, selected, args.playerFilter));
    } else if (args.schema === 'v2') {
      try {
        const baseline = JSON.parse(
          await readFile(resolve(outDir, '../youmu-mirror-macro-v1/meta.json'), 'utf8'),
        );
        if (
          baseline.frames === meta.frames &&
          baseline.replayIds.length === meta.replayIds.length &&
          baseline.replayIds.every((id) => meta.replayIds.includes(id))
        )
          meta.comparison = compareMacroExports(baseline, meta);
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
    }
    await writeFile(resolve(outDir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
    console.log(
      `Exported ${total.steps} decisions (${total.valid} valid) over ${total.frames} fighting frames in ${elapsedMs / 1000}s`,
    );
  } finally {
    await rm(temporary, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await main(process.argv.slice(2));
