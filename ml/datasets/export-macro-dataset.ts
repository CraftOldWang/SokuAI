/// <reference lib="es2025.float16" />
/** 重放训练录像并导出模型输入、经验证的宏标签、逐列健康统计。 */
import { planYoumuStaticFromState } from '../../macro/planner/static/youmu.ts';
import { genericStaticMask } from '../../macro/planner/static/generic.ts';
import { observationBuffer, obsDelayFrames } from '../../features/obs-delay.ts';
type ExportFormat = {
  obsDelayFrames?: number;
  legacyV5: boolean;
  denseDtype: 'f32' | 'f16';
  planner: 'forecast' | 'static';
};
const defaults: ExportFormat = { legacyV5: true, denseDtype: 'f32', planner: 'forecast' };
import type { PlayerState, Side, BattleState } from '../../battle/types.ts';
import type { LabelOptions } from '../../macro/replay/labeler.ts';
import { trainingPath, type ReplayArgs, type Selection } from './replay-io.ts';
import { inputPath } from '../../scenarios/snapshots/provenance.ts';
type EpisodeRow = {
  start: number;
  length: number;
  frames: number;
  round: number;
  group: string;
  replayId: string;
  side: number;
  oppChar: number;
  valid: number;
  outOfRange: number;
};
type Stats = ReturnType<typeof stats>;
type ExportSelection = Selection & { hash?: string; reachabilitySample: boolean };
import {
  createLayout,
  defaultBlockIds,
  FeatureWriter,
  rawNonfiniteCount,
} from '../../features/index.ts';
import { modelFingerprints, type MacroMasks } from '../../contracts/index.ts';
const defaultBlocks = defaultBlockIds.join(',');
type Column =
  Float16Array | Int32Array | Float32Array | Int16Array | Uint8Array | Uint16Array | Uint32Array;
type Columns = Record<string, [new (n: number) => Column, number]>;
type Options = ReplayArgs & { outDir: string; schema: string; concurrency: number };
// 链路 2｜从 .rep 重放双方输入，在决策点提取特征、合法掩码和逆推标签。每行对应一个宏步，dt 记录其跨度。
import {
  tapeFor,
  inverse,
  forcedSpan,
  flightDirection,
  flightMacro,
  createReplayReachability,
} from '../../macro/replay/labeler.ts';
import { writeDatasetHealth } from './health.ts';
import { selectMacroReplays } from './replay-sets.ts';
import * as generic from '../../features/generic.ts';
import { createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { pipeline } from 'node:stream/promises';
import { createReadStream, createWriteStream, closeSync, openSync, writeSync } from 'node:fs';
import {
  lstat,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  realpath,
  link,
  rm,
  writeFile,
} from 'node:fs/promises';
import fs from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { endianness } from 'node:os';
import { dirname, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadMacroMatchData } from '../../macro/match-data.ts';
import { cloneForecastFrame } from '../../battle/forecast/index.ts';
import { advance, loadMatchData } from '../../battle/engine.ts';
import { isPennyActive } from '../../battle/queries/index.ts';
import { initializeReplay as initialize } from '../../battle/engine.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
const fighting = MATCH_PHASE.FIGHTING;
import { DEFAULT_REPLAY_ROOT, parseReplayBinary } from './replay-io.ts';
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
} from '../../features/frame.ts';
// Prime the worker's combined provider before loading macro defaults.
if (process.argv[2] === '--worker' && ['all', 'v3', 'v4', 'v5'].includes(process.argv[5]))
  await loadMacroMatchData(true);
const {
  createCancelClock,
  createMacroExecutor,
  DEFAULT_HOLD_CADENCE,
  BASIC_HOLD_CADENCE,
  DELAY_BUCKETS,
  MACRO_COUNT,
  MACRO_EXTRA_DIM,
  MACRO_NAMES,
  CARD_ONLY_CADENCE,
  didCycleHand,
  extractMacroExtraFeatures,
  extractMacroMasks,
  hasMacroDecision,
} = await import('../../features/youmu.ts');

const SELF_DIM = SELF_DIM_V2 + MACRO_EXTRA_DIM;
const CHUNK = 1024;
// 各列独立连续存储，行号相同。self.f32、env.f32 的行宽取自 schema；acts.i16 每行依次存己方、对手 actionId。
// macro_masks.u8 每个宏占一字节；delay_masks.u16 每宏占两字节，每项的第 k 位表示该宏允许第 k 个延迟桶。
// targets.u16 低字节为宏、高字节为延迟桶索引；flags.u8 保存监督标志，dt.u16 为该步跨越的引擎帧数。
function columns(
  obsLayout: ReturnType<typeof createLayout>,
  cards: boolean,
  selfDim: number,
  envDim: number,
  format: ExportFormat,
): Columns {
  const legacy: Columns = {
    'self.f32': [Float32Array, selfDim],
    'env.f32': [Float32Array, envDim],
    'acts.i16': [Int16Array, 2],
  };
  const files: Columns = {
    ...(format.legacyV5 ? legacy : {}),
    'macro_masks.u8': [Uint8Array, MACRO_COUNT],
    'delay_masks.u16': [Uint16Array, MACRO_COUNT],
    'targets.u16': [Uint16Array, 1],
    'flags.u8': [Uint8Array, 1],
    'dt.u16': [Uint16Array, 1],
    ['dense.' + format.denseDtype]: [
      format.denseDtype === 'f16' ? Float16Array : Float32Array,
      obsLayout.denseDim + obsLayout.entityCapacity,
    ],
    'tokens.i32': [Int32Array, obsLayout.tokenDim],
    'round_index.u32': [Uint32Array, 1],
    'frame_index.u32': [Uint32Array, 1],
  };
  // 妖梦 v4/v5 和通用 v3 另写 self_card_ids.bin、opp_card_ids.bin，每侧每行按手牌顺序存五个小端 uint16。
  if (!cards || !format.legacyV5) return files;
  return {
    ...files,
    'self_card_ids.bin': [Uint16Array, HAND_SLOTS],
    'opp_card_ids.bin': [Uint16Array, HAND_SLOTS],
  };
}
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
  ...[300, 301, 306, 320, 321, 322, 323].map((id): [number, number] => [id, 28]),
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

export function realizedEvent(old: PlayerState, p: PlayerState, actionable = false, v4 = false) {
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
  if (isPennyActive(p) && !isPennyActive(old)) return { macro: 51, id, kind: 'penny' };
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
    ? { macro: ENTRY.get(id)!, id, kind: 'entry' }
    : id >= 300
      ? { macro: null, id, kind: 'entry' }
      : null;
}

function stats() {
  return {
    rawNonfiniteBeforeSanitization: 0,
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
    reachability: { attacks: 0, missed: 0, afterBasic: 0, missedAfterBasic: 0 },
    missedPairs: {} as Record<string, number>,
    failures: {} as Record<string, number>,
    macroCounts: Array<number>(MACRO_COUNT).fill(0),
    delayCounts: Array<number>(DELAY_BUCKETS.length).fill(0),
    cancelDelays: Object.fromEntries(
      ['hit', 'block', 'other'].map((key) => [key, Array<number>(DELAY_BUCKETS.length).fill(0)]),
    ),
  };
}

export function compareMacroExports(
  baseline: Stats & { schema: string },
  current: Stats & { schema: string },
) {
  function counts(meta: Stats) {
    const sum = (start: number, end: number) =>
      meta.macroCounts.slice(start, end).reduce((a, b) => a + b, 0);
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

function addStats(to: Stats, from: Stats) {
  for (const k of Object.keys(from) as (keyof Stats)[]) {
    const value = from[k];
    if (typeof value === 'number') {
      Object.assign(to, { [k]: Number(to[k]) + value });
    } else if (k === 'cancelDelays') {
      for (const [name, counts] of Object.entries(from.cancelDelays))
        counts.forEach((n, i) => (to.cancelDelays[name][i] += n));
    } else if (k === 'reachability') {
      for (const key of Object.keys(from.reachability) as (keyof Stats['reachability'])[])
        to.reachability[key] += from.reachability[key];
    } else if (k === 'delayCounts' || k === 'macroCounts')
      from[k].forEach((n, i) => (to[k][i] += n));
    else if (k === 'failures' || k === 'missedPairs')
      for (const [name, n] of Object.entries(from[k])) to[k][name] = (to[k][name] ?? 0) + n;
  }
}
function writer(folder: string, files: Columns) {
  const columns = Object.entries(files).map(([name, [Type, width]]) => {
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
    add(values: (Column | number)[]) {
      for (let i = 0; i < values.length; i++) {
        const { buffer, width } = columns[i];
        const value = values[i];
        if (typeof value === 'number') buffer[offset] = value;
        else buffer.set(value, offset * width);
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

export function encodeMacroStep(
  label: {
    reason: string | null;
    macro: number;
    bucket: number;
    dt: number;
    roundIndex?: number;
    frameIndex?: number;
  },
  masks: { isCancelContext: boolean; delayMask: Uint16Array },
) {
  const { roundIndex, frameIndex } = label;
  const positioned = roundIndex !== undefined || frameIndex !== undefined;
  if (
    positioned &&
    ![roundIndex, frameIndex].every(
      (n) => n != null && Number.isInteger(n) && n >= 0 && n <= 0xffffffff,
    )
  )
    throw Error('Invalid replay coordinates');
  const valid = label.reason === null;
  const cancel = masks.isCancelContext;
  const delayBits = masks.delayMask[label.macro];
  // flags 的位 0 表示标签有效，位 1 表示可取消上下文，位 2 表示多延迟，位 3 表示强制等待。
  const multiple = (delayBits & (delayBits - 1)) !== 0;
  if (
    !label.dt ||
    label.dt > 65535 ||
    DELAY_BUCKETS[label.bucket] === undefined ||
    !(delayBits & (1 << label.bucket)) ||
    (!cancel && masks.delayMask.some((bits) => bits >= 2))
  )
    throw new Error('Invalid generated row');
  return {
    ...(positioned ? { roundIndex, frameIndex } : {}),
    valid,
    cancel,
    multiple,
    flags:
      Number(valid) |
      (Number(cancel) << 1) |
      (Number(multiple) << 2) |
      (Number(label.reason === 'forced-wait') << 3),
    target: label.macro | (label.bucket << 8),
  };
}

function youmuLayout(schema: string) {
  return YOUMU_MACRO_LAYOUTS[('youmu-allchar-macro-' + schema) as keyof typeof YOUMU_MACRO_LAYOUTS];
}

async function worker(
  manifestPath: string,
  folder: string,
  schema: string,
  myonDeliveryGate: boolean,
  blocks = defaultBlocks,
  basicHoldCadence: number = BASIC_HOLD_CADENCE,
  holdCadence: number = DEFAULT_HOLD_CADENCE,
  format: ExportFormat = defaults,
) {
  const obsLayout = createLayout(blocks.split(','));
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
  if (endianness() !== 'LE') throw new Error('Macro export requires little-endian typed arrays');
  const masksFor =
    format.planner === 'static'
      ? (state: BattleState, side: Side, options: typeof maskOptions) =>
          genericMode
            ? genericStaticMask(state, side, data)
            : planYoumuStaticFromState(state, side, data, options)
      : genericMode
        ? generic.extractMacroMasks
        : extractMacroMasks;
  const featuresFor = genericMode ? generic.extractMacroExtraFeatures : extractMacroExtraFeatures;
  const items: ExportSelection[] = JSON.parse(await readFile(inputPath(manifestPath), 'utf8'));
  const summary = stats(),
    episodes: EpisodeRow[] = [];
  const data = genericMode
    ? await loadMatchData([...new Set([charId!, ...items.map((i) => i.oppCharId)])])
    : await loadMacroMatchData(all);
  const layout = youmuLayout(schema);
  const envDim = layout?.envDim ?? (all ? GENERIC_MACRO_ENV_DIM : ENV_DIM_V2);
  const selfDim = layout?.selfDim ?? (genericV3 ? GENERIC_MACRO_V3_SELF_DIM : SELF_DIM);
  const obsWriter = new FeatureWriter(obsLayout);
  const dense = new Float32Array(obsLayout.denseDim + obsLayout.entityCapacity);
  const out = writer(folder, columns(obsLayout, hasCardTokens, selfDim, envDim, format));
  const self = new Float32Array(selfDim),
    acts = new Int16Array(2);
  const common = {
    data,
    plannerMode: format.planner,
    youmuPlannerMode: format.planner,
    generic: genericMode,
    charId,
    actionable,
    v3,
    v4,
    v5,
    exactHold: v3 || basicHoldCadence > 1,
    interruptOnOpponentAction: obsDelayFrames(format.obsDelayFrames) === 0,
    basicHoldCadence,
    holdCadence,
    myonDeliveryGate,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint16Array(MACRO_COUNT),
  };
  const maskOptions: typeof common &
    LabelOptions & {
      cancelContactAge?: number;
      macroSchema?: typeof GENERIC_MACRO_V3_SCHEMA;
    } = {
    ...common,
    ...(genericV3 ? { macroSchema: GENERIC_MACRO_V3_SCHEMA } : {}),
    executor: genericMode ? generic.createMacroExecutor : createMacroExecutor,
    labelEvent: genericMode
      ? (old, p) => generic.labelGenericEvent(old, p, common)
      : (old, p) => realizedEvent(old, p, actionable, v4),
  };
  const scanOptions = {
    ...maskOptions,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint16Array(MACRO_COUNT),
  };
  const hasChoice = (state: BattleState, side: Side) =>
    hasMacroDecision(state, side, masksFor(state, side, scanOptions));
  try {
    for (const item of items) {
      const raw = await readFile(item.hash ? trainingPath(item.path) : inputPath(item.path));
      if (item.hash && createHash('sha256').update(raw).digest('hex') !== item.hash)
        throw Error('Replay changed during export');
      const replay = parseReplayBinary(raw);
      let state = initialize(replay, data, {});
      if (item.side !== 0 && item.side !== 1) throw Error('Invalid side');
      const side = item.side;
      const { inputWords: p1 } = replay.player1,
        { inputWords: p2 } = replay.player2;
      while (
        state.matchState !== 5 &&
        state.inputIndex < replay.frameCount &&
        state.frame < replay.frameCount + 10000
      ) {
        if (state.matchState !== fighting) {
          state = advance(state, p1[state.inputIndex], p2[state.inputIndex], data, {
            cloneFrame: cloneForecastFrame,
          });
          continue;
        }
        const clock = createCancelClock();
        const tape = tapeFor(state, replay, data, side, actionable, maskOptions);
        const delay = observationBuffer(format.obsDelayFrames);
        // Consume every real frame once. Lookahead and verification branches never enter history.
        function observe(frame: BattleState, hits: typeof tape.hitHistory) {
          const age = v3 ? clock(frame, side) : 0;
          delay?.push(frame, hits, age);
        }
        observe(state, tape.hitHistory);
        // 抽取完整回放的所有视角，保留攻击之前的连续执行状态。
        const reachability = item.reachabilitySample
          ? createReplayReachability(maskOptions.executor({ ...maskOptions, side }))
          : undefined;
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
          const masks: MacroMasks = masksFor(state, side, maskOptions);
          const p = state.players[side];
          const forced =
            actionable &&
            !hasMacroDecision(state, side, masks) &&
            !(masks.macroMask[52] && tape.get(1)!.event?.macro === 52);
          const label: ReturnType<typeof inverse> = forced
            ? { macro: 0, bucket: 0, command: false, ...forcedSpan(tape, side, hasChoice) }
            : inverse(tape, side, data, masks, actionable);
          const { valid, cancel, multiple, flags, target } = encodeMacroStep(label, masks);
          reachability?.inspect(tape, label, format.planner === 'static' ? masks.plans : undefined);
          const before = rawNonfiniteCount();
          const row: (number | Column)[] = [];
          const delayed = delay?.view();
          const observed = delayed?.state ?? state;
          const oppAction = observed.players[1 - side].actionId;
          if (format.legacyV5) {
            self.set(extractSelfFeaturesV2(observed, side, data));
            self.set(
              featuresFor(
                observed,
                side,
                delayed
                  ? { ...maskOptions, cancelContactAge: delayed.cancelContactAge }
                  : maskOptions,
              ),
              SELF_DIM_V2,
            );
            acts[0] = observed.players[side].actionId;
            acts[1] = oppAction;
            row.push(self, macroEnvFeatures(observed, side, envDim, data), acts);
          }
          episode.valid += Number(valid);
          episode.outOfRange += Number(oppAction < 0 || oppAction > 1023);
          const obs = obsWriter.write({
            macroMode: genericMode ? 'generic' : 'youmu',
            state,
            side,
            data,
            cancelContactAge: maskOptions.cancelContactAge,
            youmuPlannerMode: format.planner,
            hitHistory: tape.hitHistory,
            ...delayed,
          });
          dense.set(obs.dense);
          summary.rawNonfiniteBeforeSanitization += rawNonfiniteCount() - before;
          dense.set(obs.validityMask, obsLayout.denseDim);
          row.push(
            masks.macroMask,
            masks.delayMask,
            target,
            flags | (Number(forced) << 3),
            label.dt,
            dense,
            obs.tokens,
            label.roundIndex,
            label.frameIndex,
          );
          if (format.legacyV5 && hasCardTokens) {
            const { selfCards, oppCards } = extractHandCardTokens(observed, side);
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
                const collision = tape.get(label.dt - 1)!.state.players[side].collisionType;
                summary.cancelDelays[
                  collision === 2 ? 'block' : collision === 1 || collision === 7 ? 'hit' : 'other'
                ][label.bucket]++;
              }
            }
          } else {
            if (!forced || label.missed)
              summary.failures[label.reason!] = (summary.failures[label.reason!] ?? 0) + 1;
            if (label.missed) {
              const pair = `${label.reason}:${p.actionId}>${label.missed.id}`;
              summary.missedPairs[pair] = (summary.missedPairs[pair] ?? 0) + 1;
            }
          }
          state = tape.get(label.dt)!.state;
          tape.consume(label.dt, observe);
        } while (!tape.end(state));
        if (reachability)
          for (const key of Object.keys(reachability.counts) as (keyof Stats['reachability'])[])
            summary.reachability[key] += reachability.counts[key];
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

// 修改标签、特征或回放语义时递增，即使列的尺寸没有变化。
const EXPORTER_SEMANTICS_VERSION = 3;

async function checksum(path: string) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}

async function shardManifest(folder: string, key: string, files: Columns) {
  const summaryPath = resolve(folder, 'summary.json');
  const summary = await readFile(summaryPath);
  const steps = JSON.parse(summary.toString()).summary?.steps;
  if (!Number.isSafeInteger(steps) || steps < 0) throw Error('Invalid shard summary');
  const columns: Record<string, string> = {};
  for (const [name, [Type, width]] of Object.entries(files)) {
    const path = resolve(folder, name);
    if ((await lstat(path)).size !== steps * width * new Type(0).BYTES_PER_ELEMENT)
      throw Error('Invalid shard column size: ' + name);
    columns[name] = await checksum(path);
  }
  return JSON.stringify({
    exporterSemanticsVersion: EXPORTER_SEMANTICS_VERSION,
    key,
    summarySha256: createHash('sha256').update(summary).digest('hex'),
    columns,
  });
}

async function reusableShard(folder: string, key: string, files: Columns) {
  const expected = new Set([...Object.keys(files), 'summary.json', 'manifest.json']);
  if (
    (await realpath(folder)) !== folder ||
    (await readdir(folder, { withFileTypes: true })).some(
      (f) => !f.isFile() || !expected.has(f.name),
    )
  )
    throw Error('Unsafe shard directory: ' + folder);
  try {
    const saved = await readFile(resolve(folder, 'manifest.json'), 'utf8');
    if (JSON.parse(saved)?.exporterSemanticsVersion !== EXPORTER_SEMANTICS_VERSION) return false;
    return saved === (await shardManifest(folder, key, files));
  } catch (error) {
    if (error instanceof Error && 'code' in error && error.code !== 'ENOENT') throw error;
    return false;
  }
}

function startWorker(
  manifest: string,
  folder: string,
  schema: string,
  gate: boolean,
  blocks: string,
  basicHoldCadence: number,
  holdCadence: number,
  format: ExportFormat,
) {
  return new Promise<void>((resolveWorker, reject) => {
    const processWorker = spawn(
      process.execPath,
      [
        fileURLToPath(import.meta.url),
        '--worker',
        manifest,
        folder,
        schema,
        String(gate),
        blocks,
        String(basicHoldCadence),
        String(holdCadence),
        JSON.stringify(format),
      ],
      { stdio: 'inherit', windowsHide: true },
    );
    processWorker.once('error', reject);
    processWorker.once('exit', (code, signal) =>
      code === 0 ? resolveWorker() : reject(new Error(`Worker failed: ${code ?? signal}`)),
    );
  });
}

function perspectives(selected: Selection[], playerFilter: string) {
  return selected.flatMap((entry) =>
    entry.eligibleSides
      ? entry.eligibleSides.map((side) => ({ ...entry, side }))
      : playerFilter === 'any' && entry.mirror
        ? [entry, { ...entry, side: 1 }]
        : [entry],
  );
}

export function summarizeAllMatchups(
  episodes: EpisodeRow[],
  selected: Selection[],
  playerFilter: string,
) {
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
    const sum = (key: 'length' | 'valid' | 'outOfRange') => rows.reduce((n, e) => n + e[key], 0);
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

async function renameWithRetry(source: string, target: string) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fs.rename(source, target);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (attempt >= 5 || !code || !['EPERM', 'EACCES', 'EBUSY'].includes(code)) throw error;
      await delay(10 * 2 ** attempt);
    }
  }
}

/** 每个文件原子替换，最后发布元数据。用硬链接保留旧文件以便替换失败时回滚。 */
export async function publishDataset(
  staged: string,
  out: string,
  columns: string[],
  obsolete: string[] = [],
) {
  const replaced: { target: string; previous?: string }[] = [];
  try {
    // Move retired columns into staging so a failed format switch can restore them.
    for (const name of obsolete) {
      const target = resolve(out, name);
      const previous = resolve(staged, name + '.previous');
      try {
        if (!(await lstat(target)).isFile()) throw Error('Expected dataset column ' + name);
        await renameWithRetry(target, previous);
        replaced.push({ target, previous });
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
    }
    for (const name of [...columns, 'health.json', 'meta.json']) {
      const target = resolve(out, name);
      const backup = resolve(staged, name + '.previous');
      const previous = await link(target, backup).then(
        () => backup,
        (error) => {
          if (error.code !== 'ENOENT') throw error;
          return undefined;
        },
      );
      await renameWithRetry(resolve(staged, name), target);
      replaced.push({ target, previous });
    }
  } catch (error) {
    for (const { target, previous } of replaced.reverse()) {
      if (previous) await renameWithRetry(previous, target);
      else await rm(target);
    }
    throw error;
  }
}

export async function main(argv: string[]) {
  if (argv[0] === '--worker')
    return worker(
      argv[1],
      argv[2],
      argv[3],
      argv[4] === 'true',
      argv[5],
      Number(argv[6] ?? BASIC_HOLD_CADENCE),
      Number(argv[7] ?? DEFAULT_HOLD_CADENCE),
      argv[8] ? JSON.parse(argv[8]) : defaults,
    );
  const format = { ...defaults, legacyV5: !argv.includes('--skip-legacy-v5') };
  argv = argv.filter((v) => v !== '--skip-legacy-v5');
  const dtype = argv.indexOf('--dense-dtype');
  if (dtype >= 0) {
    const value = argv.splice(dtype, 2)[1];
    if (value !== 'f32' && value !== 'f16') throw Error('Invalid --dense-dtype');
    format.denseDtype = value;
  }
  const delayArg = argv.indexOf('--obs-delay-frames');
  if (delayArg >= 0) format.obsDelayFrames = obsDelayFrames(Number(argv.splice(delayArg, 2)[1]));
  const planner = argv.indexOf('--planner');
  if (planner >= 0) {
    const value = argv.splice(planner, 2)[1];
    if (value !== 'forecast' && value !== 'static') throw Error('Invalid --planner');
    format.planner = value;
  }
  const resumable = argv.includes('--resume-shards');
  argv = argv.filter((v) => v !== '--resume-shards');
  const cadenceArg = argv.indexOf('--basic-hold-cadence');
  const basicHoldCadence =
    cadenceArg < 0 ? BASIC_HOLD_CADENCE : Number(argv.splice(cadenceArg, 2)[1]);
  if (!Number.isSafeInteger(basicHoldCadence) || basicHoldCadence < 1)
    throw Error('Invalid --basic-hold-cadence');
  const holdArg = argv.indexOf('--hold-cadence');
  const genericRelease = argv.includes('--generic-macro-v3');
  const holdCadence =
    holdArg < 0 ? (genericRelease ? 1 : DEFAULT_HOLD_CADENCE) : Number(argv.splice(holdArg, 2)[1]);
  if (holdCadence !== DEFAULT_HOLD_CADENCE && (!genericRelease || holdCadence !== 1))
    throw Error('Invalid --hold-cadence');
  const blockArg = argv.indexOf('--blocks');
  const blocks = blockArg < 0 ? defaultBlocks : argv.splice(blockArg, 2)[1];
  const obsLayout = createLayout(blocks.split(','));
  const args: Options = {
    playerFilter: 'default',
    outDir: resolve('output/ml-data/youmu-mirror-macro-v1'),
    replaysRoot: DEFAULT_REPLAY_ROOT,
    limit: 0,
    concurrency: 1,
    mirrorsOnly: true,
    featureVersion: 2,
    schema: 'v1',
  };
  const keys: Record<string, keyof Options> = {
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
    Object.assign(args, {
      [key]: ['schema', 'playerFilter', 'verifiedManifest'].includes(key)
        ? value
        : key === 'minElo' || typeof args[key] === 'number'
          ? Number(value)
          : resolve(value),
    });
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
      args.minElo! < 0 ||
      args.playerFilter !== 'any')
  ) {
    throw Error(
      'Youmu V5 Elo selection requires --manifest, --verified-manifest-sha256, --min-elo and any-player selection',
    );
  }
  if (genericMode) {
    if (args.minElo !== undefined && (!Number.isFinite(args.minElo) || args.minElo! < 0))
      throw Error('Invalid --min-elo');
    if (args.allowUnrated && args.minElo === undefined)
      throw Error('--allow-unrated requires --min-elo');
    if (
      !Number.isInteger(args.targetChar) ||
      args.targetChar! < 0 ||
      args.targetChar! > 19 ||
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
  if (resumable && !args.verifiedManifest)
    throw Error('--resume-shards requires a verified training manifest');
  const { selected, skipped, heldSets } = await selectMacroReplays({
    ...args,
    featureVersion: 2,
    excludePinnedBeforeRead: genericV3,
  });
  const count = Math.min(args.concurrency, selected.length);
  const hasCardTokens = v4 || genericV3;
  const selfDim = layout?.selfDim ?? (genericV3 ? GENERIC_MACRO_V3_SELF_DIM : SELF_DIM);
  const envDim = layout?.envDim ?? (all ? GENERIC_MACRO_ENV_DIM : ENV_DIM_V2);
  const files = columns(obsLayout, hasCardTokens, selfDim, envDim, format);
  const names = Object.keys(files);
  const workerSchema = genericMode
    ? `${genericV3 ? 'generic-v3:' : 'generic-'}${args.targetChar}`
    : v3 || v4
      ? args.schema
      : all
        ? 'all'
        : args.schema;
  const myonDeliveryGate = gate ?? (v3 || v4);
  console.log(`Selected ${selected.length} unique replays across ${count} workers`);
  args.outDir = trainingPath(args.outDir);
  await mkdir(args.outDir, { recursive: true });
  const outDir = await realpath(args.outDir);
  const temporary = await realpath(await mkdtemp(resolve(outDir, '.macro-shards-')));
  const child = relative(outDir, temporary);
  if (!child.startsWith('.macro-shards-') || isAbsolute(child) || dirname(child) !== '.')
    throw new Error('Unsafe shard directory');
  try {
    const sampleStride = Math.max(1, Math.ceil(selected.length / 32));
    // 已验证清单按连续区间切片，按分片序号合并，保证任意 worker 数与串行导出的行序一致。
    // 续传固定每片 10 个视角，普通未验证导出沿用轮转分组。
    const groups: ExportSelection[][] = [];
    const shardSize = 10;
    let perspective = 0;
    selected.forEach((entry, i) => {
      for (const side of perspectives([entry], args.playerFilter)) {
        const index = resumable
          ? Math.floor(perspective++ / shardSize)
          : args.verifiedManifest
            ? Math.floor((i * count) / selected.length)
            : i % count;
        (groups[index] ??= []).push({ ...side, reachabilitySample: i % sampleStride === 0 });
      }
    });
    const folders = new Array<string>(groups.length);
    const exportPart = async (i: number) => {
      const serialized = JSON.stringify(groups[i]);
      const key = createHash('sha256')
        .update(
          JSON.stringify([
            EXPORTER_SEMANTICS_VERSION,
            format,
            ...(format.obsDelayFrames ? ['full-state'] : []),
            holdCadence,
            args.verifiedManifest,
            workerSchema,
            obsLayout.fingerprint,
            modelFingerprints().actionsFingerprint,
            basicHoldCadence,
            myonDeliveryGate,
            serialized,
          ]),
        )
        .digest('hex');
      const cache = resolve(outDir, '.part-' + key.slice(0, 24));
      const existing =
        resumable &&
        (await lstat(cache).catch((error) => {
          if (error.code !== 'ENOENT') throw error;
          return null;
        }));
      if (existing && (await reusableShard(cache, key, files))) {
        console.log('Reusing verified shard ' + i);
        return cache;
      }
      const folder = resolve(temporary, 'shard-' + i);
      const manifest = resolve(folder, 'manifest.json');
      await mkdir(folder);
      await writeFile(manifest, serialized);
      const run = genericMode && count === 1 ? worker : startWorker;
      await run(
        manifest,
        folder,
        workerSchema,
        myonDeliveryGate,
        blocks,
        basicHoldCadence,
        holdCadence,
        format,
      );
      if (!resumable) return folder;
      await writeFile(manifest, await shardManifest(folder, key, files));
      if (existing) await renameWithRetry(cache, resolve(temporary, 'invalid-' + i));
      await renameWithRetry(folder, cache);
      return cache;
    };
    let next = 0;
    async function lane() {
      while (next < folders.length) {
        const i = next++;
        folders[i] = await exportPart(i);
      }
    }
    // 所有子进程退出后才能回收临时目录。
    const lanes = await Promise.allSettled(
      Array.from({ length: Math.min(count, folders.length) }, lane),
    );
    for (const result of lanes) if (result.status === 'rejected') throw result.reason;
    const total = stats(),
      episodes: EpisodeRow[] = [];
    const merged = resolve(temporary, 'merged');
    await mkdir(merged);
    for (const folder of folders) {
      const { summary, episodes: rows }: { summary: Stats; episodes: EpisodeRow[] } = JSON.parse(
        await readFile(resolve(folder, 'summary.json'), 'utf8'),
      );
      // 所有列按同一分片顺序追加；局内起点加上此前分片的宏步总数，变为全局行号。
      episodes.push(...rows.map((ep) => ({ ...ep, start: ep.start + total.steps })));
      addStats(total, summary);
      const writes = await Promise.allSettled(
        names.map((name) =>
          pipeline(
            createReadStream(resolve(folder, name)),
            createWriteStream(resolve(merged, name), { flags: 'a' }),
          ),
        ),
      );
      for (const result of writes) if (result.status === 'rejected') throw result.reason;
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
      ...format,
      denseFile: 'dense.' + format.denseDtype,
      blockIds: obsLayout.blockIds,
      macroMode: genericMode ? 'generic' : 'youmu',
      actionsFingerprint: modelFingerprints().actionsFingerprint,
      layoutFingerprint: obsLayout.fingerprint,
      coordinates: { roundIndex: 'round_index.u32', frameIndex: 'frame_index.u32' },
      schema,
      actionable: args.schema !== 'v1',
      myonDeliveryGate,
      featureVersion,
      selfDim,
      envDim,
      ...(hasCardTokens
        ? { macroSchema: schema, cardVocabSize: CARD_EMBED_VOCAB, handSlots: HAND_SLOTS }
        : {}),
      ...(genericV3 || v5 ? { arch: 'gru_macro', cardEmbedDim: CARD_EMBED_DIM } : {}),
      macroCount: MACRO_COUNT,
      macroNames: MACRO_NAMES,
      delayBuckets: DELAY_BUCKETS,
      holdCadence,
      exporterSemanticsVersion: EXPORTER_SEMANTICS_VERSION,
      ...(args.verifiedManifest || format.denseDtype === 'f16'
        ? {
            columnSha256: Object.fromEntries(
              await Promise.all(
                names.map(async (name) => [name, await checksum(resolve(merged, name))]),
              ),
            ),
          }
        : {}),
      basicHoldCadence,
      ...(args.schema !== 'v1' ? { cardOnlyCadence: CARD_ONLY_CADENCE } : {}),
      forcedFlag: 8,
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
    if (genericMode) Object.assign(meta, { charId: args.targetChar });
    if (heldSets) Object.assign(meta, { minElo: args.minElo });
    if (args.verifiedManifest)
      Object.assign(meta, { selectionManifestSha256: args.verifiedManifest });
    else if (heldSets) Object.assign(meta, { heldOutSets: heldSets });
    if (all) {
      Object.assign(meta, { oppActLayout: 'fixed-1024-unk0' });
      Object.assign(meta, summarizeAllMatchups(episodes, selected, args.playerFilter));
    } else if (args.schema === 'v2') {
      try {
        const baseline = JSON.parse(
          await readFile(resolve(outDir, '../youmu-mirror-macro-v1/meta.json'), 'utf8'),
        );
        if (
          baseline.frames === meta.frames &&
          baseline.replayIds.length === meta.replayIds.length &&
          baseline.replayIds.every((id: string) => meta.replayIds.includes(id))
        )
          Object.assign(meta, { comparison: compareMacroExports(baseline, meta) });
      } catch (error) {
        if (!(error instanceof Error && 'code' in error) || error.code !== 'ENOENT') throw error;
      }
    }
    await writeFile(resolve(merged, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
    const health = await writeDatasetHealth(
      merged,
      obsLayout,
      total.steps,
      total.reachability,
      format.legacyV5 ? { self: meta.selfDim, env: meta.envDim } : undefined,
      total.rawNonfiniteBeforeSanitization,
      new Set(episodes.map((ep) => ep.oppChar)),
      {
        characterId: genericMode ? args.targetChar! : 5,
        selectionManifestSha256: args.verifiedManifest,
        totalReplays: selected.length,
      },
      format.denseDtype,
    );
    // 首次导出保留失败样本供排查，已有数据集则保留原版本。
    if (!health.passed) {
      const existing = await lstat(resolve(outDir, 'meta.json')).catch((error) => {
        if (error.code !== 'ENOENT') throw error;
        return null;
      });
      if (existing) throw Error('Dataset health gate #1 failed. Previous dataset retained.');
    }
    const obsolete = [
      ...Object.keys(columns(obsLayout, true, selfDim, envDim, defaults)),
      'dense.f16',
    ].filter((name) => !(name in files));
    await publishDataset(merged, outDir, names, obsolete);
    if (!health.passed) throw Error('Dataset health gate #1 failed. Inspect health.json');
    console.log('Dataset health passed (health.json)');
    console.log(
      `Exported ${total.steps} decisions (${total.valid} valid) over ${total.frames} fighting frames in ${elapsedMs / 1000}s`,
    );
  } finally {
    await rm(temporary, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await main(process.argv.slice(2));
