// 链路 4 · 宏训练环境。每个实例管理一局对战，把策略的宏和延迟桶推进到下次决策，返回观测、合法掩码、折扣奖励、帧数 dt 和终止标志。
// 可作为独立二进制进程运行，也可由线程池承载；两种入口共用环境和采样逻辑。
import { endianness } from 'node:os';
import { resolve } from 'node:path';
import { PerformanceObserver } from 'node:perf_hooks';
import { parseArgs } from 'node:util';
import { parentPort, workerData } from 'node:worker_threads';
import { attachMatchData } from '../battle/engine.mjs';
import { attachTrainingPool } from '../scenarios/snapshots/index.ts';
import { loadMacroMatchData, useWorkerMacroMatchData } from './macro-match-data.mjs';
import { cloneYoumuTrainingFrame, replayStepper } from '../battle/advance-frame.mjs';
import { Bb as matchFinished, Ha as fighting, W as timeStop } from '../battle/game-rules.mjs';
import { alwaysTechWord, createComboDrill } from './combo-drill.mjs';
import { godOpponent, isolateLua, loadGodDriver, trainingOpponents } from '../battle/god-ai.mjs';
import { createDefenseSparringAgent, normalDefenseProfiles } from './defense-sparring.mjs';
import { remilia22bOpponent, specialistDrill } from './specialist-drill.mjs';
import { workerShaping } from './train/rewards/worker-shaping.ts';
import { normalMatchReward, rewardProfiles } from './normal-match-reward.mjs';
import {
  BehaviorObserver,
  behaviorTotals,
  opponentCode,
  rewardIndex,
} from './behavior-telemetry.mjs';
import { MACRO_OUTCOME } from './macro-vocabulary.mjs';
import { spiritPenalty } from './spirit-economy.mjs';
import { createEpisodeSampler, episodeRng } from './pressure-episodes.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import {
  MACRO_V3_SELF_DIM,
  MACRO_V3_ENV_DIM,
  MACRO_V4_SELF_DIM,
  MACRO_V4_ENV_DIM,
  MACRO_V5_SCHEMA,
  MACRO_V5_SELF_DIM,
  MACRO_V5_ENV_DIM,
  HAND_SLOTS,
  GENERIC_MACRO_V2_SCHEMA,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  GENERIC_MACRO_ENV_DIM,
  ENV_DIM_V2,
  OPP_CHAR_COUNT,
  SELF_DIM_V2,
  extractActionIds,
  extractHandCardTokens,
  macroEnvFeatures,
  extractSelfFeaturesV2,
} from './features.mjs';
import {
  createAgent,
  loadFlatGRUPolicy,
  loadModel,
  makeRng,
  matchWinner,
  readPolicyWeights,
  sampleMasked,
} from './policy-runtime.mjs';
import { readBinaryPackets } from './read-binary-packets.mjs';
import {
  mainstreamDeck,
  startYoumuDeckMatch,
  trainingDecks,
  verifySnapshotDecks,
} from './youmu-decks.mjs';

const argv = process.argv.slice(2);
const resources = new Map();
let nextResource = 0;
function requestResource(kind, path, options) {
  const id = nextResource++;
  return new Promise((resolve) => {
    resources.set(id, resolve);
    parentPort.postMessage({ kind, id, path, options });
  });
}
if (parentPort)
  parentPort.on('message', (message) => {
    if (message.kind !== 'resource') return;
    resources.get(message.id)(message.data);
    resources.delete(message.id);
  });
const modelArgs = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] !== '--human-opp-models') continue;
  let end = i + 1;
  while (end < argv.length && !argv[end].startsWith('--')) modelArgs.push(argv[end++]);
  if (end === i + 1) throw Error('--human-opp-models needs paths');
  argv.splice(i, end - i);
  i--;
}
const { values: flags, positionals } = parseArgs({
  args: argv,
  allowPositionals: true,
  options: {
    help: { type: 'boolean' },
    'pipeline-telemetry': { type: 'boolean' },
    'behavior-telemetry': { type: 'boolean' },
    ...Object.fromEntries(
      [
        'p1-char',
        'macro-schema',
        'chars',
        'reward-profile',
        'specialist-pool',
        'specialist-ratio',
        'specialist-horizon',
        'tech-catch-bonus',
        'punish-bonus',
        'human-opp-prob',
        'self-crush-penalty',
        'low-spirit-flight-penalty',
        'block-bonus',
        'counter-taken-penalty',
        'graze-bonus',
        'wasted-spell-penalty',
        'charged-guard-crush-bonus',
        'limit100-spirit-waste-penalty',
        'remilia-rebound-punish-bonus',
        'remilia-rebound-miss-penalty',
      ].map((k) => [k, { type: 'string' }]),
    ),
  },
});
if (flags.help) {
  console.log(
    'Worker [size] [envDim] [gate] [--chars 0,2,5] [--p1-char ID --macro-schema generic-macro-v3]\n' +
      '[--human-opp-models paths...] [--human-opp-prob 0..1]\n' +
      '--self-crush-penalty: reward subtracted per own guard crush, first 3/episode.\n' +
      '--block-bonus and --counter-taken-penalty: first 30 melee blocks and 5 counters taken per episode.\n' +
      '--graze-bonus and --wasted-spell-penalty: first 25 grazed enemy projectiles and 6 whiffed Youmu spells per episode.\n' +
      '--low-spirit-flight-penalty: reward subtracted per fighting frame starting in action 214 at spirit <=200, first 100/episode. Both default to zero.',
  );
  process.exit(0);
}
const humanProb = Number(flags['human-opp-prob'] ?? 0);
const behavior = flags['behavior-telemetry'] ? behaviorTotals() : null;
const behaviorBytes = behavior && Buffer.from(behavior.buffer);
const telemetry = flags['pipeline-telemetry'] || behavior !== null;
const phases = { simStepMs: 0, p1MaskMs: 0, p1NnMs: 0, p2MaskMs: 0, p2NnMs: 0, obsRewardMs: 0 };
let p2WordMs = 0,
  measuring = false;
const telemetryBytes = telemetry ? Buffer.alloc(10 * 8) : null;
let gcObserver,
  gcCount = 0,
  gcPauseMs = 0,
  gcStart = Infinity;
function recordGc(entries) {
  for (const entry of entries) {
    if (entry.startTime < gcStart) continue;
    gcCount++;
    gcPauseMs += entry.duration;
  }
}
if (telemetry) {
  try {
    gcObserver = new PerformanceObserver((list) => recordGc(list.getEntries()));
    gcObserver.observe({ entryTypes: ['gc'] });
  } catch {
    gcObserver = undefined;
  }
}
function writeGcDelta() {
  if (gcObserver) recordGc(gcObserver.takeRecords());
  telemetryBytes.writeDoubleLE(gcCount, 64);
  telemetryBytes.writeDoubleLE(gcPauseMs, 72);
  gcCount = gcPauseMs = 0;
}

function startTiming() {
  const start = performance.now();
  if (telemetry) {
    for (const phase of Object.keys(phases)) phases[phase] = 0;
    p2WordMs = 0;
    measuring = true;
    if (gcStart === Infinity) gcStart = start;
  }
  return start;
}

function finishTiming(start) {
  const total = performance.now() - start;
  if (telemetry) {
    measuring = false;
    const p2OtherMs = p2WordMs - phases.p2MaskMs - phases.p2NnMs;
    const { simStepMs, p1MaskMs, p1NnMs, p2MaskMs, p2NnMs, obsRewardMs } = phases;
    const other =
      total - (simStepMs + p1MaskMs + p1NnMs + p2MaskMs + p2NnMs + p2OtherMs + obsRewardMs);
    const values = [simStepMs, p1MaskMs, p1NnMs, p2MaskMs, p2NnMs, p2OtherMs, obsRewardMs, other];
    for (let i = 0; i < values.length; i++) telemetryBytes.writeDoubleLE(values[i], i * 8);
    writeGcDelta();
  }
  return total;
}
const pressureDefaults = {};
for (const [flag, key] of [
  ['block-bonus', 'block'],
  ['counter-taken-penalty', 'counterTaken'],
  ['raw-attack-spell-penalty', 'rawAttackSpell'],
  ['raw-charge-attempt-penalty', 'rawChargeAttempt'],
  ['graze-bonus', 'graze'],
  ['wasted-spell-penalty', 'wastedSpell'],
  ['charged-guard-crush-bonus', 'chargedGuardCrush'],
  ['limit100-spirit-waste-penalty', 'limit100SpiritWaste'],
  ['remilia-rebound-punish-bonus', 'remiliaReboundPunish'],
  ['remilia-rebound-miss-penalty', 'remiliaReboundMiss'],
]) {
  const value = Number(flags[flag] ?? 0);
  if (!Number.isFinite(value) || value < 0) throw Error('Invalid --' + flag);
  if (value || (key === 'chargedGuardCrush' && flags[flag] !== undefined))
    pressureDefaults[key] = value;
}
if (!(humanProb >= 0 && humanProb <= 1) || (humanProb && !modelArgs.length))
  throw Error('Invalid human opponent probability or empty pool');
const size = Number(positionals[0] ?? 3);
if (!Number.isSafeInteger(size) || size < 1) throw new Error('Invalid environment batch size');
if (endianness() !== 'LE') throw new Error('Macro IPC requires little-endian typed arrays');
const generic = flags['p1-char'] !== undefined;
const macroSchema = flags['macro-schema'] ?? (generic ? GENERIC_MACRO_V2_SCHEMA : undefined);
if (generic && ![GENERIC_MACRO_V2_SCHEMA, GENERIC_MACRO_V3_SCHEMA].includes(macroSchema)) {
  throw Error('Invalid generic P1 macro schema');
}
const genericV3 = macroSchema === GENERIC_MACRO_V3_SCHEMA;
const p1Char = Number(flags['p1-char'] ?? 5);
const defaultEnvDim =
  macroSchema === MACRO_V5_SCHEMA ? MACRO_V5_ENV_DIM : generic ? GENERIC_MACRO_ENV_DIM : ENV_DIM_V2;
const envDim = Number(positionals[1] ?? defaultEnvDim);
if (
  generic &&
  (envDim !== GENERIC_MACRO_ENV_DIM || !Number.isInteger(p1Char) || p1Char < 0 || p1Char > 19)
)
  throw Error('Generic P1 requires char 0..19 and envDim 91');
const v5 = envDim === MACRO_V5_ENV_DIM;
if (!generic && macroSchema !== undefined && !(v5 && macroSchema === MACRO_V5_SCHEMA))
  throw Error('Invalid Youmu IPC schema');
const v4 = envDim === MACRO_V4_ENV_DIM || v5;
const v3 = envDim === MACRO_V3_ENV_DIM || v4;
const hasCardTokens = genericV3 || v4;
const myonDeliveryGate = positionals[2] === undefined ? v3 : positionals[2] === 'true';
const specialistRatio = Number(flags['specialist-ratio'] ?? 0);
const specialistDefaults = {
  specialistHorizon: Number(flags['specialist-horizon'] ?? 150),
  techCatchBonus: Number(flags['tech-catch-bonus'] ?? 0),
  punishBonus: Number(flags['punish-bonus'] ?? 0),
};
if (
  !(specialistRatio >= 0 && specialistRatio <= 1) ||
  (specialistRatio && !flags['specialist-pool']) ||
  !Number.isInteger(specialistDefaults.specialistHorizon) ||
  specialistDefaults.specialistHorizon < 1 ||
  specialistDefaults.specialistHorizon > 65535 ||
  ![specialistDefaults.techCatchBonus, specialistDefaults.punishBonus].every(
    (n) => Number.isFinite(n) && n >= 0,
  )
)
  throw Error('Invalid worker specialist options');
if (![71, 91, MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM].includes(envDim))
  throw new Error('Invalid IPC envDim');
const charCsv = flags.chars;
if (charCsv !== undefined && !/^(?:1[0-9]|[0-9])(?:,(?:1[0-9]|[0-9]))*$/.test(charCsv)) {
  throw Error('Invalid --chars: expected comma-separated character IDs in 0..19');
}
const loadedChars =
  charCsv === undefined
    ? envDim === 71
      ? new Set([5])
      : null
    : new Set(charCsv.split(',').map(Number));
function requireLoadedChar(char) {
  if (loadedChars && !loadedChars.has(char)) {
    throw Error(
      `Character ID ${char} is not loaded in this worker (loaded: ${[...loadedChars].sort((a, b) => a - b).join(',')})`,
    );
  }
}
requireLoadedChar(p1Char);
const data = workerData?.assets
  ? attachMatchData(workerData.assets)
  : await loadMacroMatchData(charCsv === undefined ? envDim !== 71 : loadedChars);
useWorkerMacroMatchData(data);
const {
  createCancelClock,
  createMacroExecutor,
  extractMacroExtraFeatures,
  extractMacroMasks,
  hasMacroDecision,
  DELAY_BUCKETS,
  MACRO_COUNT,
  MACRO_EXTRA_DIM,
} = await import(generic ? './generic-macros.mjs' : './macros.mjs');
const SELF_DIM = genericV3
  ? GENERIC_MACRO_V3_SELF_DIM
  : v5
    ? MACRO_V5_SELF_DIM
    : v4
      ? MACRO_V4_SELF_DIM
      : v3
        ? MACRO_V3_SELF_DIM
        : SELF_DIM_V2 + MACRO_EXTRA_DIM;

const advanceOptions = generic
  ? (await import('./generic-macro-timeline.mjs')).genericAdvanceOptions
  : envDim !== 71
    ? {}
    : { cloneFrame: cloneYoumuTrainingFrame };
const openingOptions = { ...advanceOptions, owned: true };
const environments = Array(size).fill(null);
const policyCache = new Map();
const humanModels = [];
for (const name of modelArgs) {
  const path = resolve(name),
    policy = await opponentPolicy(path);
  humanModels.push({ type: 'neural', pool: 'human-bc', modelPath: path, oppCharId: policy.charId });
}

// Same 12-byte header and opcodes as rl-env-worker-batch.mjs. Place dt before
// the byte arrays so every typed-array block starts on its native alignment.
const header = 12;
const cardBytes = hasCardTokens ? 2 * HAND_SLOTS * Uint16Array.BYTES_PER_ELEMENT : 0;
const response = Buffer.alloc(
  header +
    size * ((SELF_DIM + envDim + 3) * 4 + 2 + MACRO_COUNT * 2 + 2 + cardBytes + (behavior ? 2 : 0)),
);
let offset = header;
function field(Type, width = 1) {
  const view = new Type(response.buffer, response.byteOffset + offset, size * width);
  offset += view.byteLength;
  return view;
}
// 常规应答按字段连续存放整批环境；dt 使用 uint16，每个宏的延迟选项压在一个字节里。
const own = field(Float32Array, SELF_DIM),
  env = field(Float32Array, envDim);
const ownAct = field(Int32Array),
  oppAct = field(Int32Array),
  rewards = field(Float32Array);
const durations = field(Uint16Array),
  dones = field(Uint8Array),
  cancels = field(Uint8Array);
const macros = field(Uint8Array, MACRO_COUNT),
  delays = field(Uint8Array, MACRO_COUNT);
const ownCardIds = hasCardTokens ? field(Uint16Array, HAND_SLOTS) : null;
const oppCardIds = hasCardTokens ? field(Uint16Array, HAND_SLOTS) : null;
const opponentIds = behavior ? field(Uint16Array) : null;

let actor, actorBuffer;
function initializeActor(model, buffer) {
  if (
    actor ||
    model.arch !== 'gru_macro' ||
    model.selfDim !== SELF_DIM ||
    model.envDim !== envDim ||
    (model.charId ?? 5) !== p1Char ||
    (model.macroMode === 'generic') !== generic ||
    (generic && (model.macroSchema ?? model.schema ?? GENERIC_MACRO_V2_SCHEMA) !== macroSchema) ||
    model.macroCount !== MACRO_COUNT ||
    JSON.stringify(model.delayBuckets) !== JSON.stringify(DELAY_BUCKETS)
  ) {
    throw Error('P1 actor schema does not match macro worker');
  }
  actor = loadFlatGRUPolicy(model, buffer);
}

// Each record stores the observation and masks before the selected macro,
// followed by its action, transition outcome and wall-clock step duration.
const observationFields = [
  [own, SELF_DIM],
  [env, envDim],
  [ownAct, 1],
  [oppAct, 1],
  [macros, MACRO_COUNT],
  [delays, MACRO_COUNT],
  ...(hasCardTokens
    ? [
        [ownCardIds, HAND_SLOTS],
        [oppCardIds, HAND_SLOTS],
      ]
    : []),
  ...(behavior ? [[opponentIds, 1]] : []),
];
const observationBytes = observationFields.reduce(
  (n, [view, width]) => n + width * view.BYTES_PER_ELEMENT,
  0,
);
const transitionBytes = observationBytes + 17;
const envViews = Array.from({ length: size }, (_, i) =>
  observationFields.map(([view, width]) => view.subarray(i * width, (i + 1) * width)),
);
const envBytes = envViews.map((views) =>
  views.map((view) => Buffer.from(view.buffer, view.byteOffset, view.byteLength)),
);

async function opponentPolicy(modelPath) {
  const path = resolve(modelPath);
  const policy =
    policyCache.get(path) ??
    (await loadModel(path, parentPort ? (source) => requestResource('model', source) : undefined));
  policyCache.delete(path);
  policyCache.set(path, policy);
  if (policyCache.size > 8) policyCache.delete(policyCache.keys().next().value);
  return policy;
}

async function createOpponent(config, seed, side) {
  const type = config?.type ?? 'lua';
  if (type === 'always-tech')
    return {
      type,
      char: config.oppCharId,
      name: type,
      word: (state) => alwaysTechWord(state, side),
    };
  if (type === 'remilia_22b')
    return { type, char: 6, name: type, word: (state) => remilia22bOpponent(state, side) };
  if (
    ['defense-sparring', 'iron_turtle', 'tech_reactive', ...normalDefenseProfiles].includes(type)
  ) {
    const char = config.oppCharId ?? 5;
    return {
      type,
      char,
      name: type,
      ...createDefenseSparringAgent({
        side,
        charId: char,
        data,
        rng: episodeRng(seed, 'defender'),
        profile:
          type === 'defense-sparring'
            ? { wakeupMix: config.wakeupMix, whiffPunish: config.whiffPunish }
            : type,
      }),
    };
  }
  if (
    type === 'lua' &&
    (config.scriptId || (envDim !== 71 && !(generic && config.oppCharId === 5)))
  ) {
    const char = config.oppCharId ?? (config.scriptId ? godOpponent(config.scriptId).charId : 5);
    const scripts = trainingOpponents.filter((o) => o.charId === char);
    const script = config.scriptId
      ? godOpponent(config.scriptId)
      : scripts[Math.floor(makeRng(config.scriptSeed ?? seed)() * scripts.length)];
    if (script.charId !== char) throw new Error('Script and character disagree');
    const driver = isolateLua(
      await loadGodDriver(data, script.id, { seed, side }),
      side,
      script.id,
    );
    return {
      type,
      char,
      name: script.id,
      difficulty: script.difficulty,
      defaultDeck: script.defaultDeck,
      driver,
      word: driver.word,
    };
  }
  if (type === 'lua') {
    const difficulty = config?.difficulty ?? 'normal';
    if (!['normal', 'hard', 'super', 'human', 'easy'].includes(difficulty))
      throw new Error(`Invalid Lua difficulty ${difficulty}`);
    const driver = isolateLua(
      await loadYoumuDriver(data, { seed, difficulty, side }),
      side,
      difficulty,
    );
    return { type, difficulty, name: `lua:${difficulty}`, driver, word: driver.word };
  }
  if (type !== 'neural') throw new Error(`Unknown opponent type ${type}`);
  const policy = await opponentPolicy(config.modelPath);
  requireLoadedChar(policy.charId ?? 5);
  const humanBC = config.pool === 'human-bc';
  const humanLayout =
    policy.macroMode === 'generic' || (policy.arch === 'gru' && policy.featureVersion === 2);
  if (humanBC && (!humanLayout || policy.delay !== 0 || policy.charId !== config.oppCharId))
    throw Error('Human opponent model/character mismatch');
  const newAgent = (round) =>
    createAgent(policy, {
      data,
      advanceOptions,
      side,
      rng: makeRng((seed + 1000 * round) * 1315423911),
      actionRepeat: config.actionRepeat ?? policy.actionRepeat,
      temp: config.temp ?? 0.6,
      btnTemp: config.btnTemp ?? 0.9,
      delayTemp: config.delayTemp,
      sampleBtns: config.sampleBtns ?? true,
      profiler: telemetry ? phases : undefined,
      lazyMask: policy.macroMaskIndependent === true,
    });
  let agent = newAgent(0);
  return {
    type,
    char: policy.charId ?? 5,
    humanBC,
    name: config.name ?? policy.version,
    difficulty: null,
    word: (state, frame) => agent.word(state, frame),
    resetRound: (round) => {
      agent = newAgent(round);
    },
  };
}

// Executors retain the last observation for receipt, hitstop and facing
// checks. Rewards also read the old HP, tech fields and selected card.
// Detach those fields before the owned engine mutates its fighters.
function previousFighter(p) {
  const {
    hp,
    spirit,
    hitstop,
    characterId,
    poseId,
    actionId,
    currentFrame,
    sequenceId,
    direction,
    collisionType,
    poseCancellable,
    poseHighJumpCancellable,
    positionX,
    positionY,
    realLimit,
    untech,
  } = p;
  return {
    hp,
    spirit,
    hitstop,
    characterId,
    poseId,
    actionId,
    currentFrame,
    sequenceId,
    direction,
    collisionType,
    poseCancellable,
    poseHighJumpCancellable,
    positionX,
    positionY,
    realLimit,
    untech,
    comboCount: p.comboCount,
    mem: {
      [timeStop]: p.mem[timeStop],
      [timeStop + 1]: p.mem[timeStop + 1],
      2036: p.mem[2036],
      2108: p.mem[2108],
      2262: p.mem[2262],
      2263: p.mem[2263],
    },
    hand: {
      cards: { length: p.hand.cards.length, 0: p.hand.cards[0] },
      used: { length: p.hand.used.length },
    },
    inputData: { keyInput: { changeCard: p.inputData.keyInput.changeCard } },
  };
}

class Environment {
  constructor(config, opponent, index, snapshot) {
    const { seed, gamma, maxFrames, dmgTakenWeight = 1.2, winBonus = 10 } = config;
    if (
      !Number.isInteger(maxFrames) ||
      maxFrames < 1 ||
      maxFrames > 65535 ||
      !(gamma > 0 && gamma <= 1) ||
      ![dmgTakenWeight, winBonus].every(Number.isFinite)
    )
      throw new Error('Invalid macro environment configuration');
    Object.assign(this, { gamma, maxFrames, dmgTakenWeight, winBonus, opponent, index });
    this.profile = config.rewardProfile ?? flags['reward-profile'] ?? 'legacy';
    if (!rewardProfiles.includes(this.profile))
      throw Error('Unknown reward profile ' + this.profile);
    const named = this.profile !== 'legacy';
    this.curriculumCategory = config.curriculumCategory;
    this.char = opponent.char ?? 5;
    if (config.opponent?.oppCharId !== undefined && config.opponent.oppCharId !== this.char)
      throw new Error('Opponent character mismatch');
    this.pool = config.opponent?.pool ?? (opponent.type === 'neural' ? 'selfplay' : opponent.type);
    this.fullMatch =
      !snapshot &&
      (config.fullMatch === true || opponent.humanBC || (named && config.fullMatch === undefined));
    this.actions = new Set();
    this.side = snapshot?.key.side ?? 0;
    this.behavior = behavior && new BehaviorObserver(behavior, this.side, p1Char === 5, data);
    if (behavior) opponentIds[index] = opponentCode(this.char, this.pool, opponent.difficulty);
    this.maskOppChar = config.maskOppChar === true && envDim >= ENV_DIM_V2 + OPP_CHAR_COUNT;
    this.snapshot = snapshot?.key;
    this.grpoGroup = config.grpoGroup;
    if (snapshot) {
      this.battle = snapshot.state;
      if (config.modernDecks)
        this.decks = verifySnapshotDecks(data, this.battle, config.modernSnapshotDecks);
      this.state = this.battle;
      const drillConfig = named ? {} : config,
        drillObserver = named ? null : this.behavior;
      if (config.comboPool)
        this.combo = createComboDrill(this.state, this.side, drillConfig, drillObserver);
      if (config.specialistPool)
        this.specialist = specialistDrill(
          this.state,
          this.side,
          this.snapshot.category,
          drillConfig,
          drillObserver,
        );
      if (
        this.grpoGroup !== undefined &&
        (this.snapshot.category === '22b_crush' ||
          (this.snapshot.category === 'combo_confirm' && this.snapshot.tag !== 'okizeme'))
      ) {
        this.combo = createComboDrill(this.state, this.side, drillConfig, drillObserver);
      }
      if (this.grpoGroup !== undefined && this.snapshot.category === 'remilia_22b') {
        const category =
          this.state.players[1 - this.side].actionId === 564
            ? 'remilia_564_punish'
            : 'remilia_22b_defense';
        this.specialist = specialistDrill(
          this.state,
          this.side,
          category,
          drillConfig,
          drillObserver,
        );
      }
      this.maxFrames =
        config.grpoHorizon ??
        (this.specialist
          ? (config.specialistHorizon ?? 150)
          : this.combo
            ? (config.comboHorizon ?? 200)
            : (config.snapshotHorizon ?? 180));
      if (!Number.isInteger(this.maxFrames) || this.maxFrames < 1 || this.maxFrames > 65535)
        throw Error('Invalid snapshot horizon');
    } else {
      const deckRng = v3 || generic ? episodeRng(seed, 'decks') : undefined;
      const decks = trainingDecks(data, envDim, opponent, config, deckRng, p1Char, genericV3);
      if (
        !config.modernDecks &&
        v4 &&
        opponent.type === 'neural' &&
        !opponent.humanBC &&
        this.char !== 5 &&
        config.p2DeckId === undefined
      ) {
        decks[1] = mainstreamDeck(data, this.char, Math.floor(deckRng() * 3));
      }
      if (v3 || generic) this.decks = decks;
      this.battle = startYoumuDeckMatch(data, seed, openingOptions, this.char, decks, p1Char);
    }
    this.state = { ...this.battle };
    this.initialHp = this.state.players.map((p) => p.hp);
    this.roundStart = 0;
    this.damage = [0, 0];
    this.roundWins = [0, 0];
    if (named) {
      this.normal = normalMatchReward(
        this.profile,
        this.side,
        data,
        this.state,
        this.snapshot,
        this.behavior,
      );
      this.liveDamage = [0, 0];
    } else if (
      config.pressureReward ||
      Object.keys(pressureDefaults).length ||
      snapshot ||
      opponent.type === 'defense-sparring'
    ) {
      this.shaping = workerShaping(
        this.side,
        { ...pressureDefaults, ...config.pressureReward },
        data,
        this.behavior,
      );
    }
    this.liveOptions = this.shaping ? { ...advanceOptions, stats: this.shaping } : advanceOptions;
    const crush = Number(config.selfCrushPenalty ?? flags['self-crush-penalty'] ?? 0);
    const flight = Number(config.lowSpiritFlightPenalty ?? flags['low-spirit-flight-penalty'] ?? 0);
    if (!named && (crush !== 0 || flight !== 0))
      this.spiritCost = spiritPenalty(this.side, crush, flight, this.behavior);
    if (this.normal || this.specialist || this.spiritCost || opponent.event || this.behavior)
      this.liveOptions = {
        ...advanceOptions,
        stats: {
          event: (e) => {
            this.normal?.event(e, this.battle);
            this.shaping?.event(e);
            this.specialist?.event(e);
            this.spiritCost?.event(e);
            opponent.event?.(e);
            this.behavior?.event(e, this.battle);
          },
        },
      };
    this.stepBattle = replayStepper(this.battle, data, this.liveOptions.stats, advanceOptions);
    if (this.fullMatch)
      this.stepBetweenRounds = replayStepper(this.battle, data, undefined, advanceOptions);
    this.clock = v3 && createCancelClock();
    this.executor = createMacroExecutor({
      side: this.side,
      holdCadence: 4,
      data,
      actionable: true,
      v3,
      v4,
      v5,
      exactHold: v3,
      myonDeliveryGate,
      advanceOptions,
    });
    this.maskOptions = {
      data,
      charId: p1Char,
      macroSchema,
      actionable: true,
      v3,
      v4,
      v5,
      exactHold: v3,
      myonDeliveryGate,
      advanceOptions,
      macroMask: macros.subarray(index * MACRO_COUNT, (index + 1) * MACRO_COUNT),
      delayMask: delays.subarray(index * MACRO_COUNT, (index + 1) * MACRO_COUNT),
    };
    this.frames = 0;
    this.macroSteps = 0;
    this.episodeReward = 0;
    this.done = false;
    if (this.clock) this.maskOptions.cancelContactAge = this.clock(this.state, this.side);
    // 快照开场被锁时先暴露唯一的 WAIT，把这段时间和奖励计入第一步；普通开局在 reset 内推进到可决策帧。
    if (snapshot) {
      // The opening forced span is part of the demonstration horizon and reward.
      this.forcedStart = !this.ready();
      if (this.forcedStart) {
        this.maskOptions.macroMask.fill(0);
        this.maskOptions.delayMask.fill(0);
        this.maskOptions.macroMask[0] = this.maskOptions.delayMask[0] = 1;
      }
    } else {
      while (!this.ready() && !this.done) this.tick();
    }
    if (this.done) throw new Error('Round ended before its first decision');
    this.observe();
    durations[index] = 0;
    rewards[index] = 0;
  }

  // 先确认执行器已释放控制，再从当前帧的合法掩码判断是否需要策略选择。
  ready() {
    if (!this.executor.needsDecision(this.state)) return false;
    const start = measuring && performance.now();
    this.masks = extractMacroMasks(this.state, this.side, this.maskOptions);
    if (!this.masks.legalMacroCount) throw new Error('Empty macro mask');
    const decision = hasMacroDecision(this.state, this.side, this.masks);
    if (measuring) phases.p1MaskMs += performance.now() - start;
    return decision;
  }

  tick() {
    const state = this.state;
    const word = this.executor.nextWord(state);
    let start = measuring && performance.now();
    const other = this.opponent.word(state, this.frames - this.roundStart);
    if (measuring) p2WordMs += performance.now() - start;
    // Each observation keeps its own identity for state-keyed forecast caches
    // and executor/policy deduplication. Only this worker owns the engine state.
    if (this.normal && state.matchState === fighting) this.normal.before(state);
    state.players = state.players.map(previousFighter);
    start = measuring && performance.now();
    this.stepBattle(this.side ? other : word, this.side ? word : other);
    if (measuring) phases.simStepMs += performance.now() - start;
    this.state = { ...this.battle };
    if (this.clock) {
      start = measuring && performance.now();
      this.maskOptions.cancelContactAge = this.clock(this.state, this.side);
      if (measuring) phases.p1MaskMs += performance.now() - start;
    }
    this.frames++;
    start = measuring && performance.now();
    const p1 = this.state.players[this.side],
      p2 = this.state.players[1 - this.side];
    // tick 以学习方视角结算一帧。legacy 用血量差加可选塑形；命名奖励配置由 normal 的事件、前后帧及终局账本结算。
    const dealt = state.players[1 - this.side].hp - p2.hp;
    const taken = this.dmgTakenWeight * (state.players[this.side].hp - p1.hp);
    let reward = this.normal ? 0 : (dealt - taken) / 1000;
    const roundEnd =
      this.state.matchState !== fighting ||
      (this.snapshot &&
        (this.state.currentRound !== this.snapshot.round || p1.hp <= 0 || p2.hp <= 0));
    if (this.behavior?.active) {
      this.behavior.frame(state, this.state, roundEnd, this.executor);
      if (!this.normal && dealt) this.behavior.reward(rewardIndex.damageDealt, dealt / 1000);
      if (!this.normal && taken) this.behavior.reward(rewardIndex.damageTaken, -taken / 1000);
    }
    if (this.normal && state.matchState === fighting) {
      this.liveDamage[0] += dealt;
      this.liveDamage[1] += state.players[this.side].hp - p1.hp;
      this.normal.frame(state, this.state, roundEnd, roundEnd || this.frames >= this.maxFrames);
    }
    if (this.shaping) {
      this.shaping.frame(state, this.state, roundEnd, roundEnd || this.frames >= this.maxFrames);
      reward += this.shaping.take();
    }
    if (this.spiritCost)
      reward -= this.spiritCost.take(state.players[this.side], state.players[1 - this.side]);
    if (this.combo) reward += this.combo.tick(this.state, roundEnd);
    if (this.specialist) reward += this.specialist.tick(state, this.state);
    let matchEnd = roundEnd;
    const ownHp = p1.hp,
      oppHp = p2.hp;
    if (roundEnd && this.fullMatch) {
      if (ownHp !== oppHp) this.roundWins[Number(oppHp > ownHp)]++;
      if (measuring) {
        const now = performance.now();
        phases.obsRewardMs += now - start;
        start = now;
      }
      for (
        let i = 0;
        i < 1800 && this.battle.matchState !== fighting && !matchFinished(this.battle);
        i++
      )
        this.stepBetweenRounds(0, 0);
      if (measuring) phases.simStepMs += performance.now() - start;
      this.state = { ...this.battle };
      matchEnd = matchFinished(this.state);
      if (!matchEnd) {
        if (this.battle.matchState !== fighting) throw Error('Match round transition stalled');
        this.damage[0] += this.initialHp[1] - oppHp;
        this.damage[1] += this.initialHp[0] - ownHp;
        this.initialHp = this.state.players.map((p) => p.hp);
        this.roundStart = this.frames;
        this.opponent.resetRound?.(this.state.currentRound);
        this.executor = createMacroExecutor({
          ...this.maskOptions,
          side: this.side,
          holdCadence: 4,
        });
        if (v3) {
          this.clock = createCancelClock();
          this.maskOptions.cancelContactAge = this.clock(this.state, this.side);
        }
      }
      start = measuring && performance.now();
    }
    // 整场模式在局间用空输入推进；只有整场结束、连段练习完成或达到帧上限才在这里结束该 episode。
    this.done = matchEnd || this.combo?.done || this.frames >= this.maxFrames;
    if (this.done && this.shaping) {
      this.shaping.finishEpisode();
      reward += this.shaping.take();
    }
    let bonus = 0;
    if (this.normal) {
      if (this.done) {
        this.matchCompleted = Boolean(this.fullMatch && matchEnd && matchFinished(this.state));
        this.truncated =
          !this.matchCompleted &&
          this.frames >= this.maxFrames &&
          this.state.matchState === fighting &&
          !this.combo?.done;
        const score = this.state.players.map((p) => p.score);
        this.matchOutcome = this.matchCompleted
          ? Math.sign(score[this.side] - score[1 - this.side])
          : 0;
        this.normal.finishMatch(this.matchCompleted, score);
      }
      reward += this.normal.take();
    } else if (this.fullMatch) {
      if (this.done) {
        this.matchOutcome =
          Math.sign(this.roundWins[0] - this.roundWins[1]) || Math.sign(ownHp - oppHp);
        bonus = this.winBonus * this.matchOutcome;
      }
    } else if (roundEnd || (this.done && !this.snapshot))
      bonus = this.winBonus * Math.sign(p1.hp - p2.hp);
    reward += bonus;
    if (bonus && this.behavior?.active) this.behavior.reward(rewardIndex.winBonus, bonus);
    this.episodeReward += reward;
    if (measuring) phases.obsRewardMs += performance.now() - start;
    return reward;
  }

  observe() {
    const i = this.index;
    own.set(extractSelfFeaturesV2(this.state, this.side), i * SELF_DIM);
    own.set(
      extractMacroExtraFeatures(this.state, this.side, this.maskOptions),
      i * SELF_DIM + SELF_DIM_V2,
    );
    env.set(macroEnvFeatures(this.state, this.side, envDim, data), i * envDim);
    if (this.maskOppChar)
      env.fill(0, i * envDim + ENV_DIM_V2, i * envDim + ENV_DIM_V2 + OPP_CHAR_COUNT);
    if (hasCardTokens) {
      const { selfCards, oppCards } = extractHandCardTokens(this.state, this.side);
      ownCardIds.set(selfCards, i * HAND_SLOTS);
      oppCardIds.set(oppCards, i * HAND_SLOTS);
    }
    [ownAct[i], oppAct[i]] = extractActionIds(this.state, this.side);
    if (this.done) {
      this.maskOptions.macroMask.fill(0);
      this.maskOptions.delayMask.fill(0);
      this.maskOptions.macroMask[0] = this.maskOptions.delayMask[0] = 1;
    }
    cancels[i] = Number(!this.done && this.masks.isCancelContext);
    dones[i] = Number(this.done);
  }

  step(macro, bucket) {
    if (this.done) throw new Error('Reset a terminal environment before stepping');
    if (
      macro >= MACRO_COUNT ||
      bucket >= DELAY_BUCKETS.length ||
      !this.masks.macroMask[macro] ||
      !(this.masks.delayMask[macro] & (1 << bucket))
    ) {
      throw new Error(`Masked macro ${macro}/${bucket} in environment ${this.index}`);
    }
    const executed = !this.forcedStart,
      executor = this.executor;
    if (executed) executor.startMacro(this.state, macro, DELAY_BUCKETS[bucket]);
    this.forcedStart = false;
    this.macroSteps++;
    this.actions.add(macro);
    let reward = 0,
      discount = 1,
      dt = 0;
    this.behavior?.begin();
    // 一步覆盖 dt 个 tick：传回 Σ γ^i r_i 和 dt，训练端用 γ^dt 衔接下一次决策的价值。
    do {
      if (this.behavior) this.behavior.discount = discount;
      reward += discount * this.tick();
      discount *= this.gamma;
      dt++;
    } while (!this.done && !this.ready());
    this.behavior?.finish(
      executed ? executor.outcomeCode() : MACRO_OUTCOME.forced,
      this.done,
      reward,
    );
    const obsStart = measuring && performance.now();
    rewards[this.index] = reward;
    durations[this.index] = dt;
    this.observe();
    if (measuring) phases.obsRewardMs += performance.now() - obsStart;
    if (!this.done) return null;
    const p1Hp = this.state.players[this.side].hp,
      p2Hp = this.state.players[1 - this.side].hp;
    const dmgDealt = this.liveDamage?.[0] ?? this.damage[0] + this.initialHp[1 - this.side] - p2Hp;
    const dmgTaken = this.liveDamage?.[1] ?? this.damage[1] + this.initialHp[this.side] - p1Hp;
    const outcome =
      this.snapshot && this.state.matchState === fighting && p1Hp && p2Hp
        ? matchWinner(dmgDealt, dmgTaken, this.opponent.type)
        : matchWinner(p1Hp, p2Hp, this.opponent.type);
    let winner = outcome;
    if (this.fullMatch) winner = matchWinner(this.matchOutcome, 0, this.opponent.type);
    if (outcome === 'lua_p2' && this.combo) winner = 'dummy_p2';
    if (outcome === 'lua_p2' && (this.specialist || this.opponent.type === 'defense-sparring'))
      winner = 'sparring_p2';
    if (this.normal && !this.matchCompleted) winner = this.snapshot ? 'snapshot' : 'truncated';
    const slice = (values, width) =>
      Array.from(values.subarray(this.index * width, (this.index + 1) * width));
    return {
      envIndex: this.index,
      p1Hp,
      p2Hp,
      dmgDealt,
      dmgTaken,
      snapshot: this.snapshot,
      decks: this.decks,
      ...(this.curriculumCategory &&
      !this.fullMatch &&
      !this.snapshot &&
      (p1Hp <= 0 || p2Hp <= 0) &&
      p1Hp !== p2Hp
        ? { drillRoundWinner: p1Hp > p2Hp ? 'learner' : 'opponent' }
        : {}),
      ...(this.normal
        ? {
            rewardProfile: this.profile,
            rewardLedger: this.normal.ledger,
            matchCompleted: this.matchCompleted,
            truncated: this.truncated,
            curriculumCategory: this.curriculumCategory,
            ...(this.truncated && this.state.matchState === fighting
              ? {
                  bootstrapObservation: {
                    self: slice(own, SELF_DIM),
                    env: slice(env, envDim),
                    selfAct: ownAct[this.index],
                    oppAct: oppAct[this.index],
                    ...(hasCardTokens
                      ? {
                          selfCards: slice(ownCardIds, HAND_SLOTS),
                          oppCards: slice(oppCardIds, HAND_SLOTS),
                        }
                      : {}),
                  },
                }
              : {}),
          }
        : {}),
      ...(this.grpoGroup === undefined ? {} : { grpoGroup: this.grpoGroup }),
      ...this.combo?.stats,
      ...this.specialist?.stats,
      ...(this.fullMatch ? { roundWins: this.roundWins } : {}),
      pressureEvents: this.normal?.totals ?? this.shaping?.totals,
      luaWarnings: this.opponent.driver?.warningCount ?? 0,
      frames: this.frames,
      macroSteps: this.macroSteps,
      reward: this.episodeReward,
      ...(generic ? { p1Char } : {}),
      winner,
      opponentType: this.opponent.type,
      oppCharId: this.char,
      pool: this.pool,
      actions: [...this.actions],
      opponentName: this.opponent.name,
      difficulty: this.opponent.difficulty,
    };
  }
}

const schemaTag =
  envDim === 71
    ? Buffer.alloc(0)
    : Buffer.from(genericV3 ? 'MGV3' : v5 ? 'MCV5' : v4 ? 'MCV4' : v3 ? 'MCV3' : 'MCV2');
async function writeResponse(jsMs = 0, episodes = [], tail = null) {
  const metadata = episodes.length ? Buffer.from(JSON.stringify(episodes)) : null;
  response.writeDoubleLE(jsMs, 0);
  response.writeUInt32LE(metadata?.length ?? 0, 8);
  const parts = [schemaTag, response];
  if (telemetryBytes) parts.push(telemetryBytes);
  if (metadata) parts.push(metadata);
  if (tail) parts.push(tail);
  await writePayload(parts);
}

async function writePayload(parts) {
  const length = parts.reduce((total, part) => total + part.length, 0);
  if (parentPort) {
    const prefix = 8;
    const payload = Buffer.allocUnsafeSlow(prefix + length);
    payload.writeUInt32LE(workerData.id, 0);
    payload.writeUInt32LE(length, 4);
    let offset = prefix;
    for (const part of parts) {
      payload.set(part, offset);
      offset += part.length;
    }
    parentPort.postMessage({ kind: 'reply', payload }, [payload.buffer]);
    return;
  }
  const payload = Buffer.concat(parts, length);
  await new Promise((resolveWrite, reject) =>
    process.stdout.write(payload, (err) => (err ? reject(err) : resolveWrite())),
  );
}

const sampleEpisode = createEpisodeSampler(
  envDim === 71,
  generic || v4,
  parentPort
    ? async (path, options) => attachTrainingPool(await requestResource('pool', path, options))
    : undefined,
);
async function reset({ envIndices, configs }) {
  if (!Array.isArray(envIndices) || envIndices.length !== configs?.length)
    throw new Error('Invalid reset batch');
  for (const [i, index] of envIndices.entries()) {
    if (!Number.isInteger(index) || index < 0 || index >= size)
      throw new Error('Invalid reset index');
    let config = configs[i];
    for (const char of [config.oppCharId, config.opponent?.oppCharId]) {
      if (char != null) requireLoadedChar(char);
    }
    // Trainer reset packets already carry a mutually exclusive pool choice.
    // Standalone workers can also sample specialist resets via launch flags.
    if (
      !config.grpoPool &&
      !config.snapshotPool &&
      !config.comboPool &&
      !config.specialistPool &&
      specialistRatio &&
      episodeRng(config.seed, 'specialist-reset')() < specialistRatio
    ) {
      config = { ...config, specialistPool: flags['specialist-pool'] };
    }
    if (config.specialistPool) config = { ...specialistDefaults, ...config };
    if (
      humanProb &&
      !config.grpoPool &&
      !config.snapshotPool &&
      !config.comboPool &&
      !config.specialistPool
    ) {
      const rng = episodeRng(config.seed, 'human-opponent');
      if (rng() < humanProb) {
        const allowed = config.oppChars ?? (envDim === 71 ? [5] : null);
        const candidates = humanModels.filter(
          (m) =>
            (!allowed || allowed.includes(m.oppCharId)) &&
            (config.oppCharId === undefined || config.oppCharId === m.oppCharId),
        );
        if (!candidates.length) throw Error('No eligible human BC opponent');
        config = { ...config, opponent: candidates[Math.floor(rng() * candidates.length)] };
      }
    }
    if (
      hasCardTokens &&
      config.opponent?.type === 'neural' &&
      config.oppCharId === undefined &&
      config.opponent.oppCharId === undefined
    ) {
      const policy = await opponentPolicy(config.opponent.modelPath);
      config = { ...config, opponent: { ...config.opponent, oppCharId: policy.charId } };
    }
    const { opponent, snapshot } = await sampleEpisode(config);
    requireLoadedChar(opponent.oppCharId);
    for (const player of snapshot?.state.players ?? []) requireLoadedChar(player.characterId);
    const driver = await createOpponent(opponent, config.seed, 1 - (snapshot?.key.side ?? 0));
    requireLoadedChar(driver.char ?? 5);
    environments[index] = new Environment({ ...config, opponent }, driver, index, snapshot);
    if (actor) {
      environments[index].p1Hidden = new Float32Array(actor.hiddenDim);
      environments[index].p1Rng = episodeRng(config.seed, 'p1-rollout');
    }
  }
}

// 本地 rollout 用各环境自己的 GRU 隐状态和随机源采样。先存动作前的观测，再存宏、条件延迟、奖励、dt 与 done。
async function rollout({ steps, configs, grouped = false }) {
  if (!actor || steps?.length !== size || !steps.every((n) => Number.isSafeInteger(n) && n >= 0)) {
    throw Error('Invalid local rollout request');
  }
  const hidden = Buffer.allocUnsafe(size * actor.hiddenDim * 4);
  const records = Buffer.allocUnsafe(steps.reduce((a, b) => a + b, 0) * transitionBytes);
  const counts = new Array(size).fill(0),
    episodes = [],
    resetEnvs = [];
  let used = 0,
    pos = 0,
    resetMs = 0,
    exhausted = false;
  const start = startTiming();
  for (let i = 0; i < size; i++) {
    let environment = environments[i];
    const h = environment.p1Hidden;
    hidden.set(Buffer.from(h.buffer, h.byteOffset, h.byteLength), i * h.byteLength);
    const [self, features, , , mask, delayMask, selfCards, oppCards] = envViews[i];
    while (environment.done || counts[i] < steps[i]) {
      if (environment.done) {
        if (grouped) break;
        if (used === configs.length) {
          exhausted = true;
          break;
        }
        const resetStart = performance.now();
        const { p2MaskMs, p2NnMs } = phases;
        measuring = false;
        await reset({ envIndices: [i], configs: [configs[used++]] });
        resetMs += performance.now() - resetStart;
        Object.assign(phases, { p2MaskMs, p2NnMs });
        resetEnvs.push(i);
        measuring = Boolean(telemetry);
        environment = environments[i];
        if (counts[i] === steps[i]) break;
      }
      const stepStart = performance.now();
      for (const bytes of envBytes[i]) {
        records.set(bytes, pos);
        pos += bytes.length;
      }
      const nnStart = performance.now();
      const result = actor.forward(
        self,
        features,
        ownAct[i],
        oppAct[i],
        environment.p1Hidden,
        selfCards,
        oppCards,
      );
      environment.p1Hidden = result.hNext;
      const macro = sampleMasked(result.macroLogits, (id) => mask[id] !== 0, 1, environment.p1Rng);
      const bits = delayMask[macro];
      const delay =
        bits === 1
          ? 0
          : sampleMasked(
              actor.delayLogits(result.output, macro),
              (id) => (bits & (1 << id)) !== 0,
              1,
              environment.p1Rng,
            );
      if (telemetry) phases.p1NnMs += performance.now() - nnStart;
      const episode = environment.step(macro, delay);
      records[pos++] = macro;
      records[pos++] = delay;
      records.writeFloatLE(rewards[i], pos);
      records.writeUInt16LE(durations[i], pos + 4);
      records[pos + 6] = dones[i];
      records.writeDoubleLE(performance.now() - stepStart, pos + 7);
      pos += 15;
      if (episode) episodes.push({ ...episode, step: counts[i] });
      counts[i]++;
    }
  }
  const total = finishTiming(start);
  const metadata = Buffer.from(JSON.stringify({ counts, resetEnvs, resetMs, exhausted, episodes }));
  const prefix = Buffer.allocUnsafe(16);
  prefix.writeUInt32LE(
    12 +
      metadata.length +
      (telemetryBytes?.length ?? 0) +
      hidden.length +
      pos +
      response.length -
      header,
    0,
  );
  prefix.writeUInt32LE(metadata.length, 4);
  prefix.writeDoubleLE(total, 8);
  await writePayload([
    prefix,
    metadata,
    ...(telemetryBytes ? [telemetryBytes] : []),
    hidden,
    records.subarray(0, pos),
    response.subarray(header),
  ]);
}

// 操作码：1 按索引重置，2 批量执行宏/桶，3 关闭独立进程，4 读出遥测（须启用），5 更新 P1 权重，6 本地采样。
// 1、5、6 在操作码后带小端 uint32 负载长度；2 为每个环境各带两个字节。线程模式的关闭和权重更新由宿主协调。
function packetLength(packet) {
  switch (packet[0]) {
    case 1:
    case 5: // UPDATE_P1_WEIGHTS
    case 6: // ROLLOUT
      return packet.length < 5 ? Infinity : 5 + packet.readUInt32LE(1);
    case 2:
      return 1 + size * 2;
    case 3:
      return 1;
    case 4:
      if (telemetry) return 1;
      break;
  }
  throw new Error(`Unknown macro environment opcode ${packet[0]}`);
}

async function handlePacket(packet) {
  if (packet[0] === 1) {
    await reset(JSON.parse(packet.toString('utf8', 5)));
    telemetryBytes?.fill(0);
    await writeResponse();
    return;
  }
  // The coordinator drains GC published after the last step or terminal reset.
  if (packet[0] === 4) {
    telemetryBytes.fill(0);
    writeGcDelta();
    gcStart = Infinity;
    await writeResponse(0, [], behaviorBytes);
    behavior?.fill(0);
    return;
  }
  if (packet[0] === 5) {
    if (parentPort) throw Error('Threaded actor weights belong to the host');
    const { model, bytes } = readPolicyWeights(packet.subarray(5));
    if (model) {
      actorBuffer = new ArrayBuffer(bytes.length);
      initializeActor(model, actorBuffer);
    }
    if (actorBuffer?.byteLength !== bytes.length) throw Error('Actor weight size mismatch');
    const start = performance.now();
    new Uint8Array(actorBuffer).set(bytes);
    const reply = Buffer.alloc(9);
    reply[0] = 5;
    reply.writeDoubleLE(performance.now() - start, 1);
    await writePayload([reply]);
    return;
  }
  if (environments.includes(null)) throw new Error('Reset all macro environments before stepping');
  if (packet[0] === 6) return rollout(JSON.parse(packet.toString('utf8', 5)));
  const start = startTiming(),
    episodes = [];
  for (const [i, environment] of environments.entries()) {
    if (environment.done && environment.grpoGroup !== undefined) {
      rewards[i] = durations[i] = 0;
      continue;
    }
    const episode = environment.step(packet[1 + i * 2], packet[2 + i * 2]);
    if (episode) episodes.push(episode);
  }
  await writeResponse(finishTiming(start), episodes);
}

if (parentPort) {
  parentPort.on('message', async (message) => {
    if (message.kind === 'close') return parentPort.close();
    if (message.kind === 'actor') {
      initializeActor(message.model, message.buffer);
      parentPort.postMessage({ kind: 'actor-ready' });
      return;
    }
    if (message.kind !== 'request') return;
    const packet = Buffer.from(
      message.packet.buffer,
      message.packet.byteOffset,
      message.packet.byteLength,
    );
    if (packetLength(packet) !== packet.length || packet[0] === 3)
      throw new Error('Invalid macro environment request');
    await handlePacket(packet);
  });
} else {
  for await (const packet of readBinaryPackets(process.stdin, packetLength)) {
    if (packet[0] === 3) break;
    await handlePacket(packet);
  }
}
