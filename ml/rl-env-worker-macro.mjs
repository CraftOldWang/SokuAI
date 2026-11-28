import { endianness } from 'node:os';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { loadMacroMatchData } from './macro-match-data.mjs';
import { advance } from '../battle/engine.mjs';
import { cloneYoumuTrainingFrame } from '../battle/advance-frame.mjs';
import { Bb as matchFinished, Ha as fighting } from '../battle/game-rules.mjs';
import { alwaysTechWord, createComboDrill } from './combo-drill.mjs';
import { godOpponent, isolateLua, loadGodDriver, trainingOpponents } from '../battle/god-ai.mjs';
import { createDefenseSparringAgent } from './defense-sparring.mjs';
import { remilia22bOpponent, specialistDrill } from './specialist-drill.mjs';
import { pressureReward } from './pressure-reward.mjs';
import { spiritPenalty } from './spirit-economy.mjs';
import { createEpisodeSampler, episodeRng } from './pressure-episodes.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import { MACRO_V3_SELF_DIM, MACRO_V3_ENV_DIM, MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM, HAND_SLOTS,
  ENV_DIM_V2, OPP_CHAR_COUNT, SELF_DIM_V2, extractActionIds, extractHandCardTokens, macroEnvFeatures, extractSelfFeaturesV2 } from './features.mjs';
import { createAgent, loadModel, makeRng, matchWinner } from './policy-runtime.mjs';
import { mainstreamDeck, startYoumuDeckMatch, trainingDecks } from './youmu-decks.mjs';

const argv = process.argv.slice(2);
const modelArgs = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] !== '--human-opp-models') continue;
  let end = i + 1;
  while (end < argv.length && !argv[end].startsWith('--')) modelArgs.push(argv[end++]);
  if (end === i + 1) throw Error('--human-opp-models needs paths');
  argv.splice(i, end - i);
  i--;
}
const {values:flags,positionals} = parseArgs({args:argv,allowPositionals:true,options:{help:{type:'boolean'},...Object.fromEntries(
  ['p1-char','specialist-pool','specialist-ratio','specialist-horizon','tech-catch-bonus','punish-bonus','human-opp-prob',
    'self-crush-penalty','low-spirit-flight-penalty','block-bonus','counter-taken-penalty',
    'graze-bonus','wasted-spell-penalty'].map(k=>[k,{type:'string'}]))}});
if (flags.help) {
  console.log('Worker [size] [envDim] [gate] [--human-opp-models paths...] [--human-opp-prob 0..1]\n' +
    '--self-crush-penalty: reward subtracted per own guard crush, first 3/episode.\n' +
    '--block-bonus and --counter-taken-penalty: first 30 melee blocks and 5 counters taken per episode.\n' +
    '--graze-bonus and --wasted-spell-penalty: first 25 grazed enemy projectiles and 6 whiffed Youmu spells per episode.\n' +
    '--low-spirit-flight-penalty: reward subtracted per fighting frame starting in action 214 at spirit <=200, first 100/episode. Both default to zero.');
  process.exit(0);
}
const humanProb = Number(flags['human-opp-prob'] ?? 0);
const pressureDefaults = {};
for (const [flag, key] of [['block-bonus','block'], ['counter-taken-penalty','counterTaken'],
  ['graze-bonus','graze'], ['wasted-spell-penalty','wastedSpell']]) {
  const value = Number(flags[flag] ?? 0);
  if (!Number.isFinite(value) || value < 0) throw Error('Invalid --' + flag);
  if (value) pressureDefaults[key] = value;
}
if (!(humanProb >= 0 && humanProb <= 1) || humanProb && !modelArgs.length) throw Error('Invalid human opponent probability or empty pool');
const size = Number(positionals[0] ?? 3);
if (!Number.isSafeInteger(size) || size < 1) throw new Error('Invalid environment batch size');
if (endianness() !== 'LE') throw new Error('Macro IPC requires little-endian typed arrays');
const generic = flags['p1-char']!==undefined;
const p1Char = Number(flags['p1-char']??5);
const envDim = Number(positionals[1] ?? (generic?91:71));
if (generic && (envDim!==91 || !Number.isInteger(p1Char) || p1Char<0 || p1Char>19)) throw Error('Generic P1 requires char 0..19 and envDim 91');
const v4 = envDim === MACRO_V4_ENV_DIM;
const v3 = envDim === MACRO_V3_ENV_DIM || v4;
const myonDeliveryGate = positionals[2] === undefined ? v3 : positionals[2] === "true";
const specialistRatio=Number(flags['specialist-ratio'] ?? 0);
const specialistDefaults={specialistHorizon:Number(flags['specialist-horizon'] ?? 150),
  techCatchBonus:Number(flags['tech-catch-bonus'] ?? 0),punishBonus:Number(flags['punish-bonus'] ?? 0)};
if (!(specialistRatio>=0 && specialistRatio<=1) || specialistRatio && !flags['specialist-pool'] ||
    !Number.isInteger(specialistDefaults.specialistHorizon) || specialistDefaults.specialistHorizon<1 ||
    specialistDefaults.specialistHorizon>65535 || ![specialistDefaults.techCatchBonus,specialistDefaults.punishBonus]
      .every(n=>Number.isFinite(n) && n>=0)) throw Error('Invalid worker specialist options');
if (![71,91,MACRO_V3_ENV_DIM,MACRO_V4_ENV_DIM].includes(envDim)) throw new Error('Invalid IPC envDim');
const data = await loadMacroMatchData(envDim !== 71);
const {
  createCancelClock, createMacroExecutor, extractMacroExtraFeatures, extractMacroMasks, hasMacroDecision,
  DELAY_BUCKETS, MACRO_COUNT, MACRO_EXTRA_DIM,
} = await import(generic?'./generic-macros.mjs':'./macros.mjs');
const SELF_DIM = v4 ? MACRO_V4_SELF_DIM : v3 ? MACRO_V3_SELF_DIM : SELF_DIM_V2 + MACRO_EXTRA_DIM;

const advanceOptions = generic ? (await import('./generic-macro-timeline.mjs')).genericAdvanceOptions :
  envDim !== 71 ? {} : { cloneFrame: cloneYoumuTrainingFrame };
const environments = Array(size).fill(null);
const policyCache = new Map();
const humanModels = [];
for (const name of modelArgs) {
  const path = resolve(name), policy = await loadModel(path);
  policyCache.set(path, policy);
  humanModels.push({type:'neural', pool:'human-bc', modelPath:path, oppCharId:policy.charId});
}

// Same 12-byte header and opcodes as rl-env-worker-batch.mjs. Place dt before
// the byte arrays so every typed-array block starts on its native alignment.
const header = 12;
const cardBytes = v4 ? 2 * HAND_SLOTS * Uint16Array.BYTES_PER_ELEMENT : 0;
const response = Buffer.alloc(header + size * ((SELF_DIM + envDim + 3) * 4 + 2 + MACRO_COUNT * 2 + 2 + cardBytes));
let offset = header;
function field(Type, width = 1) {
  const view = new Type(response.buffer, response.byteOffset + offset, size * width);
  offset += view.byteLength;
  return view;
}
const own = field(Float32Array, SELF_DIM), env = field(Float32Array, envDim);
const ownAct = field(Int32Array), oppAct = field(Int32Array), rewards = field(Float32Array);
const durations = field(Uint16Array), dones = field(Uint8Array), cancels = field(Uint8Array);
const macros = field(Uint8Array, MACRO_COUNT), delays = field(Uint8Array, MACRO_COUNT);
const ownCardIds = v4 ? field(Uint16Array, HAND_SLOTS) : null;
const oppCardIds = v4 ? field(Uint16Array, HAND_SLOTS) : null;

async function opponentPolicy(modelPath) {
  const path = resolve(modelPath);
  const policy = policyCache.get(path) ?? await loadModel(path);
  policyCache.delete(path);
  policyCache.set(path, policy);
  if (policyCache.size > 8) policyCache.delete(policyCache.keys().next().value);
  return policy;
}

async function createOpponent(config, seed, side) {
  const type = config?.type ?? 'lua';
  if (type === 'always-tech') return {type, char:config.oppCharId, name:type, word:state => alwaysTechWord(state, side)};
  if (type === 'remilia_22b') return {type, char:6, name:type, word:state => remilia22bOpponent(state, side)};
  if (['defense-sparring','iron_turtle','tech_reactive'].includes(type)) {
    const char = config.oppCharId ?? 5;
    return {type, char, name:type, ...createDefenseSparringAgent({side, charId:char, data, rng:episodeRng(seed,'defender'),
      profile:type==='defense-sparring'?{}:type})};
  }
  if (type === 'lua' && (config.scriptId || envDim !== 71 && !(generic && config.oppCharId === 5))) {
    const char = config.oppCharId ?? (config.scriptId ? godOpponent(config.scriptId).charId : 5);
    const scripts = trainingOpponents.filter(o => o.charId === char);
    const script = config.scriptId ? godOpponent(config.scriptId) : scripts[Math.floor(makeRng(config.scriptSeed ?? seed)() * scripts.length)];
    if (script.charId !== char) throw new Error('Script and character disagree');
    const driver = isolateLua(await loadGodDriver(data, script.id, {seed, side}), side, script.id);
    return {type, char, name: script.id, difficulty: script.difficulty, defaultDeck: script.defaultDeck,
      driver, word:driver.word};
  }
  if (type === 'lua') {
    const difficulty = config?.difficulty ?? 'normal';
    if (!['normal', 'hard', 'super', 'human', 'easy'].includes(difficulty)) throw new Error(`Invalid Lua difficulty ${difficulty}`);
    const driver = isolateLua(await loadYoumuDriver(data, {seed, difficulty, side}), side, difficulty);
    return {type, difficulty, name:`lua:${difficulty}`, driver, word:driver.word};
  }
  if (type !== 'neural') throw new Error(`Unknown opponent type ${type}`);
  const policy = await opponentPolicy(config.modelPath);
  const humanBC = config.pool === 'human-bc';
  if (humanBC && ((policy.arch !== 'gru' && policy.macroMode!=='generic') || policy.featureVersion !== 2 || policy.delay !== 0 ||
      policy.charId !== config.oppCharId)) throw Error('Human opponent model/character mismatch');
  const newAgent = round => createAgent(policy, { data, advanceOptions, side, rng: makeRng((seed + 1000 * round) * 1315423911),
    actionRepeat: config.actionRepeat ?? policy.actionRepeat, temp: config.temp ?? 0.6,
    btnTemp: config.btnTemp ?? 0.9, delayTemp: config.delayTemp, sampleBtns: config.sampleBtns ?? true });
  let agent = newAgent(0);
  return { type, char:policy.charId ?? 5, humanBC, name: config.name ?? policy.version, difficulty: null,
    word:(state, frame) => agent.word(state, frame), resetRound:round => { agent = newAgent(round); } };
}

class Environment {
  constructor(config, opponent, index, snapshot) {
    const { seed, gamma, maxFrames, dmgTakenWeight = 1.2, winBonus = 10 } = config;
    if (!Number.isInteger(maxFrames) || maxFrames < 1 || maxFrames > 65535 || !(gamma > 0 && gamma <= 1) ||
        ![dmgTakenWeight, winBonus].every(Number.isFinite)) throw new Error('Invalid macro environment configuration');
    Object.assign(this, { gamma, maxFrames, dmgTakenWeight, winBonus, opponent, index });
    this.char = opponent.char ?? 5;
    if (config.opponent?.oppCharId !== undefined && config.opponent.oppCharId !== this.char) throw new Error('Opponent character mismatch');
    this.pool = config.opponent?.pool ?? (opponent.type === 'neural' ? 'selfplay' : opponent.type);
    this.actions = new Set();
    this.side = snapshot?.key.side ?? 0;
    this.maskOppChar = config.maskOppChar === true && envDim >= ENV_DIM_V2 + OPP_CHAR_COUNT;
    this.snapshot = snapshot?.key;
    if (snapshot) {
      this.state = snapshot.state;
      if (config.comboPool) this.combo = createComboDrill(this.state, this.side, config);
      if (config.specialistPool) this.specialist = specialistDrill(this.state,this.side,this.snapshot.category,config);
      this.maxFrames = this.specialist ? config.specialistHorizon ?? 150 : this.combo ? config.comboHorizon ?? 200 : config.snapshotHorizon ?? 180;
      if (!Number.isInteger(this.maxFrames) || this.maxFrames < 1 || this.maxFrames > 65535) throw Error('Invalid snapshot horizon');
    } else {
      const deckRng = v3 || generic ? episodeRng(seed, 'decks') : undefined;
      const decks = trainingDecks(data, v4 ? MACRO_V3_ENV_DIM : envDim, opponent, config, deckRng, p1Char);
      if (v4 && opponent.type === 'neural' && !opponent.humanBC && this.char !== 5 && config.p2DeckId === undefined) {
        decks[1] = mainstreamDeck(data, this.char, Math.floor(deckRng() * 3));
      }
      if (v3 || generic) this.decks = decks;
      this.state = startYoumuDeckMatch(data, seed, advanceOptions, this.char, decks,p1Char);
    }
    this.initialHp = this.state.players.map(p => p.hp);
    this.roundStart = 0;
    this.damage = [0, 0];
    this.roundWins = [0, 0];
    if (config.pressureReward || Object.keys(pressureDefaults).length || snapshot || opponent.type === 'defense-sparring') {
      this.shaping = pressureReward(this.side, {...pressureDefaults, ...config.pressureReward}, data);
    }
    this.liveOptions = this.shaping ? {...advanceOptions, stats:this.shaping} : advanceOptions;
    const crush = Number(config.selfCrushPenalty ?? flags['self-crush-penalty'] ?? 0);
    const flight = Number(config.lowSpiritFlightPenalty ?? flags['low-spirit-flight-penalty'] ?? 0);
    if (crush !== 0 || flight !== 0) this.spiritCost = spiritPenalty(this.side, crush, flight);
    if (this.specialist || this.spiritCost || opponent.event) this.liveOptions = {...advanceOptions, stats:{event:e=>{
      this.shaping?.event(e);
      this.specialist?.event(e);
      this.spiritCost?.event(e);
      opponent.event?.(e);
    }}};
    this.clock = v3 && createCancelClock();
    this.executor = createMacroExecutor({ side:this.side, holdCadence: 4, data, actionable: true, v3, v4, exactHold:v3, myonDeliveryGate, advanceOptions });
    this.maskOptions = { data, charId:p1Char, actionable: true, v3, v4, exactHold:v3, myonDeliveryGate, advanceOptions,
      macroMask: macros.subarray(index * MACRO_COUNT, (index + 1) * MACRO_COUNT),
      delayMask: delays.subarray(index * MACRO_COUNT, (index + 1) * MACRO_COUNT) };
    this.frames = 0;
    this.macroSteps = 0;
    this.episodeReward = 0;
    this.done = false;
    if (this.clock) this.maskOptions.cancelContactAge = this.clock(this.state,this.side);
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

  ready() {
    if (!this.executor.needsDecision(this.state)) return false;
    this.masks = extractMacroMasks(this.state, this.side, this.maskOptions);
    if (!this.masks.legalMacroCount) throw new Error('Empty macro mask');
    return hasMacroDecision(this.state, this.side, this.masks);
  }

  tick() {
    const state = this.state;
    const word = this.executor.nextWord(state);
    const other = this.opponent.word(state, this.frames - this.roundStart);
    this.state = advance(state, this.side ? other : word, this.side ? word : other, data, this.liveOptions);
    if (this.clock) this.maskOptions.cancelContactAge = this.clock(this.state,this.side);
    this.frames++;
    const p1 = this.state.players[this.side], p2 = this.state.players[1-this.side];
    let reward = ((state.players[1-this.side].hp - p2.hp) - this.dmgTakenWeight * (state.players[this.side].hp - p1.hp)) / 1000;
    const roundEnd = this.state.matchState !== fighting || this.snapshot &&
      (this.state.currentRound !== this.snapshot.round || p1.hp <= 0 || p2.hp <= 0);
    if (this.shaping) {
      this.shaping.frame(state, this.state, roundEnd);
      reward += this.shaping.take();
    }
    if (this.spiritCost) reward -= this.spiritCost.take(state.players[this.side], state.players[1-this.side]);
    if (this.combo) reward += this.combo.tick(this.state, roundEnd);
    if (this.specialist) reward += this.specialist.tick(state,this.state);
    let matchEnd = roundEnd;
    if (roundEnd && this.opponent.humanBC) {
      if (p1.hp !== p2.hp) this.roundWins[Number(p2.hp > p1.hp)]++;
      for (let i = 0; i < 1800 && this.state.matchState !== fighting && !matchFinished(this.state); i++)
        this.state = advance(this.state, 0, 0, data, advanceOptions);
      matchEnd = matchFinished(this.state);
      if (!matchEnd) {
        if (this.state.matchState !== fighting) throw Error('Human BC match round transition stalled');
        this.damage[0] += this.initialHp[1] - p2.hp;
        this.damage[1] += this.initialHp[0] - p1.hp;
        this.initialHp = this.state.players.map(p => p.hp);
        this.roundStart = this.frames;
        this.opponent.resetRound(this.state.currentRound);
        this.executor = createMacroExecutor({...this.maskOptions, side:this.side, holdCadence:4});
        if (v3) {
          this.clock = createCancelClock();
          this.maskOptions.cancelContactAge = this.clock(this.state,this.side);
        }
      }
    }
    this.done = matchEnd || this.combo?.done || this.frames >= this.maxFrames;
    if (this.opponent.humanBC) {
      if (this.done) {
        this.matchOutcome = Math.sign(this.roundWins[0] - this.roundWins[1]) || Math.sign(p1.hp - p2.hp);
        reward += this.winBonus * this.matchOutcome;
      }
    } else if (roundEnd || this.done && !this.snapshot) reward += this.winBonus * Math.sign(p1.hp - p2.hp);
    this.episodeReward += reward;
    return reward;
  }

  observe() {
    const i = this.index;
    own.set(extractSelfFeaturesV2(this.state, this.side), i * SELF_DIM);
    own.set(extractMacroExtraFeatures(this.state, this.side, this.maskOptions), i * SELF_DIM + SELF_DIM_V2);
    env.set(macroEnvFeatures(this.state, this.side, envDim, data), i * envDim);
    if (this.maskOppChar) env.fill(0, i * envDim + ENV_DIM_V2, i * envDim + ENV_DIM_V2 + OPP_CHAR_COUNT);
    if (v4) {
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
    if (macro >= MACRO_COUNT || bucket >= DELAY_BUCKETS.length ||
        !this.masks.macroMask[macro] || !(this.masks.delayMask[macro] & (1 << bucket))) {
      throw new Error(`Masked macro ${macro}/${bucket} in environment ${this.index}`);
    }
    if (!this.forcedStart) this.executor.startMacro(this.state, macro, DELAY_BUCKETS[bucket]);
    this.forcedStart = false;
    this.macroSteps++;
    this.actions.add(macro);
    let reward = 0, discount = 1, dt = 0;
    do {
      reward += discount * this.tick();
      discount *= this.gamma;
      dt++;
    } while (!this.done && !this.ready());
    rewards[this.index] = reward;
    durations[this.index] = dt;
    this.observe();
    if (!this.done) return null;
    const p1Hp = this.state.players[this.side].hp, p2Hp = this.state.players[1-this.side].hp;
    const dmgDealt = this.damage[0] + this.initialHp[1-this.side] - p2Hp, dmgTaken = this.damage[1] + this.initialHp[this.side] - p1Hp;
    const outcome = this.snapshot && this.state.matchState === fighting && p1Hp && p2Hp
      ? matchWinner(dmgDealt,dmgTaken,this.opponent.type) : matchWinner(p1Hp,p2Hp,this.opponent.type);
    let winner = outcome;
    if (this.opponent.humanBC) winner = matchWinner(this.matchOutcome,0,'neural');
    if (outcome === 'lua_p2' && this.combo) winner = 'dummy_p2';
    if (outcome === 'lua_p2' && (this.specialist || this.opponent.type === 'defense-sparring')) winner = 'sparring_p2';
    return { envIndex: this.index, p1Hp, p2Hp, dmgDealt, dmgTaken, snapshot:this.snapshot, decks:this.decks,
      ...this.combo?.stats,
      ...this.specialist?.stats,
      ...(this.opponent.humanBC ? {roundWins:this.roundWins} : {}),
      pressureEvents:this.shaping?.totals, luaWarnings:this.opponent.driver?.warningCount ?? 0,
      frames: this.frames, macroSteps: this.macroSteps, reward: this.episodeReward, ...(generic?{p1Char}:{}),
      winner, opponentType: this.opponent.type,
      oppCharId: this.char, pool: this.pool, actions: [...this.actions], opponentName: this.opponent.name, difficulty: this.opponent.difficulty };
  }
}

async function writeResponse(jsMs = 0, episodes = []) {
  const metadata = episodes.length ? Buffer.from(JSON.stringify(episodes)) : null;
  response.writeDoubleLE(jsMs, 0);
  response.writeUInt32LE(metadata?.length ?? 0, 8);
  let payload = metadata ? Buffer.concat([response, metadata]) : response;
  if (envDim !== 71) payload = Buffer.concat([Buffer.from(v4 ? 'MCV4' : v3 ? 'MCV3' : 'MCV2'), payload]);
  await new Promise((resolveWrite, reject) => process.stdout.write(payload, err => err ? reject(err) : resolveWrite()));
}

const sampleEpisode = createEpisodeSampler(envDim === 71, generic || v4);
async function reset({ envIndices, configs }) {
  if (!Array.isArray(envIndices) || envIndices.length !== configs?.length) throw new Error('Invalid reset batch');
  for (const [i, index] of envIndices.entries()) {
    if (!Number.isInteger(index) || index < 0 || index >= size) throw new Error('Invalid reset index');
    let config = configs[i];
    // Trainer reset packets already carry a mutually exclusive pool choice.
    // Standalone workers can also sample specialist resets via launch flags.
    if (!config.snapshotPool && !config.comboPool && !config.specialistPool && specialistRatio &&
        episodeRng(config.seed,'specialist-reset')()<specialistRatio) {
      config={...config,specialistPool:flags['specialist-pool']};
    }
    if (config.specialistPool) config={...specialistDefaults,...config};
    if (humanProb && !config.snapshotPool && !config.comboPool && !config.specialistPool) {
      const rng = episodeRng(config.seed,'human-opponent');
      if (rng() < humanProb) {
        const allowed = config.oppChars ?? (envDim === 71 ? [5] : null);
        const candidates = humanModels.filter(m => (!allowed || allowed.includes(m.oppCharId)) &&
          (config.oppCharId === undefined || config.oppCharId === m.oppCharId));
        if (!candidates.length) throw Error('No eligible human BC opponent');
        config = {...config, opponent:candidates[Math.floor(rng() * candidates.length)]};
      }
    }
    if (v4 && config.opponent?.type === 'neural' && config.oppCharId === undefined && config.opponent.oppCharId === undefined) {
      const policy = await opponentPolicy(config.opponent.modelPath);
      config = {...config, opponent:{...config.opponent, oppCharId:policy.charId}};
    }
    const {opponent, snapshot} = await sampleEpisode(config);
    const driver = await createOpponent(opponent, config.seed, 1-(snapshot?.key.side ?? 0));
    environments[index] = new Environment({...config, opponent}, driver, index, snapshot);
  }
}

let pending = Buffer.alloc(0);
for await (const chunk of process.stdin) {
  pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
  while (pending.length) {
    const opcode = pending[0];
    if (opcode === 3) { process.stdin.destroy(); process.exit(0); }
    if (opcode === 1) {
      if (pending.length < 5) break;
      const end = 5 + pending.readUInt32LE(1);
      if (pending.length < end) break;
      await reset(JSON.parse(pending.toString('utf8', 5, end)));
      pending = pending.subarray(end);
      await writeResponse();
    } else if (opcode === 2) {
      const end = 1 + size * 2;
      if (pending.length < end) break;
      if (environments.includes(null)) throw new Error('Reset all macro environments before stepping');
      const start = performance.now(), episodes = [];
      for (const [i, environment] of environments.entries()) {
        const episode = environment.step(pending[1 + i * 2], pending[2 + i * 2]);
        if (episode) episodes.push(episode);
      }
      pending = pending.subarray(end);
      await writeResponse(performance.now() - start, episodes);
    } else throw new Error(`Unknown macro environment opcode ${opcode}`);
  }
}
if (pending.length) throw new Error('Incomplete macro environment request');
