// 链路 4 旧版批量逐帧 worker。小端二进制协议用 1 重置、2 批量推进、3 关闭；每个环境在步进包中占两个动作字节。
// 宏训练另由 rl-env-worker-macro.mjs 处理宏与延迟桶。
import { endianness } from 'node:os';
import { resolve } from 'node:path';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Ha as fighting } from '../battle/game-rules.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import {
  ENV_DIM as ENV_DIM_V1,
  ENV_DIM_V2,
  SELF_DIM as SELF_DIM_V1,
  SELF_DIM_V2,
  decodeEgoAction,
  extractActionIds,
  extractActionMaskV2,
  extractEnvFeatures,
  extractEnvFeaturesV2,
  extractSelfFeatures,
  extractSelfFeaturesV2,
  toEgoWord,
} from './features.mjs';
import { createAgent, loadModel, makeRng, matchWinner } from './policy-runtime.mjs';
import { mainstreamDeck, startYoumuDeckMatch } from './youmu-decks.mjs';

const envsPerWorker = Number(process.argv[2] ?? 4);
if (!Number.isSafeInteger(envsPerWorker) || envsPerWorker < 1) {
  throw new Error('envsPerWorker must be a positive integer');
}
const featureVersion = Number(process.argv[3] ?? 1);
if (featureVersion !== 1 && featureVersion !== 2) throw new Error('Unsupported feature version');
const scheme1 = featureVersion === 2;
const SELF_DIM = scheme1 ? SELF_DIM_V2 : SELF_DIM_V1;
const ENV_DIM = scheme1 ? ENV_DIM_V2 : ENV_DIM_V1;
if (
  process.argv[4] != null &&
  (Number(process.argv[4]) !== SELF_DIM || Number(process.argv[5]) !== ENV_DIM)
) {
  throw new Error(
    `Checkpoint does not match v${featureVersion} worker dimensions (${SELF_DIM}, ${ENV_DIM})`,
  );
}

const p1Char = Number(process.argv[6] ?? 5),
  p2Char = Number(process.argv[7] ?? 5);
const data = await loadMatchData(p1Char, p2Char);
const policyCache = new Map();
const maxCachedPolicies = 16;
const envs = Array(envsPerWorker).fill(null);

// Each field occupies one contiguous block, in environment index order.
const headerSize = 12;
const wordBodyEnd = headerSize + envsPerWorker * (SELF_DIM + ENV_DIM + 3) * 4;
const response = Buffer.alloc(wordBodyEnd + envsPerWorker * (scheme1 ? 2 : 1));
let offset = headerSize;
function responseView(Type, length) {
  const view = new Type(response.buffer, response.byteOffset + offset, length);
  offset += view.byteLength;
  return view;
}
const selfFeatures = responseView(Float32Array, envsPerWorker * SELF_DIM);
const envFeatures = responseView(Float32Array, envsPerWorker * ENV_DIM);
const selfActions = responseView(Int32Array, envsPerWorker);
const oppActions = responseView(Int32Array, envsPerWorker);
const rewards = responseView(Float32Array, envsPerWorker);
const dones = responseView(Uint8Array, envsPerWorker);
const buttonMasks = scheme1 ? responseView(Uint8Array, envsPerWorker) : null;
const littleEndian = endianness() === 'LE';

async function createOpponent(config, seed) {
  const type = config?.type ?? 'lua';
  if (type === 'lua') {
    if (p2Char !== 5) throw Error('Youmu Lua requires P2 character 5');
    const difficulty = config?.difficulty ?? 'normal';
    const lua = await loadYoumuDriver(data, { seed, difficulty, side: 1 });
    return { type, name: 'lua', difficulty, word: (state) => lua.word(state) };
  }
  if (type !== 'neural') throw new Error(`Unknown opponent type: ${type}`);

  const path = resolve(config.modelPath);
  const cached = policyCache.get(path);
  const policy = cached ?? (await loadModel(path));
  policyCache.delete(path);
  policyCache.set(path, policy);
  if (policyCache.size > maxCachedPolicies) policyCache.delete(policyCache.keys().next().value);

  const { name = policy.version, temp = 0.6, btnTemp = 0.9, sampleBtns = true } = config;
  if ((policy.charId ?? 5) !== p2Char) throw Error('Opponent model character differs from P2');
  const agent = createAgent(policy, {
    data,
    side: 1,
    rng: makeRng(seed * 1315423911),
    actionRepeat: config.actionRepeat ?? policy.actionRepeat,
    temp,
    btnTemp,
    sampleBtns,
  });
  return { type, name, word: agent.word };
}

class Environment {
  constructor(state, opponent, config) {
    const {
      maxFrames,
      delay,
      maskPrevInput,
      actionRepeat = 1,
      dmgTakenWeight = 1.2,
      winBonus = 5.0,
    } = config;
    if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
      throw new Error('actionRepeat must be a positive integer');
    }
    if (scheme1 && actionRepeat !== 1) throw new Error('V2 requires actionRepeat 1');
    if (!Number.isSafeInteger(delay) || delay < 0)
      throw new Error('delay must be a nonnegative integer');
    Object.assign(this, {
      state,
      opponent,
      maxFrames,
      delay,
      maskPrevInput,
      actionRepeat,
      dmgTakenWeight,
      winBonus,
    });
    this.frames = 0;
    this.prevEgoWord = 0;
    this.writeIdx = 0;
    this.envHist = new Float32Array((delay + 1) * ENV_DIM);
    this.oppActHist = new Int32Array(delay + 1);
    this.recordObservation();
  }

  recordObservation() {
    const [selfAct, oppAct] = extractActionIds(this.state, 0);
    this.selfAct = selfAct;
    const features = scheme1
      ? extractEnvFeaturesV2(this.state, 0)
      : extractEnvFeatures(this.state, 0);
    this.envHist.set(features, this.writeIdx * ENV_DIM);
    this.oppActHist[this.writeIdx] = oppAct;
    this.writeIdx = (this.writeIdx + 1) % this.oppActHist.length;
  }

  writeObservation(envIndex) {
    const cap = this.oppActHist.length;
    const delayed = this.frames >= this.delay ? (this.writeIdx - 1 - this.delay + cap) % cap : 0;
    const selfOffset = envIndex * SELF_DIM;
    const features = scheme1
      ? extractSelfFeaturesV2(this.state, 0)
      : extractSelfFeatures(this.state, 0, this.prevEgoWord);
    selfFeatures.set(features, selfOffset);
    if (!scheme1 && this.maskPrevInput) selfFeatures.fill(0, selfOffset + 19, selfOffset + 29);
    if (scheme1) buttonMasks[envIndex] = extractActionMaskV2(this.state, 0).btnMask;
    envFeatures.set(
      this.envHist.subarray(delayed * ENV_DIM, (delayed + 1) * ENV_DIM),
      envIndex * ENV_DIM,
    );
    selfActions[envIndex] = this.selfAct;
    oppActions[envIndex] = this.oppActHist[delayed];
  }

  step(envIndex, dir9, buttons6) {
    if (scheme1 && buttons6 & ~buttonMasks[envIndex]) {
      throw new Error(`Buttons outside the action mask for environment ${envIndex}`);
    }
    let reward = 0;
    let done = false;
    for (let subFrame = 0; subFrame < this.actionRepeat; subFrame++) {
      const { direction, hp: prevP1Hp } = this.state.players[0];
      const prevP2Hp = this.state.players[1].hp;
      const p1Word = decodeEgoAction(dir9, buttons6, direction);
      const p2Word = this.opponent.word(this.state, this.frames);
      this.prevEgoWord = toEgoWord(p1Word, direction);
      this.state = advance(this.state, p1Word, p2Word, data, {});
      this.frames += 1;
      this.recordObservation();

      const p1Hp = this.state.players[0].hp;
      const p2Hp = this.state.players[1].hp;
      reward += (prevP2Hp - p2Hp - this.dmgTakenWeight * (prevP1Hp - p1Hp)) / 1000;
      if (this.state.matchState !== fighting || this.frames >= this.maxFrames) {
        done = true;
        reward += this.winBonus * Math.sign(p1Hp - p2Hp);
        break;
      }
    }
    this.writeObservation(envIndex);
    rewards[envIndex] = reward;
    dones[envIndex] = Number(done);
    if (!done) return null;

    const [{ hp: p1Hp }, { hp: p2Hp }] = this.state.players;
    return {
      envIndex,
      p1Hp,
      p2Hp,
      frames: this.frames,
      dmgDealt: 10000 - p2Hp,
      dmgTaken: 10000 - p1Hp,
      winner: matchWinner(p1Hp, p2Hp, this.opponent.type),
      opponentType: this.opponent.type,
      opponentName: this.opponent.name,
      difficulty: this.opponent.difficulty,
      characters: this.state.players.map((p) => p.characterId),
    };
  }
}

async function reset({ envIndices, configs }) {
  if (
    !Array.isArray(envIndices) ||
    !Array.isArray(configs) ||
    envIndices.length !== configs.length
  ) {
    throw new Error('Reset requires one config per environment index');
  }
  for (let i = 0; i < envIndices.length; i++) {
    const envIndex = envIndices[i];
    if (!Number.isInteger(envIndex) || envIndex < 0 || envIndex >= envs.length) {
      throw new Error(`Invalid environment index: ${envIndex}`);
    }
    const config = configs[i];
    const rng = makeRng(Math.imul(config.seed, 0x9e3779b1));
    // Legacy mirror invocations omit both character arguments and keep their original decks.
    const decks =
      scheme1 && process.argv[6] !== undefined
        ? [p1Char, p2Char].map((char) => mainstreamDeck(data, char, Math.floor(rng() * 3)))
        : undefined;
    const state = scheme1
      ? startYoumuDeckMatch(data, config.seed, {}, p2Char, decks, p1Char)
      : startMatch(data, p1Char, config.seed, 14, p2Char);
    const opponent = await createOpponent(config.opponent, config.seed);
    const env = new Environment(state, opponent, config);
    envs[envIndex] = env;
    env.writeObservation(envIndex);
    rewards[envIndex] = 0;
    dones[envIndex] = 0;
  }
}

function writeResponse(jsSimMs, episodes = []) {
  const metadata = episodes.length ? Buffer.from(JSON.stringify(episodes)) : null;
  response.writeDoubleLE(jsSimMs, 0);
  response.writeUInt32LE(metadata?.length ?? 0, 8);
  const output = metadata
    ? Buffer.concat([response, metadata])
    : littleEndian
      ? response
      : Buffer.from(response);
  if (!littleEndian) output.subarray(headerSize, wordBodyEnd).swap32();
  // Wait for the pipe to finish with the reusable buffer before modifying it.
  return new Promise((resolve, reject) => {
    process.stdout.write(output, (error) => (error ? reject(error) : resolve()));
  });
}

let pending = Buffer.alloc(0);
for await (const chunk of process.stdin) {
  pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
  while (pending.length) {
    const opcode = pending[0];
    if (opcode === 3) {
      process.stdin.destroy();
      process.exit(0);
    }
    if (opcode === 1) {
      if (pending.length < 5) break;
      const end = 5 + pending.readUInt32LE(1);
      if (pending.length < end) break;
      await reset(JSON.parse(pending.toString('utf8', 5, end)));
      pending = pending.subarray(end);
      await writeResponse(0);
    } else if (opcode === 2) {
      const end = 1 + envs.length * 2;
      if (pending.length < end) break;
      if (envs.includes(null)) throw new Error('Reset all environments before stepping');
      const episodes = [];
      const start = performance.now();
      for (let i = 0; i < envs.length; i++) {
        const episode = envs[i].step(i, pending[1 + i * 2], pending[2 + i * 2]);
        if (episode) episodes.push(episode);
      }
      const jsSimMs = performance.now() - start;
      pending = pending.subarray(end);
      await writeResponse(jsSimMs, episodes);
    } else {
      throw new Error(`Unknown environment opcode: ${opcode}`);
    }
  }
}
if (pending.length) throw new Error('Incomplete environment request');
