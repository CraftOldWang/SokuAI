// 链路 4 旧版单环境逐帧 worker。标准输入每行接收一条 JSON 指令，reset 开局、step 推进并回传观测与奖励、close 退出。
// 宏决策环境使用 rl-env-worker-macro.mjs。
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Ha as fighting } from '../battle/game-rules.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import {
  ENV_DIM,
  SELF_DIM,
  decodeEgoAction,
  extractActionIds,
  extractEnvFeatures,
  extractSelfFeatures,
  toEgoWord,
} from './features.mjs';
import { createAgent, loadModel, makeRng, matchWinner } from './policy-runtime.mjs';

const p1Char = Number(process.argv[2] ?? 5),
  p2Char = Number(process.argv[3] ?? 5);
const data = await loadMatchData(p1Char, p2Char);
const policyCache = new Map();
const maxCachedPolicies = 16;
let state;
let opponent;
let frames;
let maxFrames;
let delay;
let offsets;
let maskPrevInput;
let singleFrame;
let actionRepeat;
let dmgTakenWeight;
let winBonus;
let prevEgoWord;
let selfHist;
let envHist;
let selfActHist;
let oppActHist;

function recordObservation() {
  selfHist.push(extractSelfFeatures(state, 0, prevEgoWord));
  envHist.push(extractEnvFeatures(state, 0));
  const [selfAct, oppAct] = extractActionIds(state, 0);
  selfActHist.push(selfAct);
  oppActHist.push(oppAct);
}

function observation() {
  const t = selfHist.length - 1;
  if (singleFrame) {
    const envIndex = Math.max(0, t - delay);
    return {
      self: Array.from(selfHist[t], (v, i) =>
        maskPrevInput && i >= 19 && i < 29 ? 0 : roundFeature(v),
      ),
      env: Array.from(envHist[envIndex], roundFeature),
      selfAct: selfActHist[t],
      oppAct: oppActHist[envIndex],
    };
  }
  const selfStack = [];
  const envStack = [];
  const selfActStack = [];
  const oppActStack = [];
  for (const offset of offsets) {
    const selfIndex = Math.max(0, t - offset);
    const envIndex = Math.max(0, t - delay - offset);
    const self = selfHist[selfIndex];
    const env = envHist[envIndex];
    for (let i = 0; i < SELF_DIM; i++) {
      selfStack.push(maskPrevInput && i >= 19 ? 0 : roundFeature(self[i]));
    }
    for (let i = 0; i < ENV_DIM; i++) {
      envStack.push(roundFeature(env[i]));
    }
    selfActStack.push(selfActHist[selfIndex]);
    oppActStack.push(oppActHist[envIndex]);
  }
  return { selfStack, envStack, selfActStack, oppActStack };
}

function roundFeature(value) {
  return Math.round(value * 1e5) / 1e5;
}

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

async function reset(command) {
  const { seed } = command;
  ({
    maxFrames,
    delay,
    offsets,
    maskPrevInput,
    actionRepeat = 1,
    dmgTakenWeight = 1.2,
    winBonus = 5.0,
  } = command);
  ({ singleFrame = false } = command);
  if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
    throw new Error('actionRepeat must be a positive integer');
  }
  state = startMatch(data, p1Char, seed, 14, p2Char);
  opponent = await createOpponent(command.opponent, seed);
  frames = 0;
  prevEgoWord = 0;
  selfHist = [];
  envHist = [];
  selfActHist = [];
  oppActHist = [];
  recordObservation();
  return observation();
}

function step({ dir9, buttons6 }) {
  let reward = 0;
  let done = false;
  for (let subFrame = 0; subFrame < actionRepeat; subFrame++) {
    const { direction, hp: prevP1Hp } = state.players[0];
    const prevP2Hp = state.players[1].hp;
    const p1Word = decodeEgoAction(dir9, buttons6, direction);
    const p2Word = opponent.word(state, frames);
    prevEgoWord = toEgoWord(p1Word, direction);
    state = advance(state, p1Word, p2Word, data, {});
    frames += 1;
    recordObservation();

    const p1Hp = state.players[0].hp;
    const p2Hp = state.players[1].hp;
    reward += (prevP2Hp - p2Hp - dmgTakenWeight * (prevP1Hp - p1Hp)) / 1000;
    if (state.matchState !== fighting || frames >= maxFrames) {
      done = true;
      reward += winBonus * Math.sign(p1Hp - p2Hp);
      break;
    }
  }
  const p1Hp = state.players[0].hp;
  const p2Hp = state.players[1].hp;
  return {
    ...observation(),
    reward,
    done,
    info: {
      p1Hp,
      p2Hp,
      frames,
      dmgDealt: 10000 - p2Hp,
      dmgTaken: 10000 - p1Hp,
      winner: matchWinner(p1Hp, p2Hp, opponent.type),
      ...(done ? { opponentType: opponent.type, opponentName: opponent.name } : {}),
    },
  };
}

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  if (!line.trim()) continue;
  const command = JSON.parse(line);
  if (command.cmd === 'close') {
    process.stdin.destroy();
    break;
  }

  let response;
  switch (command.cmd) {
    case 'reset':
      response = await reset(command);
      break;
    case 'step':
      if (!state) throw new Error('Reset the environment before stepping');
      response = step(command);
      break;
    default:
      throw new Error(`Unknown environment command: ${command.cmd}`);
  }
  process.stdout.write(JSON.stringify(response) + '\n');
}
