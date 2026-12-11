// 链路 3｜将策略对战写成 v210 .rep。simulate 记录双方输入，可选逐帧指纹用于编码后的重放校验。
import { copyFile, mkdir, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { spiritObserver } from './spirit-economy.mjs';
import { auditStep, newAudit } from '../analysis/combat-audit.mjs';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import {
  Bb as matchFinished,
  Ha as fighting,
  Ma as initializeReplay,
  Pa as fingerprint,
} from '../battle/game-rules.mjs';
import { loadGodDriver, godOpponent } from '../battle/god-ai.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import { createAgent, loadModel, makeRng } from './policy-runtime.mjs';

import { evaluationDecks } from './youmu-decks.mjs';
import { parseReplayBinary } from './export-dataset.mjs';

const CHARACTER_ID = 5;
const STAGE_ID = 14;
const MUSIC_ID = 43;
const MAX_TOTAL_FRAMES = 25_000;
const POST_ROUND_FRAMES = 180;
const GAME_REPLAYS = '【完整包】非想天则整合包2026-10-18/th123/replay';
function parseArgs(argv) {
  const args = {
    model: 'output/ml-models/youmu_ppo_gru_v3.json',
    opponent: 'lua',
    scriptId: undefined,
    difficulty: 'normal',
    seed: 1,
    temp: 0.4,
    btnTemp: 0.7,
    delayTemp: undefined,
    oppTemp: 0.4,
    oppBtnTemp: 0.7,
    actionRepeat: undefined,
    maxFrames: 3600,
    matchFrameLimit: undefined,
    mode: 'single-round',
    deck: 'auto',
    p1Deck: undefined,
    p2Deck: undefined,
    out: undefined,
    outDir: 'output/replays',
    copyToGame: undefined,
    verify: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const option = argv[i];
    if (option === '--verify') {
      args.verify = true;
      continue;
    }
    if (option === '--copy-to-game' || option === '--no-copy-to-game') {
      args.copyToGame = option === '--copy-to-game';
      continue;
    }
    const key =
      option === '--p2-model'
        ? 'opponent'
        : option.slice(2).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
    if (
      !option.startsWith('--') ||
      key === 'copyToGame' ||
      key === 'verify' ||
      !Object.hasOwn(args, key)
    ) {
      throw new Error(`Unknown option: ${option}`);
    }
    const value = argv[++i];
    if (!value || value.startsWith('--')) throw new Error(`${option} requires a value`);
    args[key] = value;
  }
  for (const [key, option] of [
    ['seed', '--seed'],
    ['maxFrames', '--max-frames'],
    ['matchFrameLimit', '--match-frame-limit'],
    ['actionRepeat', '--action-repeat'],
  ]) {
    if (args[key] === undefined) continue;
    args[key] = Number(args[key]);
    if (!Number.isSafeInteger(args[key]) || (key !== 'seed' && args[key] < 1)) {
      throw new Error(`${option} must be ${key === 'seed' ? 'an integer' : 'a positive integer'}`);
    }
  }
  for (const [key, option] of [
    ['temp', '--temp'],
    ['btnTemp', '--btn-temp'],
    ['delayTemp', '--delay-temp'],
    ['oppTemp', '--opp-temp'],
    ['oppBtnTemp', '--opp-btn-temp'],
  ]) {
    if (args[key] === undefined) continue;
    args[key] = Number(args[key]);
    const minimum = key === 'btnTemp' || key === 'oppBtnTemp' ? Number.MIN_VALUE : 0;
    if (!Number.isFinite(args[key]) || args[key] < minimum) {
      throw new Error(`Invalid ${option}: ${args[key]}`);
    }
  }
  for (const [key, choices] of Object.entries({
    difficulty: ['normal', 'hard', 'super', 'human', 'easy'],
    mode: ['single-round', 'full-match'],
    deck: ['auto', 'empty', 'default'],
  })) {
    if (!choices.includes(args[key]))
      throw new Error(`--${key} must be one of ${choices.join(', ')}`);
  }
  return args;
}

export function playerMetadata(deck, side, id = CHARACTER_ID) {
  return { character: { id }, palette: side, deck, side, trailingZero: 1, unknown: 1 };
}

export function encodeReplay(replay, inputPairs, finalFrame) {
  const { player1, player2, postPlayer, stageId, musicId, randomSeed } = replay;
  // 每个输入步写 P1、P2 各一个字，末尾另存最终帧号的低 16 位，所以字数为奇数。
  const wordCount = inputPairs.length * 2 + 1;
  const buffer = Buffer.alloc(
    14 + 18 + 2 * (player1.deck.length + player2.deck.length) + 11 + wordCount * 2,
  );
  let offset = 0;
  const u8 = (value) => {
    offset = buffer.writeUInt8(value, offset);
  };
  const u16 = (value) => {
    offset = buffer.writeUInt16LE(value, offset);
  };
  const u32 = (value) => {
    offset = buffer.writeUInt32LE(value, offset);
  };
  const now = new Date();

  u32(210);
  u16(0);
  u8(now.getMonth() + 1);
  u8(now.getDate());
  u8(5); // Replay mode.
  u8(0);
  u32(0x00030100); // Separator bytes: 00 01 03 00.
  for (const player of [player1, player2]) {
    u8(player.character.id);
    u8(player.palette);
    u32(player.deck.length);
    for (const card of player.deck) u16(card);
    u8(player.side);
    u8(player.trailingZero);
    u8(player.unknown);
  }
  u8(postPlayer);
  u8(stageId);
  u8(musicId);
  u32(randomSeed);
  u32(wordCount);
  for (const [p1Word, p2Word] of inputPairs) {
    u16(p1Word);
    u16(p2Word);
  }
  u16(finalFrame & 0xffff);
  return buffer;
}

export async function simulate(args, replay, data, policy, opponentPolicy) {
  const frameLimit = args.matchFrameLimit ?? MAX_TOTAL_FRAMES;
  let state = initializeReplay(replay, data, {});
  const inputPairs = [];
  const rounds = [];
  const hashes = args.verify ? [fingerprint(state, true)] : null;
  const fullMatch = args.mode === 'full-match';
  const economy = args.combatStats && spiritObserver([0]);
  const p2Economy = args.combatStats && spiritObserver([1]);
  const guardContacts = [0, 0];
  const activity = { movementFrames: 0, blocks: 0, shotStarts: 0, meleeStarts: 0, hits: 0 };
  const macroCounts = Array(policy.macroRuntime?.MACRO_COUNT ?? 0).fill(0);
  const combatAudit = args.audit && newAudit();
  let attackCards = 0;
  let opponentDriver;
  const options =
    economy || args.onEvent || args.decorateOpponent
      ? {
          stats: {
            event(e) {
              args.onEvent?.(e, state);
              opponentDriver?.event?.(e);
              if (!economy) return;
              economy.event(e);
              p2Economy.event(e);
              if (e.kind === 'blockedContact') guardContacts[e.side]++;
              if (e.side === 1 && e.kind === 'blockedContact') activity.blocks++;
              if (e.side === 1 && e.kind === 'hit') activity.hits++;
            },
          },
        }
      : {};
  if (args.ownedPlayback && args.onFrame)
    throw Error('Owned playback requires exclusive state access');
  const advanceOwned = args.ownedPlayback ? replayStepper(state, data, options.stats) : null;
  // Lua includes the BGM ID in its RNG. Empty single rounds reproduce eval-bot's
  // default music ID while replay metadata still selects the playback track.
  const useEvalMusic =
    !fullMatch && replay.player1.deck.length === 0 && replay.player2.deck.length === 0;
  let stop = 'safety-cap';

  function step(p1Word = 0, p2Word = 0, observation) {
    const inputIndex = state.inputIndex;
    const wasFighting = state.matchState === fighting;
    // Agents keep the previous observation to detect action and hitstop changes.
    // Copy its player fields before stepping the owned engine state.
    if (observation)
      observation.players = state.players.map((p) => ({
        ...p,
        mem: p.mem.slice(),
        hand: { ...p.hand, cards: p.hand.cards.map((c) => ({ ...c })), used: p.hand.used.slice() },
        inputData: { ...p.inputData, keyInput: { ...p.inputData.keyInput } },
      }));
    const before = observation?.players ?? state.players;
    if (economy) {
      economy.before(state);
      p2Economy.before(state);
    }
    const next = advanceOwned
      ? advanceOwned(p1Word, p2Word)
      : advance(state, p1Word, p2Word, data, options);
    if (economy) {
      economy.after(next);
      p2Economy.after(next);
      if (wasFighting) {
        if (combatAudit) auditStep(combatAudit, before[0], next.players[0]);
        const prev = before[1],
          p2 = next.players[1],
          id = p2.actionId;
        if (
          (id < 50 || (id >= 200 && id <= 215)) &&
          (prev.positionX !== p2.positionX || prev.positionY !== p2.positionY)
        )
          activity.movementFrames++;
        if (prev.actionId !== id && id >= 400 && id < 500) activity.shotStarts++;
        if (prev.actionId !== id && id >= 300 && id < 400) activity.meleeStarts++;
      }
    }
    // 引擎帧和输入步分别计数：只有输入索引前进时才把这一对按键写入录像。
    if (next.inputIndex > inputIndex) inputPairs.push([p1Word & 0xffff, p2Word & 0xffff]);
    args.onFrame?.(state, next);
    state = next;
    if (hashes) hashes.push(fingerprint(state, true));
  }

  for (let i = 0; i < 900 && state.matchState !== fighting; i++) step();
  if (state.matchState !== fighting) throw new Error('Match did not reach the fighting phase');

  while (state.frame < frameLimit && !matchFinished(state)) {
    const seed = args.seed + rounds.length * 1000;
    const basePlayer = createAgent(policy, {
      side: 0,
      rng: makeRng(seed * 9973),
      actionRepeat: args.actionRepeat ?? (policy.arch === 'gru_macro' ? 1 : policy.actionRepeat),
      temp: args.temp,
      btnTemp: args.btnTemp,
      delayTemp: args.delayTemp,
      data,
      onMacro: args.onMacro,
    });
    const p1 = args.decoratePlayer?.(basePlayer, seed) ?? basePlayer;
    const baseOpponent = opponentPolicy
      ? createAgent(opponentPolicy, {
          side: 1,
          rng: makeRng(seed * 1315423911),
          temp: args.oppTemp,
          btnTemp: args.oppBtnTemp,
          data,
          onMacro: args.onMacro,
        })
      : args.scriptId
        ? await loadGodDriver(data, args.scriptId, { seed, side: 1 })
        : await loadYoumuDriver(data, { seed, difficulty: args.difficulty, side: 1 });
    opponentDriver = args.decorateOpponent?.(baseOpponent, seed);
    const p2 = opponentDriver ?? baseOpponent;

    let frames = 0;
    while (state.matchState === fighting && frames < args.maxFrames && state.frame < frameLimit) {
      const observation = advanceOwned ? { ...state } : state;
      const p1Word = p1.word(observation, frames);
      const p2Word = opponentPolicy
        ? p2.word(observation, frames)
        : p2.word(useEvalMusic ? { ...observation, musicId: 0 } : observation);
      step(p1Word, p2Word, advanceOwned ? observation : undefined);
      frames++;
    }
    const [p1Hp, p2Hp] = state.players.map((player) => player.hp);
    const ko = state.matchState !== fighting;
    if (economy && p1.macroCounts) {
      p1.macroCounts.forEach((n, i) => {
        macroCounts[i] += n;
      });
      attackCards += p1.attackCardChoices;
    }
    if (baseOpponent.errors?.length) throw new Error(baseOpponent.errors.join('\n'));
    rounds.push({ frames, p1Hp, p2Hp, ko, score: state.players.map((player) => player.score) });
    if (!ko) {
      if (frames === args.maxFrames) stop = 'round-frame-limit';
      break;
    }
    if (!fullMatch) {
      for (let i = 0; i < POST_ROUND_FRAMES && state.frame < frameLimit; i++) step();
      stop = 'single-round-ko';
      break;
    }
    while (state.matchState !== fighting && !matchFinished(state) && state.frame < frameLimit)
      step();
    if (matchFinished(state)) stop = 'match-complete';
  }
  return {
    inputPairs,
    finalFrame: state.frame,
    rounds,
    stop,
    hashes,
    ...(combatAudit ? { combatAudit } : {}),
    ...(economy
      ? {
          activity,
          macroCounts,
          attackCards,
          guardContacts,
          p2Spirit: p2Economy.counts,
          ...economy.counts,
        }
      : {}),
  };
}

function verifyReplay(bytes, data, hashes, finalFrame) {
  const replay = parseReplayBinary(bytes);
  let state = initializeReplay(replay, data, {});
  for (let i = 0; i < hashes.length; i++) {
    const actual = fingerprint(state, true),
      expected = hashes[i];
    if (actual !== expected) throw new Error(`Replay diverges at frame ${state.frame}`);
    if (i + 1 < hashes.length) {
      const index = state.inputIndex;
      state = advance(
        state,
        replay.player1.inputWords[index] ?? 0,
        replay.player2.inputWords[index] ?? 0,
        data,
        {},
      );
    }
  }
  if (state.frame !== finalFrame || state.inputIndex !== replay.frameCount)
    throw new Error('Replay frame count mismatch');
  return { verifiedFrames: hashes.length, finalFingerprint: hashes.at(-1) };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const script = args.scriptId ? godOpponent(args.scriptId) : null;
  if (script && args.opponent !== 'lua') throw new Error('--script-id requires a Lua opponent');
  const [policy, opponentPolicy] = await Promise.all([
    loadModel(args.model),
    args.opponent === 'lua' ? null : loadModel(args.opponent),
  ]);
  const p1Char = policy.charId ?? 5;
  const oppChar = opponentPolicy?.charId ?? script?.charId ?? 5;
  const data = await loadMatchData(p1Char, oppChar);
  const decks = evaluationDecks(data, policy, args, script, opponentPolicy);
  const useDefaultDecks = decks[0].length > 0;
  const replay = {
    player1: playerMetadata(decks[0], 0, p1Char),
    player2: playerMetadata(decks[1], 1, oppChar),
    postPlayer: 1,
    stageId: STAGE_ID,
    musicId: MUSIC_ID,
    randomSeed: args.seed >>> 0,
  };
  const { inputPairs, finalFrame, rounds, stop, hashes } = await simulate(
    args,
    replay,
    data,
    policy,
    opponentPolicy,
  );
  if (policy.arch === 'gru_macro' && args.mode === 'full-match' && stop !== 'match-complete') {
    throw new Error(`Macro BO3 did not finish (${stop}, seed ${args.seed})`);
  }
  const modelName = basename(args.model, extname(args.model));
  const opponentName = script?.id ?? basename(args.opponent, extname(args.opponent));
  const filename = `${modelName}_vs_${opponentName}_seed${args.seed}_${args.mode}_${useDefaultDecks ? 'deck20' : 'empty'}.rep`;
  const out = resolve(args.out ?? resolve(args.outDir, filename));
  await mkdir(dirname(out), { recursive: true });
  const bytes = encodeReplay(replay, inputPairs, finalFrame);
  const verified = hashes ? verifyReplay(bytes, data, hashes, finalFrame) : null;
  await writeFile(out, bytes);

  const gameRoot = resolve(GAME_REPLAYS);
  const gameExists = (await stat(gameRoot, { throwIfNoEntry: false }))?.isDirectory();
  let gameCopy = null;
  if (args.copyToGame ?? gameExists) {
    if (!gameExists) throw new Error(`Game replay directory not found: ${gameRoot}`);
    gameCopy = resolve(gameRoot, '【AI对战Rep】', basename(out));
    await mkdir(dirname(gameCopy), { recursive: true });
    if (gameCopy !== out) await copyFile(out, gameCopy);
  }
  console.log(
    JSON.stringify({
      out,
      gameCopy,
      seed: args.seed,
      mode: args.mode,
      ...(policy.v3
        ? { macroSchema: policy.macroSchema, myonDeliveryGate: policy.myonDeliveryGate }
        : {}),
      deckSizes: decks.map((deck) => deck.length),
      stop,
      rounds,
      finalFrame,
      inputPairs: inputPairs.length,
      ...verified,
    }),
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
