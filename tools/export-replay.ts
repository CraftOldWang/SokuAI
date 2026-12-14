/**
 * 【tools/ 回放工具层】将策略对战的双方输入写成 v210 回放文件。
 * 对局模拟提供按键和终帧，导出流程可再重放并核对逐帧指纹。
 */

import type { BattleData } from '../battle/types.ts';
// 链路 3｜将策略对战写成 v210 .rep。simulate 记录双方输入，可选逐帧指纹用于编码后的重放校验。
import { copyFile, mkdir, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { advance, loadMatchData, initializeReplay, fingerprint } from '../battle/engine.ts';
import { godOpponent } from '../agents/lua/god-ai.ts';
import { loadModel } from '../agents/neural/policy.ts';
import { simulate, playerMetadata } from '../ml/eval/match.ts';
export { simulate, playerMetadata };
import { evaluationDecks } from '../ml/eval/decks.ts';
import { parseReplayBinary } from '../ml/datasets/replay-io.ts';

const STAGE_ID = 14;
const MUSIC_ID = 43;
const GAME_REPLAYS = '【完整包】非想天则整合包2026-10-18/th123/replay';
import { parseArgs as parseNodeArgs } from 'node:util';
import type { SimulationOptions } from '../ml/eval/match.ts';

interface ExportOptions extends SimulationOptions {
  model: string;
  opponent: string;
  deck: string;
  out?: string;
  outDir: string;
  copyToGame?: boolean;
  p1Deck?: string;
  p2Deck?: string;
}

function parseArgs(argv: string[]): ExportOptions {
  const string = { type: 'string' } as const;
  const flag = { type: 'boolean' } as const;
  const { values: v } = parseNodeArgs({
    args: argv,
    allowNegative: true,
    options: {
      model: string,
      opponent: string,
      'p2-model': string,
      'script-id': string,
      difficulty: string,
      seed: string,
      temp: string,
      'btn-temp': string,
      'delay-temp': string,
      'opp-temp': string,
      'opp-btn-temp': string,
      'action-repeat': string,
      'max-frames': string,
      'match-frame-limit': string,
      mode: string,
      deck: string,
      'p1-deck': string,
      'p2-deck': string,
      out: string,
      'out-dir': string,
      'copy-to-game': flag,
      verify: flag,
    },
  });
  function integer(
    key: 'seed' | 'action-repeat' | 'max-frames' | 'match-frame-limit',
    fallback: number,
  ) {
    const value = Number(v[key] ?? fallback);
    if (!Number.isSafeInteger(value) || (key !== 'seed' && value < 1))
      throw Error('Invalid --' + key);
    return value;
  }
  function temperature(
    key: 'temp' | 'btn-temp' | 'delay-temp' | 'opp-temp' | 'opp-btn-temp',
    fallback: number,
  ) {
    const value = Number(v[key] ?? fallback);
    if (!Number.isFinite(value) || value < 0 || (key.includes('btn') && value === 0))
      throw Error('Invalid --' + key);
    return value;
  }
  const difficulty = v.difficulty ?? 'normal',
    mode = v.mode ?? 'single-round',
    deck = v.deck ?? 'auto';
  if (
    difficulty !== 'easy' &&
    difficulty !== 'normal' &&
    difficulty !== 'hard' &&
    difficulty !== 'super' &&
    difficulty !== 'human'
  )
    throw Error('Invalid --difficulty');
  if (mode !== 'single-round' && mode !== 'full-match') throw Error('Invalid --mode');
  if (!['empty', 'auto', 'default'].includes(deck)) throw Error('Invalid --deck');
  return {
    model: v.model ?? 'models/youmu_ppo_macro_v5_3_final.json',
    opponent: v['p2-model'] ?? v.opponent ?? 'lua',
    scriptId: v['script-id'],
    difficulty,
    mode,
    deck,
    seed: integer('seed', 1),
    temp: temperature('temp', 0.4),
    btnTemp: temperature('btn-temp', 0.7),
    delayTemp: v['delay-temp'] === undefined ? undefined : temperature('delay-temp', 0),
    oppTemp: temperature('opp-temp', 0.4),
    oppBtnTemp: temperature('opp-btn-temp', 0.7),
    maxFrames: integer('max-frames', 3600),
    actionRepeat: v['action-repeat'] === undefined ? undefined : integer('action-repeat', 1),
    matchFrameLimit:
      v['match-frame-limit'] === undefined ? undefined : integer('match-frame-limit', 1),
    p1Deck: v['p1-deck'],
    p2Deck: v['p2-deck'],
    out: v.out,
    outDir: v['out-dir'] ?? 'showcases',
    copyToGame: v['copy-to-game'],
    verify: v.verify ?? false,
  };
}

/** 按 P1、P2 顺序写每步输入，末尾追加 finalFrame 的低 16 位，返回完整回放字节。 */
export function encodeReplay(
  replay: import('../battle/types.ts').ReplayMetadata & {
    player1: ReturnType<typeof playerMetadata>;
    player2: ReturnType<typeof playerMetadata>;
  },
  inputPairs: readonly (readonly [number, number])[],
  finalFrame: number,
) {
  const { player1, player2, postPlayer, stageId, musicId, randomSeed } = replay;
  // 每个输入步写 P1、P2 各一个字，末尾另存最终帧号的低 16 位，所以字数为奇数。
  const wordCount = inputPairs.length * 2 + 1;
  const buffer = Buffer.alloc(
    14 + 18 + 2 * (player1.deck.length + player2.deck.length) + 11 + wordCount * 2,
  );
  let offset = 0;
  const u8 = (value: number) => {
    offset = buffer.writeUInt8(value, offset);
  };
  const u16 = (value: number) => {
    offset = buffer.writeUInt16LE(value, offset);
  };
  const u32 = (value: number) => {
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

export function verifyReplay(
  bytes: Buffer,
  data: BattleData,
  hashes: readonly string[],
  finalFrame: number,
) {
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
