// 链路五 · 按对手和种子生成妖梦开发对局的输入录像，供 Round 3A 重建局面和挖掘练习。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { getPriority } from 'node:os';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { loadMatchData } from '../battle/engine.mjs';
import { playerMetadata, simulate } from '../ml/export-replay.mjs';
import { getModernOpponentDeck } from '../ml/opponent-decks.mjs';
import { loadModel } from '../ml/policy-runtime.mjs';

const out = 'output/analysis/v3-4-normal-rivals/mining-tapes';
const chars = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const hashes = async (path) =>
  createHash('sha256')
    .update(await readFile(path))
    .digest('hex');
const settings = {
  mode: 'full-match',
  ownedPlayback: true,
  temp: 0.6,
  btnTemp: 0.6,
  oppTemp: 0.6,
  oppBtnTemp: 0.6,
  maxFrames: 60000,
  matchFrameLimit: 90000,
};
async function generate({ name, first, count }) {
  const char = chars[name],
    data = await loadMatchData(5, char);
  const oppPath = inferenceModelPath(name + '_ppo_macro_v3_3_normal_final');
  const rival = await loadModel(oppPath),
    rivalHash = await hashes(oppPath);
  const youmus = await Promise.all(
    [1, 2].map(async (v) => {
      const path = inferenceModelPath('youmu_ppo_macro_v5_' + v + '_final');
      return { v, path, hash: await hashes(path), model: await loadModel(path) };
    }),
  );
  for (let i = first; i < first + count; i++)
    for (const { v, path, hash, model } of youmus) {
      const seed = 34000000 + char * 1000 + v * 100 + i;
      const file = out + '/v5' + v + '-' + name + '-' + seed + '.json';
      const decks = [getModernOpponentDeck(5, i), getModernOpponentDeck(char, i)];
      const key = {
        chars: [5, char],
        paths: [path, oppPath],
        hashes: [hash, rivalHash],
        seed,
        decks,
        settings,
      };
      try {
        const prev = JSON.parse(await readFile(file, 'utf8'));
        // 续跑复用旧文件时，配置须匹配且对局已经完整结束。
        assert.deepEqual(prev.key, key);
        assert.equal(prev.stop, 'match-complete');
        continue;
      } catch (e) {
        if (e.code !== 'ENOENT') throw e;
      }
      const replay = {
        player1: playerMetadata(decks[0], 0, 5),
        player2: playerMetadata(decks[1], 1, char),
        stageId: 14,
        musicId: 43,
        postPlayer: 1,
        randomSeed: seed,
      };
      const sim = await simulate({ ...settings, seed }, replay, data, model, rival);
      const bytes = Buffer.alloc(4 * sim.inputPairs.length);
      sim.inputPairs.forEach(([a, b], i) => {
        bytes.writeUInt16LE(a, 4 * i);
        bytes.writeUInt16LE(b, 4 * i + 2);
      });
      const tape = {
        key,
        score: sim.rounds.at(-1).score,
        stop: sim.stop,
        finalFrame: sim.finalFrame,
        input: bytes.toString('base64'),
      };
      assert.equal(tape.stop, 'match-complete', file);
      await writeFile(file + '.partial', JSON.stringify(tape) + '\n');
      await rename(file + '.partial', file);
      console.log(file, tape.score, tape.finalFrame);
    }
}
assert.equal(getPriority(), 0);
if (isMainThread) {
  const [selection = 'all', firstText = '0', countText = '4'] = process.argv.slice(2);
  const first = Number(firstText),
    count = Number(countText);
  assert.ok(
    Number.isInteger(first) &&
      first >= 0 &&
      Number.isInteger(count) &&
      count > 0 &&
      first + count <= 100,
  );
  const names = selection === 'all' ? Object.keys(chars) : selection.split(',');
  assert.ok(names.every((name) => Object.hasOwn(chars, name)));
  await mkdir(out, { recursive: true });
  await Promise.all(
    names.map(
      (name) =>
        new Promise((resolve, reject) => {
          const w = new Worker(new URL(import.meta.url), { workerData: { name, first, count } });
          w.on('error', reject);
          w.on('exit', (code) =>
            code ? reject(Error('Rollout worker failed ' + name + ': ' + code)) : resolve(),
          );
        }),
    ),
  );
} else await generate(workerData);
