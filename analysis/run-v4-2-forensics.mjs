// V4.2 对局取证入口。
// 重放人类及模型输入，生成对应的行为审计记录。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, readdir, rename, writeFile } from 'node:fs/promises';
import { loadMatchData, readReplay } from './pressure/pressure-engine.mjs';
import { measureForensics } from './forensic-v4-2.mjs';

const { playerMetadata } = await import('../ml/export-replay.mjs');
const { parseReplayBinary } = await import('../ml/export-dataset.mjs');
const root = 'output/analysis';
const combat = root + '/ppo-macro-v4-2-combat';
const output = root + '/ppo-macro-v4-2-forensics';
const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
const hasCurrentAudit = async (file) =>
  json(file).then(
    (rows) => rows.every((row) => row.version === 2),
    (error) => {
      if (error.code === 'ENOENT') return false;
      throw error;
    },
  );
const write = async (name, value) => {
  const out = output + '/' + name + '.json';
  await writeFile(out + '.tmp', JSON.stringify(value) + '\n');
  await rename(out + '.tmp', out);
};
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
let previous, data;
async function dataFor(ids) {
  const key = [...ids].sort().join(',');
  if (key !== previous) {
    data = await loadMatchData(ids);
    previous = key;
  }
  return data;
}
await mkdir(output, { recursive: true });

if (process.argv.includes('--human')) {
  const corpus = 'output/external-replays/soku-elo-tiers';
  const manifest = await json(corpus + '/manifest.json');
  const baseline = await json(root + '/neutral-benchmark-baseline.json');
  const rows = baseline.rows.filter((row) => row.label === 'Human 2500');
  assert.equal(rows.length, 40);
  const human = [];
  for (const row of rows) {
    const entry = manifest.replays.find((r) => r.file === row.file && r.tier === 'elo_2500');
    const file = corpus + '/' + row.file;
    const replay = await readReplay(file, entry);
    const hash = sha(await readFile(file));
    if (entry.sha256) assert.equal(hash, entry.sha256);
    const ids = [replay.player1.character.id, replay.player2.character.id];
    human.push({
      file,
      sha256: hash,
      ids,
      ...measureForensics(replay, await dataFor(ids), row.sides),
    });
  }
  await write('human-2500', human);
  for (const id of [30, 31, 32]) {
    const name = (await readdir('output/replays')).find(
      (n) => n.startsWith(id + '_') && n.endsWith('.rep'),
    );
    const file = 'output/replays/' + name;
    const bytes = await readFile(file);
    const proof = await json(file + '.verify.json');
    assert.equal(sha(bytes), proof.sha256);
    const replay = parseReplayBinary(bytes);
    const ids = [replay.player1.character.id, replay.player2.character.id];
    const result = measureForensics(replay, await dataFor(ids), [0], proof.finalFrame);
    assert.deepEqual(result.score, proof.rounds.at(-1).score);
    assert.equal(result.consumedInputs, proof.inputPairs);
    await write('showcase-' + id, { file, sha256: proof.sha256, ids, ...result });
  }
  console.log('Human 2500 and V4_1 showcases complete');
}

if (process.argv.includes('--combat')) {
  for (const file of (await readdir(combat)).filter((f) => f.endsWith('.json')).sort()) {
    const key = file.slice(0, -5);
    if (await hasCurrentAudit(output + '/' + file)) continue;
    let source;
    try {
      source = await json(combat + '/' + file);
    } catch (error) {
      if (error instanceof SyntaxError) continue;
      throw error;
    }
    if (!source.matchResults.some((r) => r.inputPairs)) continue;
    const { p1Char, oppChar, decks } = source;
    const matchData = await dataFor([p1Char, oppChar]);
    const results = source.matchResults.map((match) => {
      const { inputPairs } = match;
      const replay = {
        player1: {
          ...playerMetadata(decks[0], 0, p1Char),
          inputWords: inputPairs.map((pair) => pair[0]),
        },
        player2: {
          ...playerMetadata(decks[1], 1, oppChar),
          inputWords: inputPairs.map((pair) => pair[1]),
        },
        frameCount: inputPairs.length,
        postPlayer: 1,
        stageId: 14,
        musicId: 43,
        randomSeed: match.seed,
      };
      const result = measureForensics(replay, matchData, [0], match.finalFrame);
      assert.equal(result.consumedInputs, inputPairs.length, key);
      assert.deepEqual(result.score, match.rounds.at(-1).score, key);
      assert.equal(result.sides[0].counts.fightingFrames, match.fightingFrames, key);
      return { seed: match.seed, ...result };
    });
    await write(key, results);
    console.log('Audited', key);
  }
}
