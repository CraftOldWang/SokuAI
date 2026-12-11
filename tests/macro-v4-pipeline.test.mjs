import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { copyFile, mkdir, mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import {
  CARD_EMBED_VOCAB,
  HAND_SLOTS,
  MACRO_V4_ENV_DIM,
  MACRO_V4_SCHEMA,
  MACRO_V4_SELF_DIM,
} from '../ml/features.mjs';
import { MACRO_COUNT } from '../ml/macro-vocabulary.mjs';

const local = (path) => fileURLToPath(new URL(path, import.meta.url));
const model = (name) => local(`../output/ml-models/${name}.json`);

test('V4 exporter writes aligned card tokens and observation rows', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'macro-v4-export-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const replays = join(dir, 'replays'),
    out = join(dir, 'dataset');
  await mkdir(replays);
  await copyFile(
    local('../output/replays/22_ppo_v3_allround1_vs_sakuya_bo3_deck20.rep'),
    join(replays, 'match.rep'),
  );
  const run = spawnSync(
    process.execPath,
    [
      local('../ml/export-macro-dataset.mjs'),
      '--feature-version',
      '4',
      '--replays',
      replays,
      '--out',
      out,
      '--workers',
      '1',
    ],
    { encoding: 'utf8', timeout: 90_000 },
  );
  assert.equal(run.status, 0, run.error?.message ?? run.stderr);
  const meta = JSON.parse(await readFile(join(out, 'meta.json'), 'utf8'));
  assert.equal(meta.featureVersion, 4);
  assert.equal(meta.schema, MACRO_V4_SCHEMA);
  assert.equal(meta.macroSchema, MACRO_V4_SCHEMA);
  assert.equal(meta.cardVocabSize, CARD_EMBED_VOCAB);
  assert.equal(meta.handSlots, HAND_SLOTS);
  assert.ok(meta.totalMacroSteps > 0);
  const names = await readdir(out);
  for (const [file, width, bytes] of [
    ['self.f32', MACRO_V4_SELF_DIM, 4],
    ['env.f32', MACRO_V4_ENV_DIM, 4],
    ['self_card_ids.bin', HAND_SLOTS, 2],
    ['opp_card_ids.bin', HAND_SLOTS, 2],
  ]) {
    assert.ok(names.includes(file), file);
    const data = await readFile(join(out, file));
    assert.equal(data.length, meta.totalMacroSteps * width * bytes, file);
    if (bytes === 2) {
      let nonempty = 0;
      for (let offset = 0; offset < data.length; offset += 2) {
        const token = data.readUInt16LE(offset);
        assert.ok(token < CARD_EMBED_VOCAB, file);
        nonempty += Number(token > 0);
      }
      assert.ok(nonempty > 0, file);
    }
  }
});

test('V4 worker batches Generic V2 rivals, a V3 anchor, frame BC and Lua together', async (t) => {
  const rivals = [
    { type: 'neural', pool: 'anchor', modelPath: model('sakuya_ppo_macro_v1'), oppCharId: 2 },
    { type: 'neural', pool: 'anchor', modelPath: model('remilia_ppo_macro_v1'), oppCharId: 6 },
    {
      type: 'neural',
      pool: 'anchor',
      modelPath: model('youmu_ppo_macro_v3_allround1'),
      oppCharId: 5,
    },
    { type: 'neural', pool: 'human-bc', modelPath: model('sakuya_bc_high2300_v2'), oppCharId: 2 },
    { type: 'lua', oppCharId: 5 },
  ];
  const size = rivals.length;
  const child = spawn(
    process.execPath,
    [local('../ml/rl-env-worker-macro.mjs'), String(size), String(MACRO_V4_ENV_DIM)],
    { stdio: ['pipe', 'pipe', 'inherit'] },
  );
  child.stdin.on('error', (error) => {
    if (error.code !== 'EPIPE') throw error;
  });
  const exit = once(child, 'exit');
  t.after(async () => {
    if (child.exitCode === null) child.stdin.end(Buffer.from([3]));
    assert.equal((await exit)[0], 0);
  });
  const stream = child.stdout[Symbol.asyncIterator]();
  let pending = Buffer.alloc(0);
  async function read(length) {
    while (pending.length < length) {
      const chunk = await stream.next();
      assert.ok(!chunk.done, 'worker response ended early');
      pending = Buffer.concat([pending, chunk.value]);
    }
    const value = pending.subarray(0, length);
    pending = pending.subarray(length);
    return value;
  }
  const maskOffset = size * ((MACRO_V4_SELF_DIM + MACRO_V4_ENV_DIM + 3) * 4 + 4);
  const cardOffset = maskOffset + size * MACRO_COUNT * 2;
  async function response() {
    assert.equal((await read(4)).toString(), 'MCV4');
    const reportedBytes = (await read(12)).readUInt32LE(8);
    const body = await read(cardOffset + size * HAND_SLOTS * 2 * 2);
    for (let offset = cardOffset; offset < body.length; offset += 2) {
      assert.ok(body.readUInt16LE(offset) < CARD_EMBED_VOCAB);
    }
    const episodes = reportedBytes ? JSON.parse(await read(reportedBytes)) : [];
    return { body, episodes };
  }
  const horizon = 24;
  async function reset(envIndices) {
    const configs = envIndices.map((i) => ({
      opponent: { ...rivals[i], ...(i === 1 ? { oppCharId: undefined } : {}) },
      seed: 170 + i,
      maxFrames: horizon,
      gamma: 0.997,
    }));
    const payload = Buffer.from(JSON.stringify({ envIndices, configs }));
    const header = Buffer.alloc(5);
    header[0] = 1;
    header.writeUInt32LE(payload.length, 1);
    child.stdin.write(Buffer.concat([header, payload]));
    return response();
  }
  let { body } = await reset(rivals.map((_, i) => i));
  const completed = new Map();
  for (let turn = 0; turn < horizon && completed.size < size; turn++) {
    const step = Buffer.alloc(1 + size * 2);
    step[0] = 2;
    for (let i = 0; i < size; i++) {
      const row = i * MACRO_COUNT;
      const mask = body.subarray(maskOffset + row, maskOffset + row + MACRO_COUNT);
      const attack = mask.findIndex((legal, macro) => legal && macro >= 28 && macro <= 39);
      const macro = attack < 0 ? mask.findIndex(Boolean) : attack;
      assert.ok(macro >= 0);
      const delayMask = body[maskOffset + size * MACRO_COUNT + row + macro];
      assert.ok(delayMask);
      step[1 + i * 2] = macro;
      step[2 + i * 2] = Math.log2(delayMask & -delayMask);
    }
    child.stdin.write(step);
    const next = await response();
    for (const episode of next.episodes) completed.set(episode.envIndex, episode);
    ({ body } =
      next.episodes.length && completed.size < size
        ? await reset(next.episodes.map((e) => e.envIndex))
        : next);
  }
  assert.deepEqual(
    rivals.map((_, i) => completed.get(i)).map((e) => [e?.opponentType, e?.oppCharId, e?.frames]),
    rivals.map((r) => [r.type, r.oppCharId, horizon]),
  );
  assert.equal(completed.get(3).pool, 'human-bc');
});
