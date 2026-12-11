import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  pack,
  loadTrainingPool,
  loadSharedTrainingPool,
  attachTrainingPool,
} from './training-snapshot-pool.mjs';
import { controlled } from './build-normal-rival-snapshots.mjs';
const { createEpisodeSampler } = await import('../../ml/pressure-episodes.mjs');

function fixture(opponent, frame, side) {
  const key = {
    targetChar: 0,
    opponent,
    side,
    frame,
    round: 1,
    replay: 'fixture',
    sha256: 'a'.repeat(64),
    set: 1,
    tag: 'big_recovery',
    category: 'punish',
    origin: 'controlled',
  };
  const players = [{ characterId: 0 }, { characterId: opponent }];
  if (side === 1) players.reverse();
  return pack(key, { frame, currentRound: 1, players });
}
test('normal bank pins bytes and preserves source index and side across shared workers', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'normal-rival-test-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'pool.json');
  const rows = [fixture(5, 10, 1), fixture(7, 30, 0), fixture(5, 25, 0)];
  const serialized = JSON.stringify({ format: 'normal-rival/v1', targetChar: 0, snapshots: rows });
  await writeFile(path, serialized);
  const verifiedSha256 = createHash('sha256').update(serialized).digest('hex');
  const opts = { normal: true, verifiedSha256 };
  await assert.rejects(loadTrainingPool(path, {}), /pinned normal/);
  await assert.rejects(
    loadTrainingPool(path, { normal: true, verifiedSha256: 'b'.repeat(64) }),
    /SHA-256/,
  );
  const direct = await loadTrainingPool(path, opts),
    shared = attachTrainingPool(await loadSharedTrainingPool(path, opts));
  for (let i = 0; i < rows.length; i++) assert.deepEqual(direct.at(i), shared.at(i));
  const sampler = createEpisodeSampler(false, true, async (actual, options) => {
    assert.equal(actual, path);
    assert.deepEqual(options, opts);
    return shared;
  });
  const config = {
    seed: 100,
    normalChar: 0,
    normalIndex: 0,
    snapshotPool: path,
    normalPoolSha256: verifiedSha256,
    opponent: { type: 'neural', oppCharId: 5, modelPath: 'frozen' },
    oppChars: [5, 7],
  };
  const { opponent, snapshot } = await sampler(config);
  assert.deepEqual(opponent, config.opponent);
  assert.equal(snapshot.key.side, 1);
  await assert.rejects(sampler({ ...config, normalIndex: 1 }), /matchup mismatch/);
  await assert.rejects(sampler({ ...config, normalChar: 13 }), /matchup mismatch/);
  await assert.rejects(sampler({ ...config, normalIndex: 9 }), /Invalid snapshot index/);
  await assert.rejects(sampler({ ...config, normalPoolSha256: undefined }), /verified generic/);
});

test('constructed rare scenarios require real blocked inputs and an accepted Myon command in either facing', async () => {
  const { loadMatchData, startMatch } = await import('./pressure-engine.mjs');
  const data = await loadMatchData([5, 2]);
  for (const side of [0, 1]) {
    const source = { id: 'fixture', sha256: 'a'.repeat(64), set: 1, side };
    const seed = startMatch(data, side === 0 ? 2 : 5, 7, 14, side === 0 ? 5 : 2);
    const initialFrame = seed.frame;
    const dp = controlled(source, seed, data, 2, 'blocked_623c');
    assert.deepEqual(
      dp.witness.blocks.map((b) => b.id),
      [521, 521],
    );
    const loop = controlled(source, seed, data, 2, 'loop_escape');
    assert.deepEqual(
      loop.witness.blocks.slice(0, 2).map((b) => b.id),
      [303, 300],
    );
    assert.equal(loop.witness.myon22bAccepted, true);
    assert.ok(loop.witness.attacks.some(([, id]) => id === 560));
    assert.equal(seed.frame, initialFrame);
  }
});
