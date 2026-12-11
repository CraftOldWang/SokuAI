import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  fighting,
  guard,
  loadMatchData,
  observer,
  readReplay,
  walk,
  zone,
} from './pressure-engine.mjs';
import {
  categories,
  loadTrainingPool,
  manifestPath,
  readPartition,
  top10,
} from './training-snapshot-pool.mjs';
const { coverShots } = await import('../../ml/myon.mjs');
const { tkTrial } = await import('./tk-exam.mjs');

test('every cached frame is balanced, unique and outside all benchmark sets and replay IDs', async () => {
  const pool = await loadTrainingPool(),
    split = await readPartition();
  assert.equal(split.sets.size, 14);
  assert.equal(split.heldIds.size, 27);
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  const eligibleIds = manifest.replays
    .filter((r) => r.verified?.ok && !split.sets.has(String(r.set)))
    .map((r) => r.id);
  assert.deepEqual(split.rows.map((r) => r.id).sort(), eligibleIds.sort());
  const frames = new Set();
  for (const char of top10) {
    const rows = pool.groups.get(char);
    for (const category of categories) {
      const members = rows.filter((r) => r.category === category);
      assert.equal(members.length, 5);
      assert.equal(new Set(members.map((r) => r.replay)).size, 5);
    }
    for (const row of rows) {
      const { key, state } = pool.restore(row);
      assert.ok(!split.heldIds.has(key.replay) && !split.sets.has(String(key.set)));
      frames.add(key.replay + '/' + key.frame);
      assert.equal(state.matchState, fighting);
      const q = state.players[1 - key.side],
        p = state.players[key.side];
      if (key.category.endsWith('_guard')) {
        assert.ok(guard(q.actionId));
        assert.equal(key.category, zone(q.positionX) + '_guard');
      } else if (key.category === 'wrong_block') assert.ok(q.actionId >= 159 && q.actionId <= 166);
      else if (key.category === 'myon_2c_cover') assert.ok(coverShots(state, key.side).length);
      else
        assert.ok(
          p.actionId <= 5 && p.positionY === 0 && Math.abs(q.positionX - p.positionX) <= 90,
        );
    }
  }
  assert.equal(frames.size, 250);
  const row = pool.groups.get(0)[0];
  assert.throws(() => split.check({ ...row, replay: [...split.heldIds][0] }));
  assert.throws(() => split.check({ ...row, set: [...split.sets][0] }));
  assert.throws(() => pool.restore({ ...row, replay: 'mismatched-cache' }));
});

test('a cached P2 Youmu reset equals independent replay playback including decks and input buffers', async () => {
  const data = await loadMatchData(top10),
    pool = await loadTrainingPool();
  const row = pool.groups.get(0).find((r) => r.side === 1);
  const source = JSON.parse(await readFile(manifestPath, 'utf8')).replays.find(
    (r) => r.id === row.replay,
  );
  const replay = await readReplay(
    resolve(dirname(fileURLToPath(manifestPath)), source.file),
    source,
  );
  const reproduced = walk(replay, data, observer(data), (state) => state.frame < row.frame);
  const { state } = pool.restore(row);
  assert.deepEqual(state, reproduced);
  state.players[0].hp--;
  assert.deepEqual(pool.restore(row).state, reproduced);
});

test('all TK starts admit a forward high jump and a frame-six aerial 6A in the macro executor', async () => {
  const pool = await loadTrainingPool(),
    data = await loadMatchData(top10);
  for (const row of [...pool.groups.values()].flat().filter((r) => r.category === 'tk_setup')) {
    const { state } = pool.restore(row);
    assert.ok(
      tkTrial(data, { snapshot: state, side: row.side, horizon: 12 }).fast,
      row.replay + '/' + row.frame,
    );
  }
});
