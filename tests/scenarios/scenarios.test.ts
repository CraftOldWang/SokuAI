import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import {
  packSnapshot,
  unpackSnapshot,
  loadTrainingPool,
  createSnapshotPool,
  shareTrainingPool,
  attachTrainingPool,
  checkPoolProvenance,
  sourceTypes,
  sha256,
  selectDecks,
  DEFAULT_DECKS,
  grpoFormat,
  inputPath,
  type ScenarioSpec,
} from '../../scenarios/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
const data = await loadMatchData([0, 5]);
const rows = sourceTypes.map((sourceType, i) => {
  const opponent = i === 1 ? 0 : 5,
    state = startMatch(data, 5, 7 + i, 14, opponent);
  return packSnapshot(
    {
      sourceType,
      frame: state.frame,
      round: state.currentRound,
      targetChar: 5,
      side: 0,
      opponent,
      replay: 'r' + i,
      set: i,
      category: 'mid_guard',
      sha256: sha256(String(i)),
    },
    state,
  );
});
test('codec restores independent states and binds descriptor and source', () => {
  const a = unpackSnapshot(rows[0]),
    b = unpackSnapshot(rows[0]);
  assert.deepEqual(a.state, startMatch(data));
  a.state.players[0].hp--;
  assert.notEqual(a.state.players[0].hp, b.state.players[0].hp);
  assert.throws(() => unpackSnapshot({ ...rows[0], sourceType: 'self_play' }), /cache mismatch/);
});
test('grouping, filtering and deterministic sampling preserve original shared indices', () => {
  const pool = createSnapshotPool(rows, { seed: 17 });
  assert.equal(pool.bySourceType.size, 3);
  assert.equal(pool.byCategory.size, 1);
  for (const sourceType of sourceTypes)
    assert.deepEqual(
      createSnapshotPool(rows, { sourceType }).rows,
      rows.filter((r) => r.sourceType === sourceType),
    );
  const shared = shareTrainingPool(pool),
    attached = attachTrainingPool(shared);
  assert.ok(shared.data.buffer instanceof SharedArrayBuffer);
  assert.deepEqual([...shared.indices], [0, 2, 1]);
  for (let i = 0; i < 3; i++) {
    assert.deepEqual(attached.at(i), pool.at(i));
    assert.deepEqual(attached.sample(5), pool.sample(5));
  }
  assert.throws(() => attached.at(-1), /index/);
});
test('only an externally supplied matching digest marks an audited pool', async (t) => {
  const bytes = Buffer.from(
    JSON.stringify({ format: grpoFormat, snapshots: rows, verified: true }),
  );
  assert.equal(checkPoolProvenance(bytes), 'unverified');
  const dir = await mkdtemp(join(tmpdir(), 'scenario-test-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'pool.json');
  await writeFile(path, bytes);
  await assert.rejects(loadTrainingPool(path, { verifiedSha256: '0'.repeat(64) }), /SHA-256/);
  const pool = await loadTrainingPool(path, {
    verifiedSha256: sha256(bytes),
    sourceType: 'self_play',
  });
  assert.equal(pool.provenance, 'independently_audited');
  assert.equal(pool.rows.length, 1);
  assert.throws(() => inputPath('benchmarks/held-out'), /Protected/);
});
test('deck selection depends on explicit policy and seats', () => {
  const spec: ScenarioSpec = { characters: [5, 5], deckPolicy: 'default' };
  for (const width of [71, 91, 190]) {
    const withMetadata = { ...spec, envDim: width };
    assert.deepEqual(selectDecks(data, withMetadata), DEFAULT_DECKS);
  }
  assert.deepEqual(selectDecks(data, { ...spec, deckPolicy: 'empty' }), [[], []]);
  assert.notDeepEqual(selectDecks(data, { ...spec, deckPolicy: 'mainstream' }), DEFAULT_DECKS);
});
test('scenario modules are acyclic and import only lower layers', () =>
  checkImports('scenarios', ['battle', 'contracts', 'metrics']));
