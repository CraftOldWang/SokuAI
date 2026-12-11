import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { readBenchmarkExclusions } from '../analysis/pressure/training-snapshot-pool.mjs';
import { encodeMacroStep, summarizeAllMatchups } from './export-macro-dataset.mjs';
import { selectMacroReplays } from './replay-sets.mjs';

test('a delayed guard escape sets the BC cancel flag even on an invalid WAIT row', () => {
  const delayMask = new Uint8Array(55);
  delayMask[0] = 1;
  delayMask[8] = 4;
  const masks = { delayMask, isCancelContext: true };
  const command = { macro: 8, bucket: 2, dt: 4, reason: null };
  const wait = { macro: 0, bucket: 0, dt: 1, reason: 'hold-effect-mismatch' };
  assert.deepEqual(encodeMacroStep(command, masks), {
    valid: true,
    cancel: true,
    multiple: false,
    flags: 3,
    target: 520,
  });
  assert.equal(encodeMacroStep(wait, masks).flags, 2);
  assert.throws(
    () => encodeMacroStep(wait, { ...masks, isCancelContext: false }),
    /Invalid generated row/,
  );
  delayMask[8] |= 1;
  assert.equal(encodeMacroStep(command, masks).flags, 7);
});

test('mirror perspectives and empty replays count once per source file', () => {
  const selected = [
    { replayId: 'a', side: 0, mirror: true, oppCharId: 5, recordedFrames: 200 },
    { replayId: 'b', side: 1, mirror: false, oppCharId: 7, recordedFrames: 0 },
  ];
  const episodes = [0, 1].map((side) => ({
    replayId: 'a',
    side,
    oppChar: 5,
    length: 3,
    valid: 2,
    outOfRange: 1,
  }));
  const stats = summarizeAllMatchups(episodes, selected, 'any');
  assert.equal(stats.totalPerspectives, 3);
  assert.deepEqual(stats.emptyPerspectives, [
    { replayId: 'b', side: 1, oppCharId: 7, recordedFrames: 0 },
  ]);
  assert.deepEqual(stats.perCharacter[5], {
    id: 5,
    replays: 1,
    decisions: 6,
    valid: 4,
    outOfRange: 2,
  });
  assert.deepEqual(stats.perCharacter[7], {
    id: 7,
    replays: 1,
    decisions: 0,
    valid: 0,
    outOfRange: 0,
  });
  assert.equal(stats.outOfRangeOppAct, 2);
});

test('generic V3 filters pinned sets, IDs and equal payload sizes before reading replay bytes', async (t) => {
  const root = new URL('../output/external-replays/soku-iku-high/', import.meta.url);
  const { replays } = JSON.parse(await readFile(new URL('manifest.json', root)));
  const { sets, heldIds, heldSizes } = await readBenchmarkExclusions();
  const eligible = [
    ...Map.groupBy(
      replays.filter(
        (row) =>
          row.verified.ok &&
          !sets.has(String(row.set)) &&
          !heldIds.has(row.id) &&
          !heldSizes.has(row.bytes) &&
          row.characters.some((id, side) => id === 13 && row.ratings[side] >= 2300),
      ),
      (row) => row.set,
    ).values(),
  ]
    .slice(0, 2)
    .map(([row]) => ({ ...row, file: fileURLToPath(new URL(row.file, root)) }));
  assert.equal(eligible.length, 2);
  const folder = await mkdtemp(join(tmpdir(), 'generic-v3-partition-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const manifest = join(folder, 'manifest.json');
  const base = { ...eligible[0], file: 'does-not-exist.rep' };
  const size = [...heldSizes][0];
  await writeFile(join(folder, 'alias.rep'), Buffer.alloc(size));
  await writeFile(
    manifest,
    JSON.stringify({
      replays: [
        { ...base, id: [...heldIds][0] },
        { ...base, id: 'set-alias', set: [...sets][0] },
        { ...base, id: 'declared-size-alias', bytes: size },
        { ...base, id: 'actual-size-alias', file: 'alias.rep' },
        ...eligible,
        { ...eligible[0], id: 'duplicate', set: 'duplicate-set' },
      ],
    }),
  );
  const result = await selectMacroReplays({
    replaysRoot: manifest,
    excludePinnedBeforeRead: true,
    targetChar: 13,
    minElo: 2300,
  });
  assert.deepEqual(
    result.selected.map((row) => row.replayId),
    eligible.map((row) => row.id),
  );
  assert.equal(result.heldSets.length, 14);
});
