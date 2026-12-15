import { test } from 'node:test';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { encodeReplay, playerMetadata } from '../../tools/export-replay.ts';
import { main as exportDataset } from '../../ml/datasets/export-macro-dataset.ts';
import assert from 'node:assert/strict';
import { excludeWeb, trGroup } from '../../tools/build-training-manifest.ts';
import { excluded, type Fence } from '../../ml/datasets/snapshots/replay-filter.ts';
const rows = ['a', 'b', 'c'].map((id, i) => ({
  id,
  file: id + '.rep',
  set: 's' + i,
  source: 'web',
  bytes: i + 1,
  characters: [1, 5],
  oppId: 1,
}));
test('exclude whole set and size before reading any selection', () => {
  const f: Fence = {
    sets: new Set(),
    sizes: new Set(),
    ids: new Set(),
    hashes: new Set(),
    modern: rows,
  };
  excludeWeb(f, [...rows, { ...rows[1], set: 's0' }], new Set(['s0']), false);
  assert.equal(excluded({ file: 'copy.rep', bytes: 2 }, f), true);
  assert.equal(excluded(rows[2], f), false);
  excludeWeb(f, rows, new Set(), true);
  assert.equal(excluded({ file: 'elsewhere.rep', bytes: 3 }, f), true);
  assert.equal(trGroup('x/20100520_1.rep'), trGroup('x/100520_3.rep'));
  assert.notEqual(trGroup('x/20100520_1.rep'), trGroup('x/20100521_1.rep'));
});

test('resumable compact export preserves verified rows and rejects damaged shards', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'league-small-'));
  t.after(async () => {
    if (dirname(root) === tmpdir()) await rm(root, { recursive: true, force: true });
  });
  const hash = (b: Buffer | string) => createHash('sha256').update(b).digest('hex');
  const replays = [];
  for (let i = 1; i <= 11; i++) {
    const input = Array.from({ length: 260 }, (_, j) => [j % 25 === 0 ? 16 : 0, 0] as const);
    const bytes = encodeReplay(
      {
        player1: playerMetadata([], 0, 13),
        player2: playerMetadata([], 1, 5),
        musicId: 43,
        stageId: 14,
        postPlayer: 1,
        randomSeed: i,
      },
      input,
      260,
    );
    const file = 'match-' + i + '.rep';
    await writeFile(join(root, file), bytes);
    replays.push({
      file,
      characters: [13, 5],
      set: i,
      id: 'm' + i,
      oppId: 5,
      verified: { ok: true, frameCount: 260 },
      sha256: hash(bytes),
      bytes: bytes.length,
    });
  }
  const manifest = JSON.stringify({ replays });
  const path = join(root, 'manifest.json'),
    out = join(root, 'export');
  await writeFile(path, manifest);
  const args = [
    '--generic-macro-v3',
    '--compact',
    '--resume-shards',
    '--target-char',
    '13',
    '--min-elo',
    '0',
    '--allow-unrated',
    '--manifest',
    path,
    '--verified-manifest-sha256',
    hash(manifest),
    '--out',
    out,
    '--blocks',
    'self,environment,actions',
  ];
  // 故意只用 260 帧，健康检查会报告稀疏列。缓存必须复现相同列和相同检查结论。
  await assert.rejects(exportDataset([...args]), /health gate/);
  const prior = await readFile(join(out, 'dense.f32'));
  assert.equal(JSON.parse(await readFile(join(out, 'meta.json'), 'utf8')).holdCadence, 1);
  assert.ok(prior.length > 0);
  const parallel = join(root, 'parallel');
  const faster = args.map((a) => (a === out ? parallel : a));
  await assert.rejects(exportDataset([...faster, '--workers', '2']), /health gate/);
  for (const file of await readdir(out)) {
    if (file.startsWith('.')) continue;
    if (file === 'meta.json') {
      const meta = async (dir: string) => ({
        ...JSON.parse(await readFile(join(dir, file), 'utf8')),
        elapsedMs: 0,
      });
      assert.deepEqual(await meta(parallel), await meta(out));
    } else {
      assert.deepEqual(await readFile(join(parallel, file)), await readFile(join(out, file)));
    }
  }
  await assert.rejects(exportDataset([...args, '--workers', '2']), /health gate/);
  assert.deepEqual(await readFile(join(out, 'dense.f32')), prior);
  const parts = (await readdir(out)).filter((n) => n.startsWith('.part-'));
  assert.equal(parts.length, 2);
  await writeFile(join(out, parts[0], 'flags.u8'), '');
  await assert.rejects(exportDataset([...args]), /Incomplete export shard/);
});
