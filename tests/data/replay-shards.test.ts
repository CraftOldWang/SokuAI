import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs, { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { main, publishDataset } from '../../ml/datasets/export-macro-dataset.ts';

const digest = (data: Buffer | string) => createHash('sha256').update(data).digest('hex');

test('verified shards preserve serial order and rebuild only stale or corrupt parts', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'macro-shards-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const replays = [];
  for (let i = 1; i <= 11; i++) {
    const frameCount = 143 + i,
      bytes = Buffer.alloc(43 + 4 * frameCount);
    bytes.writeUInt32LE(210);
    bytes.set([0, 1, 3, 0, 0], 10);
    bytes[23] = 5;
    bytes[33] = 14;
    bytes.writeUInt32LE(i, 35);
    bytes.writeUInt32LE(frameCount * 2, 39);
    const file = i + '.rep';
    await writeFile(join(root, file), bytes);
    replays.push({
      id: String(i),
      set: i,
      file,
      characters: [0, 5],
      ratings: [2400, 0],
      bytes: bytes.length,
      sha256: digest(bytes),
      verified: { ok: true, frameCount },
    });
  }
  const ids = replays.map((r) => r.id);
  const source = JSON.stringify({ replays }),
    manifest = join(root, 'verified.json');
  await writeFile(manifest, source);
  const fresh = join(root, 'fresh'),
    cached = join(root, 'cached');
  const log = t.mock.method(console, 'log');
  async function run(out: string, workers: number, reused: number) {
    log.mock.resetCalls();
    // Synthetic idle inputs intentionally fail the constant-column health gate.
    await assert.rejects(
      main([
        '--generic-macro-v3',
        '--target-char',
        '0',
        '--manifest',
        manifest,
        '--verified-manifest-sha256',
        digest(source),
        '--workers',
        String(workers),
        '--out',
        out,
        ...(out === cached ? ['--resume-shards'] : []),
      ]),
      /health gate/,
    );
    assert.equal(
      log.mock.calls.filter((c) => String(c.arguments[0]).startsWith('Reusing verified shard'))
        .length,
      reused,
    );
    if (out === fresh) return;
    for (const name of await readdir(fresh)) {
      if (name.endsWith('.json')) continue;
      assert.deepEqual(await readFile(join(out, name)), await readFile(join(fresh, name)), name);
    }
    const episodes = async (dir: string) =>
      JSON.parse(await readFile(join(dir, 'meta.json'), 'utf8')).episodes;
    const expected = await episodes(fresh);
    assert.deepEqual(
      expected.map((e: { replayId: string }) => e.replayId),
      ids,
    );
    assert.deepEqual(await episodes(out), expected);
  }
  await run(fresh, 1, 0);
  const meta = JSON.parse(await readFile(join(fresh, 'meta.json'), 'utf8'));
  assert.equal(meta.holdCadence, 1);
  assert.equal(meta.columnSha256['dense.f32'], digest(await readFile(join(fresh, 'dense.f32'))));
  assert.equal(meta.exporterSemanticsVersion, 2);
  await run(join(root, 'parallel'), 2, 0);
  await run(cached, 2, 0);
  const previous = join(cached, 'health.json');
  await writeFile(previous, '{"passed":true}');
  await run(cached, 1, 2);
  assert.equal(await readFile(previous, 'utf8'), '{"passed":true}');
  assert.ok(!(await readdir(cached)).some((name) => name.startsWith('.macro-shards-')));
  const part = join(
    cached,
    (await readdir(cached)).find((n) => n.startsWith('.part-'))!,
  );
  const path = join(part, 'manifest.json'),
    saved = JSON.parse(await readFile(path, 'utf8'));
  for (const name of await readdir(fresh)) {
    if (!name.endsWith('.json'))
      assert.equal(saved.columns[name], digest(await readFile(join(part, name))));
  }
  const column = join(part, 'dense.f32'),
    bytes = await readFile(column);
  bytes[0] ^= 1;
  await writeFile(column, bytes);
  await run(cached, 2, 1);
  await writeFile(path, JSON.stringify({ ...saved, exporterSemanticsVersion: 0 }));
  await run(cached, 2, 1);
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), saved);
});

test('dataset replacement retries busy files and rolls back permanent errors', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'macro-publish-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const stage = await mkdtemp(join(root, 'stage-'));
  const names = ['dense.f32', 'health.json', 'meta.json'];
  await writeFile(join(root, 'dense.f16'), 'retired');
  for (const name of names) {
    await writeFile(join(root, name), 'old');
    await writeFile(join(stage, name), 'new');
  }
  const rename = fs.rename;
  const failures = ['EPERM', 'EACCES', 'EBUSY'];
  let attempts = 0;
  t.mock.method(fs, 'rename', async (source: string, target: string) => {
    if (source === join(root, 'dense.f16')) return rename(source, target);
    const code = failures.shift();
    if (code) {
      assert.equal(await readFile(target, 'utf8'), 'old');
      throw Object.assign(Error(code), { code });
    }
    if (target === join(root, 'meta.json')) {
      attempts++;
      throw Object.assign(Error('busy'), { code: 'EBUSY' });
    }
    return rename(source, target);
  });
  await assert.rejects(publishDataset(stage, root, ['dense.f32'], ['dense.f16']), /busy/);
  assert.equal(await readFile(join(root, 'dense.f16'), 'utf8'), 'retired');
  assert.equal(attempts, 6);
  assert.equal(failures.length, 0);
  for (const name of names) assert.equal(await readFile(join(root, name), 'utf8'), 'old');
});
