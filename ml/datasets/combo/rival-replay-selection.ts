import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
// 链路六 · 从多个高手录像清单筛选指定角色的合格视角，生成对手清单并复核训练来源。
import { resolveReplayPath } from '../replay-io.ts';
import assert from 'node:assert/strict';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { dirname, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readSplit, highRoot, output, readJson, sha256 } from './split.ts';

const sources = ['soku-top10-high', 'soku-rivals-high'];
const sourcePath = (source: string) => resolve(highRoot, '..', source, 'manifest.json');
export const rivalManifest = resolve(output, '../ml-data/high250-rival-replays.json');
export const rivalMinElo = 2200;

export function eligibleSides(row: Record<string, any>, charId: number) {
  return [0, 1].filter((side) => {
    const rating = row.ratings?.[side];
    return (
      row.characters[side] === charId &&
      (rating == null || (Number.isFinite(rating) && rating >= rivalMinElo))
    );
  });
}

export async function readRivalHoldouts(
  exclusionPath?: typeof import('../../../scenarios/snapshots/provenance.ts').exclusionPath,
) {
  const pressure = await readSplit(exclusionPath);
  assert.equal(pressure.sets.size, 14);
  assert.equal(pressure.ids.size, 27);
  const combo = await readJson(
    exclusionPath
      ? exclusionPath('combo-benchmark-baseline.json')
      : partition('combo-benchmark-baseline.json'),
  ).catch((error) => {
    if (exclusionPath || error.code !== 'ENOENT') throw error;
    return { heldSets: [], heldReplays: [], snapshots: [] };
  });
  const sets = new Set(combo.heldSets.map(String)),
    ids = new Set(),
    hashes = new Set();
  for (const row of [...combo.heldReplays, ...combo.snapshots]) {
    sets.add(String(row.set));
    ids.add(row.replay ?? row.id);
    hashes.add(row.sha256);
  }
  return {
    pressure,
    combo,
    overlaps: (row: Record<string, any>) =>
      pressure.overlaps(row) ||
      sets.has(String(row.set)) ||
      ids.has(row.id) ||
      hashes.has(row.sha256),
  };
}

export async function buildRivalManifest(path = rivalManifest, characters = [7, 0]) {
  const { pressure, overlaps } = await readRivalHoldouts();
  const replays = [],
    seen = new Map(),
    hashes = new Set();
  // The exporter uses these pinned rows to validate and exclude the complete pressure sets.
  for (const source of sources) {
    const origin = sourcePath(source);
    const manifest = await readJson(origin);
    for (const row of manifest.replays) {
      if (
        !row.verified?.ok ||
        (!row.characters.some((id: number) => characters.includes(id)) &&
          !(source === sources[0] && pressure.ids.has(row.id)))
      )
        continue;
      assert.ok(row.id && row.set != null, 'Missing replay provenance');
      const replayPath = resolve(dirname(origin), row.file);
      const digest = pressure.byId.get(row.id)?.sha256;
      const hash = source === sources[0] ? digest : sha256(await readFile(replayPath));
      assert.ok(hash, row.id);
      const file = relative(dirname(path), replayPath).split(sep).join('/');
      const entry = { ...row, source, sha256: hash, file };
      const benchmark = source === sources[0] && pressure.ids.has(row.id);
      if (!benchmark && overlaps(entry)) continue;
      // 跨来源出现相同录像 ID 时，比赛组与内容摘要都必须一致。
      if (seen.has(row.id)) {
        assert.deepEqual([row.set, hash], seen.get(row.id), 'Conflicting replay ID ' + row.id);
        continue;
      }
      if (!benchmark && hashes.has(hash)) continue;
      seen.set(row.id, [row.set, hash]);
      hashes.add(hash);
      replays.push(entry);
    }
  }
  await writeFile(path, JSON.stringify({ replays }, null, 2) + '\n');
  for (const charId of characters) {
    const selected = replays.filter((row) => !overlaps(row) && eligibleSides(row, charId).length);
    console.log(
      charId,
      Object.fromEntries(
        sources.map((source) => [source, selected.filter((row) => row.source === source).length]),
      ),
      'replays',
      selected.length,
      'perspectives',
      selected.reduce((n, row) => n + eligibleSides(row, charId).length, 0),
    );
  }
}

export async function readRivalSelection(
  path: string,
  charId: number,
  exclusionPath?: typeof import('../../../scenarios/snapshots/provenance.ts').exclusionPath,
) {
  const rivalSources = charId === 13 ? [...sources, 'soku-iku-high'] : sources;
  const [{ pressure, combo, overlaps }, manifest, rivals] = await Promise.all([
    readRivalHoldouts(exclusionPath),
    readJson(path),
    Promise.all(
      rivalSources.slice(1).map(async (source) => {
        const original = await readJson(sourcePath(source));
        return [
          source,
          new Map<string, Record<string, any>>(
            original.replays.map((row: Record<string, any>) => [row.id, row]),
          ),
        ] as const;
      }),
    ),
  ]);
  const originals = new Map(rivals);
  const replays = manifest.replays.filter(
    (row: Record<string, any>) => row.verified?.ok && eligibleSides(row, charId).length,
  );
  const byId = new Map(),
    hashes = new Set(),
    train = [];
  for (const row of replays) {
    assert.ok(
      rivalSources.includes(row.source) && row.id && row.set != null,
      'Invalid replay provenance',
    );
    const original = (row.source === sources[0] ? pressure.byId : originals.get(row.source)!).get(
      row.id,
    );
    const identity = (row: Record<string, any>) => [
      row.set,
      row.characters,
      row.ratings,
      row.bytes,
      row.verified,
    ];
    assert.ok(original, row.id);
    assert.deepEqual(identity(row), identity(original), row.id);
    const file = resolveReplayPath(dirname(path), row.file);
    assert.equal(file, resolve(dirname(sourcePath(row.source)), original.file));
    if (overlaps(row)) continue;
    assert.equal((await stat(file)).size, row.bytes, row.id);
    const digest = sha256(await readFile(file));
    assert.equal(row.sha256, digest, row.id);
    assert.ok(!byId.has(row.id) && !hashes.has(digest), 'Duplicate eligible replay ' + row.id);
    const entry = { ...row, file, eligibleSides: eligibleSides(row, charId) };
    byId.set(row.id, entry);
    hashes.add(digest);
    train.push(entry);
  }
  return { ...pressure, combo, byId, train, validated: replays.length };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  await buildRivalManifest();
}
