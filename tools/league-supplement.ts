/** 从未用于原池的 TR 组补齐卡组。只生成候选清单，不改原清单或已有数据集。 */
import { parseArgs } from 'node:util';
import { mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { skillSlots } from '../battle/queries/index.ts';
import { CLASSIC_REPLAY_ROOT, parseReplayBinary } from '../ml/datasets/replay-io.ts';
import { excluded, safeRead, type Fence } from '../ml/datasets/snapshots/replay-filter.ts';
import { inputPath, sha256 } from '../scenarios/snapshots/provenance.ts';
import { archive, excludeWeb, header, trGroup, webInventory } from './build-training-manifest.ts';

type Row = {
  characters: number[];
  set: string;
  file: string;
  sha256: string;
  decks: number[][];
  header: string;
  id: string;
  bytes: number;
};
const slash = (s: string) => s.replaceAll('\\', '/');
function flags(c: number, cards: number[]) {
  const stride = skillSlots(c);
  const bits = new Set<number>();
  for (const card of cards) {
    if (card < 100 || card >= 200) continue;
    const slot = (card - 100) % stride;
    if (slot >= 4) continue;
    bits.add(slot + 4);
    if (card >= 100 + stride) bits.add(slot);
  }
  return bits;
}

export async function supplement(root: string, minimum: number) {
  const { rows, hold } = webInventory();
  const fence: Fence = {
    sets: new Set(),
    ids: new Set(),
    hashes: new Set(),
    sizes: new Set(),
    modern: rows,
  };
  excludeWeb(fence, rows, hold, true);
  const original = resolve(root, 'manifests');
  const dest = resolve(root, 'enriched');
  const index = JSON.parse(readFileSync(resolve(original, 'index.json'), 'utf8'));
  if (index.includeWeb) throw Error('This fallback is for the TR-only roster');
  const groups = new Set<string>(),
    headers = new Set<string>(),
    used = new Set<string>();
  const sets = new Map<number, Row[]>();
  const coverage = Array.from({ length: 20 }, () => Array<number>(8).fill(0));
  for (const info of index.characters) {
    const raw = readFileSync(inputPath(resolve(original, info.file)));
    if (sha256(raw) !== info.sha256) throw Error('Manifest changed');
    const batch: Row[] = JSON.parse(raw.toString('utf8')).replays;
    const c = info.id;
    for (const row of batch) {
      if (excluded(row, fence) || used.has(row.sha256)) throw Error('Invalid original split');
      headers.add(row.header);
      used.add(row.sha256);
      groups.add(row.set);
      row.file = slash(relative(dest, resolve(original, row.file)));
      for (const bit of flags(c, row.decks[row.characters.indexOf(c)])) coverage[c][bit]++;
    }
    sets.set(c, batch);
  }
  const before = coverage.map((q) => q.slice());
  for (const file of archive(CLASSIC_REPLAY_ROOT)) {
    const set = trGroup(relative(CLASSIC_REPLAY_ROOT, file));
    if (
      groups.has(set) ||
      parseInt(sha256('reserve/' + set).slice(0, 6), 16) % 10 === 0 ||
      excluded({ file, set }, fence)
    )
      continue;
    const size = statSync(inputPath(file)).size;
    const h = header(file, size, fence, false);
    if (!h || headers.has(h.header) || h.characters[0] === h.characters[1]) continue;
    headers.add(h.header);
    for (const [side, c] of h.characters.entries()) {
      const available = flags(c, h.decks[side]);
      if (![...available].some((i) => coverage[c][i] < minimum)) continue;
      const raw = await safeRead({ file, bytes: size, set }, fence);
      if (!raw || !('digest' in raw) || !raw.digest || used.has(raw.digest)) continue;
      const replay = parseReplayBinary(raw.bytes);
      const decks = [replay.player1.deck, replay.player2.deck];
      if (
        sha256(raw.bytes.subarray(0, 123)) !== h.header ||
        decks.some((deck) => deck.some((v) => deck.filter((x) => x === v).length > 4))
      )
        continue;
      const row = {
        ...h,
        decks,
        source: 'TR',
        set,
        id: 'tr-' + h.header,
        bytes: size,
        sha256: raw.digest,
        file: slash(relative(dest, file)),
        oppId: h.characters[1 - side],
        skillCards: decks[side]
          .filter((v) => v >= 100 && v < 200)
          .sort((a, b) => a - b)
          .join(','),
        verified: { ok: true, frameCount: replay.frameCount, method: 'header-size-input-sha256' },
      };
      sets.get(c)!.push(row);
      groups.add(set);
      used.add(raw.digest);
      for (const bit of available) coverage[c][bit]++;
      break;
    }
  }
  mkdirSync(dest, { recursive: true });
  const characters = [];
  for (const [id, batch] of sets) {
    const file = 'char-' + id + '.json',
      content = JSON.stringify({ targetChar: id, replays: batch });
    writeFileSync(resolve(dest, file), content, { flag: 'wx' });
    characters.push({
      id,
      file,
      count: batch.length,
      sha256: sha256(content),
      before: before[id],
      after: coverage[id],
    });
  }
  writeFileSync(
    resolve(dest, 'index.json'),
    JSON.stringify({ minimum, characters }, null, 2) + '\n',
    { flag: 'wx' },
  );
  return characters;
}

if (import.meta.main) {
  const { values } = parseArgs({
    options: {
      root: { type: 'string', default: 'output/league' },
      minimum: { type: 'string', default: '6' },
    },
  });
  for (const item of await supplement(inputPath(values.root), Number(values.minimum)))
    console.log(item.id, item.count, item.before.join(','), item.after.join(','));
}
