/** 按整组、标识、文件大小和内容摘要隔离回放。缺独立分区时只从 TR 取样。 */
import { skillSlots } from '../battle/queries/index.ts';
import { createHash } from 'node:crypto';
import {
  closeSync,
  fstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  readdirSync,
  lstatSync,
  readSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
  trainingPath,
  CLASSIC_REPLAY_ROOT,
  DEFAULT_REPLAY_ROOT,
  parseReplayBinary,
  type ManifestRow,
} from '../ml/datasets/replay-io.ts';
import { benchmarkSets } from '../ml/datasets/replay-sets.ts';
import {
  excluded,
  loadFence,
  tutorial,
  type Fence,
  type ModernReplay,
} from '../ml/datasets/snapshots/replay-filter.ts';

type Candidate = {
  id: string;
  set: string;
  file: string;
  bytes: number;
  characters: number[];
  source: string;
  ratings?: number[];
  header: string;
  sha256?: string;
};
const sha = (bytes: string | Buffer) => createHash('sha256').update(bytes).digest('hex');
const root = resolve(import.meta.dirname, '..');

export function webInventory() {
  const rows: ModernReplay[] = [];
  const hold = new Set<string>();
  for (const source of readdirSync(trainingPath(DEFAULT_REPLAY_ROOT)).sort()) {
    const base = join(DEFAULT_REPLAY_ROOT, source);
    if (!lstatSync(trainingPath(base)).isDirectory()) throw Error('Unexpected Web inventory entry');
    const { replays }: { replays: (ManifestRow & { rivalId?: number })[] } = JSON.parse(
      readFileSync(trainingPath(join(base, 'manifest.json')), 'utf8'),
    );
    const batch = replays.map((r) => {
      if (
        !r.id ||
        r.set == null ||
        !Number.isSafeInteger(r.bytes) ||
        r.bytes <= 0 ||
        !/^replays[\\/][\w.-]+\.rep$/i.test(r.file)
      )
        throw Error('Invalid Web entry ' + r.id);
      return { ...r, oppId: r.oppId ?? r.rivalId ?? -1, source, file: resolve(base, r.file) };
    });
    for (const set of benchmarkSets(batch)) hold.add(set);
    rows.push(...batch);
  }
  if (!rows.length || !hold.size) throw Error('Expected Web inventory and benchmark sets');
  return { rows, hold };
}

export function excludeWeb(fence: Fence, rows: ModernReplay[], hold: Set<string>, all: boolean) {
  for (const set of hold) fence.sets.add(set);
  for (const r of rows) {
    if (all || fence.sets.has(String(r.set))) fence.ids.add(r.id);
  }
  for (const r of rows) {
    if (!fence.ids.has(r.id)) continue;
    fence.sizes.add(r.bytes);
    if (r.sha256) fence.hashes.add(r.sha256);
  }
}

/** TR 没有 set 编号。按目录和录制日期合组，文件改名时再按首部和完整 SHA 去重。 */
export function trGroup(file: string) {
  const day = /^(?:20)?(\d{6})[_-]/.exec(basename(file))?.[1] ?? 'unknown';
  return 'tr-group-' + sha(dirname(file).replaceAll('\\', '/') + '/' + day).slice(0, 20);
}

export function* archive(dir: string): Generator<string> {
  for (const entry of readdirSync(trainingPath(dir), { withFileTypes: true }).sort((a, b) =>
    a.name < b.name ? -1 : a.name > b.name ? 1 : 0,
  )) {
    const file = join(dir, entry.name);
    if (entry.name.toLowerCase() === 'held-out') continue;
    if (entry.isSymbolicLink() || tutorial(file)) continue;
    if (entry.isDirectory()) yield* archive(file);
    else if (entry.isFile() && /\.rep$/i.test(file)) yield file;
  }
}

export function header(file: string, bytes: number, fence: Fence, pairedOnly: boolean) {
  if (bytes < 123 + 4 * 900 || bytes > 123 + 4 * 65000 + 2 || fence.sizes.has(bytes)) return;
  const fd = openSync(trainingPath(file), 'r');
  const b = Buffer.allocUnsafe(123);
  try {
    if (fstatSync(fd).size !== bytes || readSync(fd, b, 0, 123, 0) !== 123) return;
  } finally {
    closeSync(fd);
  }
  if (
    b.readUInt32LE(0) !== 210 ||
    b.readUInt32LE(10) !== 0x30100 ||
    b.readUInt32LE(16) !== 20 ||
    b.readUInt32LE(65) !== 20 ||
    b[14] >= 20 ||
    b[63] >= 20 ||
    b.readUInt32LE(119) * 2 + 123 !== bytes ||
    (pairedOnly && (bytes - 123) % 4 !== 0)
  )
    return;
  const decks = [20, 69].map((offset) =>
    Array.from({ length: 20 }, (_, i) => b.readUInt16LE(offset + 2 * i)),
  );
  return { characters: [b[14], b[63]], header: sha(b), decks };
}

export function skillCards(deck: readonly number[], altFor?: number) {
  const first = 100 + (altFor === undefined ? 0 : skillSlots(altFor));
  return deck
    .filter((c) => c >= first && c < 200)
    .sort((a, b) => a - b)
    .join(',');
}

export async function buildLeagueManifest(
  out: string,
  take: number,
  includeWeb: boolean,
  seed: number,
  pairedOnly = false,
) {
  if (!Number.isSafeInteger(take) || take < 2 || !Number.isSafeInteger(seed))
    throw Error('Invalid sample settings');
  out = trainingPath(out);
  const { rows, hold } = webInventory();
  const fence: Fence = includeWeb
    ? await loadFence()
    : { sets: new Set(), ids: new Set(), sizes: new Set(), hashes: new Set(), modern: rows };
  excludeWeb(fence, rows, hold, !includeWeb);
  const index = new Map<string, Candidate>();
  const stats = { scanned: 0, excluded: 0, invalid: 0, duplicates: 0, reserved: 0 };
  const inspect = (file: string, source: string, r?: ModernReplay) => {
    stats.scanned++;
    const set = r ? String(r.set) : trGroup(relative(CLASSIC_REPLAY_ROOT, file));
    if (excluded({ file, set, id: r?.id, bytes: r?.bytes, sha256: r?.sha256 }, fence)) {
      stats.excluded++;
      return;
    }
    const size = statSync(trainingPath(file)).size;
    if (fence.sizes.has(size) || (r && r.bytes !== size)) {
      stats.excluded++;
      return;
    }
    const h = header(file, size, fence, pairedOnly);
    if (!h) {
      stats.invalid++;
      return;
    }
    if (index.has(h.header)) {
      stats.duplicates++;
      return;
    }
    if (parseInt(sha('reserve/' + set).slice(0, 6), 16) % 10 === 0) {
      stats.reserved++;
      return;
    }
    index.set(h.header, {
      characters: h.characters,
      header: h.header,
      file,
      set,
      source,
      bytes: size,
      id: r?.id ?? 'tr-' + h.header,
      ratings: r?.ratings,
      sha256: r?.sha256,
    });
  };
  if (includeWeb) for (const r of rows) if (r.verified?.ok) inspect(r.file, r.source, r);
  for (const file of archive(CLASSIC_REPLAY_ROOT)) inspect(file, 'TR');
  const ranked = [...index.values()]
    .map((r) => ({ r, key: sha(seed + '/' + r.header) }))
    .sort(
      (a, b) =>
        Number(a.r.source === 'TR') - Number(b.r.source === 'TR') || a.key.localeCompare(b.key),
    );
  const pool = Array.from({ length: 20 }, (_, id) =>
    ranked
      .map((x) => x.r)
      .filter((r) => r.characters.includes(id) && r.characters[0] !== r.characters[1]),
  );
  const order = pool.map((_, id) => id).sort((a, b) => pool[a].length - pool[b].length);
  const used = new Set<string>(),
    owner = new Map<string, number>();
  mkdirSync(out, { recursive: true });
  const result = [];
  for (const id of order) {
    const groups = Map.groupBy(pool[id], (r) =>
      r.characters[0] === id ? r.characters[1] : r.characters[0],
    );
    const queues = [...groups.values()].map((g) => g.reverse());
    const replays = [];
    const decks = new Map<string, number>();
    const sets = new Set<string>();
    // 首轮每组只取一条，下一轮可继续选用已分配给该角色的同组录像。
    for (const repeat of [false, true]) {
      const pending = queues.map((queue) => [...queue]);
      while (replays.length < take && pending.some((q) => q.length)) {
        for (const queue of pending) {
          if (replays.length >= take) break;
          while (queue.length) {
            const r = queue.pop()!;
            if (owner.has(r.set) && (!repeat || owner.get(r.set) !== id)) continue;
            if (excluded(r, fence)) throw Error('Exclusion changed');
            const fd = openSync(trainingPath(r.file), 'r');
            let b: Buffer;
            try {
              if (fstatSync(fd).size !== r.bytes) throw Error('Size changed');
              b = readFileSync(fd);
            } finally {
              closeSync(fd);
            }
            const hash = sha(b);
            if (used.has(hash)) continue;
            if (
              b.length !== r.bytes ||
              sha(b.subarray(0, 123)) !== r.header ||
              fence.hashes.has(hash) ||
              (r.sha256 && r.sha256 !== hash)
            )
              throw Error('Manifest drift: ' + r.id);
            const replay = parseReplayBinary(b);
            const players = [replay.player1, replay.player2];
            const side = r.characters.indexOf(id);
            const cards = players.map((p) => p.deck);
            if (cards.some((c) => c.some((v) => c.filter((x) => x === v).length > 4))) continue;
            const skill = skillCards(cards[side]);
            decks.set(skill, (decks.get(skill) ?? 0) + 1);
            used.add(hash);
            owner.set(r.set, id);
            sets.add(r.set);
            replays.push({
              ...r,
              file: relative(out, r.file).replaceAll('\\', '/'),
              sha256: hash,
              oppId: r.characters[1 - side],
              decks: cards,
              skillCards: skill,
              altSkillCards: skillCards(cards[side], id),
              verified: {
                ok: true,
                frameCount: replay.frameCount,
                method: 'header-size-input-sha256',
              },
            });
            break;
          }
        }
      }
    }
    if (replays.length !== take || sets.size < 2) throw Error('Insufficient coverage: ' + id);
    const content = JSON.stringify({ targetChar: id, replays });
    const file = 'char-' + id + '.json';
    writeFileSync(resolve(out, file), content, { flag: 'wx' });
    result.push({
      id,
      file,
      sha256: sha(content),
      count: replays.length,
      groups: sets.size,
      opponents: new Set(replays.map((r) => r.oppId)).size,
      web: replays.filter((r) => r.source !== 'TR').length,
      skillVariants: decks.size,
      commonSkills: [...decks.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5),
    });
  }
  const report = {
    seed,
    includeWeb,
    pairedOnly,
    webEntries: rows.length,
    excludedSets: fence.sets.size,
    excludedSizes: fence.sizes.size,
    ...stats,
    eligibleHeaders: index.size,
    uniqueSelected: used.size,
    characters: result.sort((a, b) => a.id - b.id),
  };
  writeFileSync(resolve(out, 'index.json'), JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
  return report;
}

if (import.meta.main) {
  const { values } = parseArgs({
    options: {
      out: { type: 'string' },
      'per-character': { type: 'string', default: '100' },
      seed: { type: 'string', default: '301' },
      'include-web': { type: 'boolean' },
      'paired-only': { type: 'boolean' },
    },
  });
  const info = await buildLeagueManifest(
    trainingPath(values.out ?? join(root, 'output/league/manifests')),
    Number(values['per-character']),
    !!values['include-web'],
    Number(values.seed),
    !!values['paired-only'],
  );
  console.log(
    JSON.stringify(
      {
        ...info,
        characters: info.characters.map(({ id, count, groups, opponents }) => ({
          id,
          count,
          groups,
          opponents,
        })),
      },
      null,
      2,
    ),
  );
}
