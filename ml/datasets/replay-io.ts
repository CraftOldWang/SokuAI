import type { ReplayPlayer, ParsedReplay } from '../../types/soku.d.ts';
import { inputPath } from '../../scenarios/snapshots/provenance.ts';
import type { Replay } from '../../scenarios/snapshots/types.ts';
export type ManifestRow = Replay & {
  ratings?: number[];
  names?: string[];
  verified?: { ok: boolean; frameCount?: number };
};
export interface ReplayArgs {
  replaysRoot: string;
  manifest?: string;
  benchmarkReport?: string;
  limit: number;
  targetChar?: number;
  verifiedManifest?: string;
  excludePinnedBeforeRead?: boolean;
  minElo?: number;
  allowUnrated?: boolean;
  featureVersion: number;
  playerFilter: string;
  mirrorsOnly: boolean;
}
export interface Selection {
  path: string;
  replayId: string;
  group: string;
  side: number;
  oppCharId: number;
  recordedFrames: number;
  eligibleSides?: number[];
  mirror?: boolean;
}
// Replay parsing and selection shared by macro exporters and analysis.
import { createHash } from 'node:crypto';
import { lstatSync } from 'node:fs';
import { readdir, readFile, stat } from 'node:fs/promises';
import { basename, dirname, resolve, parse, sep, join } from 'node:path';
import { readBenchmarkExclusions, readPartition } from '../../scenarios/snapshots/provenance.ts';

/** Reject protected components and links before opening a training input or output. */
export function trainingPath(file: string) {
  const path = inputPath(file);
  let base = parse(path).root;
  const parts = path.slice(base.length).split(sep);
  if (parts.some((p) => /^held-out[ .]*$/i.test(p))) throw Error('Protected training path');
  for (const part of parts) {
    base = join(base, part);
    const entry = lstatSync(base, { throwIfNoEntry: false });
    if (!entry) break;
    if (entry.isSymbolicLink()) throw Error('Linked training path');
  }
  return path;
}

const repo = resolve(import.meta.dirname, '../..');
export const DEFAULT_REPLAY_ROOT = resolve(repo, 'data/web-collect-rep');
const classicFolder = 'TR丹尼尔棉咖啡等录像精选';
export const CLASSIC_REPLAY_ROOT = resolve(repo, 'data', classicFolder);

// Frozen manifests retain repository-relative paths and, in some cases, old absolute paths.
export function resolveReplayPath(base: string, file: string) {
  const parts = file.replaceAll('\\', '/').split('/');
  const classic = parts.indexOf('高手录像和比赛录像全部打包不用慢慢下');
  if (classic >= 0) {
    const offset = parts[classic + 1] === classicFolder ? 2 : 1;
    return resolve(CLASSIC_REPLAY_ROOT, ...parts.slice(classic + offset));
  }
  const modern = parts.findIndex(
    (part, i) => part === 'output' && parts[i + 1] === 'external-replays',
  );
  if (modern >= 0) return resolve(DEFAULT_REPLAY_ROOT, ...parts.slice(modern + 2));
  return resolve(base, file);
}

const OWN_RE = /^夕熵[^_]*?\(妖梦\)$/;
const TIMESTAMP_RE = /^\d\d-\d\d-\d\d_\d\d-\d\d-\d\d_/;

function detectXishangYoumuSide(fileName: string) {
  const stem = fileName.replace(/\.rep$/i, '');
  const stripped = stem.replace(TIMESTAMP_RE, '');
  const idx = stripped.lastIndexOf('_(');
  const namesPart = idx >= 0 ? stripped.slice(0, idx) : stripped;
  const parts = namesPart.split('_');
  if (parts.length < 2) return null;
  // Split player1 and player2 at the boundary right after `)`
  const m = namesPart.match(/^(.+?\([^)]+\))_(.+?\([^)]+\))$/);
  if (!m) return null;
  const p1Own = OWN_RE.test(m[1]);
  const p2Own = OWN_RE.test(m[2]);
  if (p1Own === p2Own) return null;
  return p1Own ? 0 : 1;
}

export function parseReplayBinary(buf: Buffer): ParsedReplay {
  if (buf.length < 32 || buf.readUInt32LE(0) !== 210) {
    throw new Error('unsupported replay version');
  }
  if (buf[10] !== 0 || buf[11] !== 1 || buf[12] !== 3 || buf[13] !== 0) {
    throw new Error('unsupported replay header');
  }
  let offset = 14;
  const players: ReplayPlayer[] = [];
  for (const side of [0, 1] as const) {
    const charId = buf[offset];
    const palette = buf[offset + 1];
    const deckSize = buf.readUInt32LE(offset + 2);
    if (charId >= 20 || deckSize > 1024) throw new Error('invalid fighter or deck');
    const deck = new Array(deckSize);
    for (let i = 0; i < deckSize; i++) {
      deck[i] = buf.readUInt16LE(offset + 6 + i * 2);
    }
    const trailingZero = buf.readUInt16LE(offset + 6 + deckSize * 2);
    const unknown = buf[offset + 8 + deckSize * 2];
    players.push({
      character: { id: charId },
      palette,
      deckSize,
      deck,
      side,
      trailingZero,
      unknown,
      inputWords: [],
    });
    offset += 9 + 2 * deckSize;
  }
  const postPlayer = buf[offset];
  const stageId = buf[offset + 1];
  const musicId = buf[offset + 2];
  const randomSeed = buf.readUInt32LE(offset + 3);
  const wordCount = buf.readUInt32LE(offset + 7);
  offset += 11;
  if (buf.length !== offset + 2 * wordCount) {
    throw new Error('invalid input stream length');
  }
  // P1、P2 的 16 位小端输入交错存放，每两个字算一帧；奇数个字时末字不计入双方输入。
  const frameCount = Math.floor(wordCount / 2);
  const p1Words = new Array(frameCount);
  const p2Words = new Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    p1Words[i] = buf.readUInt16LE(offset + i * 4);
    p2Words[i] = buf.readUInt16LE(offset + i * 4 + 2);
  }
  players[0].inputWords = p1Words;
  players[1].inputWords = p2Words;
  return {
    stageId,
    musicId,
    randomSeed,
    postPlayer,
    wordCount,
    frameCount,
    player1: players[0],
    player2: players[1],
  };
}

async function listReplays(dir: string) {
  const out = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop()!;
    const entries = await readdir(inputPath(current), { withFileTypes: true });
    for (const entry of entries) {
      const full = resolve(current, entry.name);
      if (entry.isDirectory()) stack.push(full);
      else if (entry.isFile() && entry.name.toLowerCase().endsWith('.rep')) out.push(full);
    }
  }
  out.sort();
  return out;
}

export async function selectCharacterReplays(
  args: ReplayArgs & { manifest: string },
  loadExclusions = readBenchmarkExclusions,
) {
  let rows: ManifestRow[],
    sets: Set<string>,
    heldRows: ManifestRow[] = [],
    heldSizes: Set<number> | undefined;
  if (args.verifiedManifest) {
    const data = await readFile(trainingPath(args.manifest));
    if (createHash('sha256').update(data).digest('hex') !== args.verifiedManifest) {
      throw Error('Verified training manifest SHA-256 mismatch');
    }
    ({ replays: rows } = JSON.parse(data.toString()));
    if (
      !Array.isArray(rows) ||
      rows.some(
        (row) =>
          !row.verified?.ok ||
          row.set == null ||
          !/^[a-f0-9]{64}$/.test(row.sha256 ?? '') ||
          !Number.isSafeInteger(row.bytes) ||
          row.bytes <= 0,
      )
    ) {
      throw Error('Expected verified training replay provenance');
    }
    sets = new Set();
  } else if (args.excludePinnedBeforeRead) {
    const pinned = await loadExclusions();
    const manifest: { replays: ManifestRow[] } = JSON.parse(
      await readFile(inputPath(args.manifest), 'utf8'),
    );
    const extra = args.benchmarkReport
      ? await readPartition(args.manifest, args.benchmarkReport)
      : undefined;
    sets = new Set([...pinned.sets, ...(extra?.sets ?? [])]);
    heldSizes = new Set([...pinned.heldSizes, ...(extra?.heldRows.map((row) => row.bytes) ?? [])]);
    rows = manifest.replays.filter(
      (row) =>
        row.verified?.ok &&
        row.set != null &&
        !sets.has(String(row.set)) &&
        !pinned.heldIds.has(row.id),
    );
  } else {
    ({ rows, sets, heldRows } = await readPartition(args.manifest, args.benchmarkReport));
  }
  const fileOf = (row: ManifestRow) => resolveReplayPath(dirname(args.manifest), row.file);
  const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
  // Size also excludes renamed byte-identical copies before the first payload read.
  if (heldRows.length) heldSizes = new Set(heldRows.map((row) => row.bytes));
  const heldHashes = new Set(heldRows.map((row) => row.sha256).filter(Boolean));
  // 角色和分数按侧筛选，回放内容按摘要去重；同一录像可能有两个合格视角。
  const selected = [],
    seen = new Set();
  for (const row of rows) {
    const sides = [0, 1].filter((side) => {
      const rating = row.ratings?.[side];
      return (
        row.characters[side] === args.targetChar &&
        (Number.isFinite(rating)
          ? rating! >= (args.minElo ?? 0)
          : args.allowUnrated && rating == null)
      );
    });
    if (!sides.length) continue;
    const path = args.verifiedManifest ? trainingPath(fileOf(row)) : fileOf(row);
    if (args.verifiedManifest && (await stat(inputPath(path))).size !== row.bytes) {
      throw Error('Verified training replay size mismatch: ' + row.id);
    }
    if (
      heldSizes &&
      (heldSizes.has(row.bytes) || heldSizes.has((await stat(inputPath(path))).size))
    )
      continue;
    const bytes = await readFile(inputPath(path)),
      hash = digest(bytes);
    if (args.verifiedManifest && hash !== row.sha256)
      throw Error('Verified training replay SHA-256 mismatch: ' + row.id);
    if (seen.has(hash) || heldHashes.has(hash)) continue;
    const replay = parseReplayBinary(bytes),
      players = [replay.player1, replay.player2];
    if (
      bytes.length !== row.bytes ||
      replay.frameCount !== row.verified?.frameCount ||
      players.some((p, i) => p.character.id !== row.characters[i])
    )
      throw Error('Manifest mismatch: ' + row.id);
    seen.add(hash);
    for (const side of sides) {
      selected.push({
        path,
        replayId: row.id,
        group: String(row.set),
        side,
        oppCharId: players[1 - side].character.id,
        recordedFrames: replay.frameCount,
        rating: row.ratings?.[side],
        deck: players[side].deck,
        hash,
      });
      if (args.limit && selected.length >= args.limit) break;
    }
    if (args.limit && selected.length >= args.limit) break;
  }
  if (new Set(selected.map((x) => x.group)).size < 2)
    throw Error('Need at least two qualifying sets');
  return { selected, skipped: { heldOutSets: sets.size }, heldSets: [...sets].sort() };
}

export async function selectReplays(args: ReplayArgs) {
  if (args.manifest) return selectCharacterReplays({ ...args, manifest: args.manifest });
  const hasMasks = args.featureVersion === 2;
  const allFiles = await listReplays(args.replaysRoot);
  const seenHashes = new Set();
  const selected: Selection[] = [];
  let skippedDup = 0;
  let skippedNonMirror = 0;
  let skippedInvalid = 0;
  let skippedOwnChar = 0;

  for (const filePath of allFiles) {
    const name = basename(filePath);
    const side = detectXishangYoumuSide(name);
    if (side === null && args.playerFilter !== 'any') continue;
    const group = basename(dirname(filePath));
    // A capped V2 sample needs two opponent groups for the BC train/validation split.
    const needSecondGroup = hasMasks && args.limit > 1 && selected.length === args.limit;
    if (needSecondGroup && group === selected[0].group) continue;

    const raw = await readFile(filePath);
    const sha = createHash('sha256').update(raw).digest('hex');
    if (seenHashes.has(sha)) {
      skippedDup += 1;
      continue;
    }
    let parsed;
    try {
      parsed = parseReplayBinary(raw);
    } catch {
      skippedInvalid += 1;
      continue;
    }
    const p1 = parsed.player1.character.id;
    const p2 = parsed.player2.character.id;
    const ownChar = side === 0 ? p1 : p2;
    const target = args.targetChar ?? 5;
    if (args.playerFilter === 'any' ? p1 !== target && p2 !== target : ownChar !== 5) {
      skippedOwnChar += 1;
      continue;
    }
    if (args.mirrorsOnly && (p1 !== 5 || p2 !== 5)) {
      skippedNonMirror += 1;
      continue;
    }
    seenHashes.add(sha);
    if (needSecondGroup) selected.pop();
    selected.push({
      path: filePath,
      replayId: sha.slice(0, 16),
      group,
      side: args.playerFilter === 'any' ? (p1 === target ? 0 : 1) : side!,
      mirror: p1 === target && p2 === target,
      oppCharId: p1 === target ? p2 : p1,
      recordedFrames: parsed.frameCount,
    });
    if (
      args.limit > 0 &&
      selected.length >= args.limit &&
      (!hasMasks || args.limit === 1 || selected.some((item) => item.group !== group))
    )
      break;
  }

  if (selected.length === 0) {
    throw new Error('No matching replays found for export');
  }

  return { selected, skipped: { skippedDup, skippedNonMirror, skippedInvalid, skippedOwnChar } };
}

export async function readReplay(path: string, item: Record<string, any>) {
  const bytes = await readFile(path);
  const replay = parseReplayBinary(bytes);
  if (
    !item.verified.ok ||
    bytes.length !== item.bytes ||
    replay.frameCount !== item.verified.frameCount ||
    replay.player1.character.id !== item.characters[0] ||
    replay.player2.character.id !== item.characters[1]
  )
    throw Error('Replay/manifest mismatch: ' + item.id);
  return replay;
}
