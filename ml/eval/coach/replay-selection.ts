import assert from 'node:assert/strict';
import { readFile, readdir, stat, open } from 'node:fs/promises';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { resolveReplayPath } from '../../datasets/replay-io.ts';
import {
  ranked,
  rel,
  archive,
  root,
  names,
  out,
  json,
  sha,
  tutorial,
  safeRead,
  excluded,
} from '../../datasets/snapshots/replay-filter.ts';
export * from '../../datasets/snapshots/replay-filter.ts';
export async function candidates(fence: import('../../datasets/snapshots/replay-filter.ts').Fence) {
  const seen = new Set(),
    modern = [],
    screening = {
      modernRepeatedId: 0,
      modernUnverified: 0,
      modernFence: 0,
      classicProbes: 0,
      classicHeaderOrFenceRejected: 0,
      classicOtherCharacters: 0,
    };
  for (const r of ranked(fence.modern)) {
    if (!r.verified?.ok) {
      screening.modernUnverified++;
      continue;
    }
    if (excluded(r, fence)) {
      screening.modernFence++;
      continue;
    }
    if (seen.has(r.id)) {
      screening.modernRepeatedId++;
      continue;
    }
    seen.add(r.id);
    modern.push(r);
  }
  const paths = [],
    dirs = [archive];
  let tutorialExcluded = 0;
  while (dirs.length) {
    const dir = dirs.pop()!;
    for (const e of await readdir(dir, { withFileTypes: true })) {
      const p = join(dir, e.name);
      if (e.isDirectory()) dirs.push(p);
      else if (e.isFile() && /\.rep$/i.test(e.name)) {
        if (tutorial(p)) tutorialExcluded++;
        else paths.push({ file: rel(p), source: 'classic' });
      }
    }
  }
  const classic = [];
  // Random filenames first, then sample round-robin by actual opponent and set.
  for (const r of ranked(paths).slice(0, 12000)) {
    screening.classicProbes++;
    const h = await safeRead(r, fence, true);
    if (!h?.characters || !h.characters.every((id) => id < 20)) {
      screening.classicHeaderOrFenceRejected++;
      continue;
    }
    if (h.characters.some((id) => Object.hasOwn(names, id)))
      classic.push({ ...r, ...h, id: r.file });
    else screening.classicOtherCharacters++;
  }
  return {
    modern,
    classic,
    screening,
    tutorialExcluded,
    archiveFiles: paths.length + tutorialExcluded,
  };
}
export function stratified(
  rows: (import('../../datasets/snapshots/replay-filter.ts').ReplayFile & {
    characters: number[];
    source: string;
    ratings?: number[];
  })[],
  char: number,
) {
  const groups = new Map();
  for (const r of rows) {
    const side = r.characters.findIndex(
      (id: number, s: number) =>
        id === char && (r.source === 'classic' || (r.ratings?.[s] ?? 0) >= 2300),
    );
    if (side < 0) continue;
    const opp = r.characters[1 - side],
      group = groups.get(opp) ?? [];
    groups.set(opp, group);
    group.push({ row: r, side, opp });
  }
  for (const group of groups.values()) {
    const seen = new Map();
    for (const x of group) {
      const key = x.row.set ?? dirname(x.row.file);
      x.setRank = seen.get(key) ?? 0;
      seen.set(key, x.setRank + 1);
    }
    group.sort((a: Record<string, any>, b: Record<string, any>) => a.setRank - b.setRank);
  }
  const queues = [...groups.values()],
    result = [];
  for (let i = 0; queues.some((q) => i < q.length); i++)
    for (const q of queues) if (q[i]) result.push(q[i]);
  return result;
}
