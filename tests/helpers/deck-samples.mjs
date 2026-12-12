import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export async function deckSamples(t, decks) {
  const dir = await mkdtemp(join(tmpdir(), 'th123-deck-samples-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const replays = [],
    snapshots = [];
  for (let index = 0; index < 14; index++) {
    const id = `held-${index}`;
    replays.push({
      id,
      set: id,
      file: 'excluded-never-open.rep',
      bytes: 1,
      oppId: 5,
      characters: [0, 5],
      ratings: [2800, 0],
      verified: { ok: true },
    });
    snapshots.push({ set: id, replay: id, opponent: 5 });
  }
  for (const [char, ranked] of Object.entries(decks)) {
    for (const [rank, deck] of ranked.entries()) {
      for (let sample = 0; sample < 3 - rank; sample++) {
        const bytes = Buffer.alloc(43 + 2 * deck.length);
        bytes.writeUInt32LE(210);
        bytes.set([0, 1, 3, 0, Number(char)], 10);
        bytes.writeUInt32LE(deck.length, 16);
        deck.forEach((card, index) => bytes.writeUInt16LE(card, 20 + 2 * index));
        bytes[23 + 2 * deck.length] = 5;
        bytes.writeUInt32LE(sample, bytes.length - 8);
        const id = `deck-${char}-${rank}-${sample}`,
          file = id + '.rep';
        await writeFile(join(dir, file), bytes);
        replays.push({
          id,
          set: id,
          file,
          oppId: 5,
          characters: [Number(char), 5],
          ratings: [2400, 0],
          bytes: bytes.length,
          verified: { ok: true, frameCount: 0 },
        });
      }
    }
  }
  const original = replays[14];
  replays.push({
    ...original,
    id: 'under-cutoff',
    ratings: [2299, 0],
    file: 'unrated-never-open.rep',
  });
  replays.push({ ...original, id: 'duplicate-payload', set: 'copy' });
  const manifest = join(dir, 'manifest.json'),
    benchmarkReport = join(dir, 'excluded.json');
  await writeFile(manifest, JSON.stringify({ replays }));
  await writeFile(benchmarkReport, JSON.stringify({ snapshots }));
  return { manifest, benchmarkReport };
}
