// 链路 4 · 主流牌组来源审计。从已验证回放中选评分至少 2300 的目标角色一侧，排除留出集、按文件摘要去重，输出各角色出现最多的三副牌。
import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readBenchmarkExclusions } from '../../../scenarios/snapshots/provenance.ts';
import { parseReplayBinary } from '../../datasets/replay-io.ts';
import { MAINSTREAM_YOUMU_DECKS } from '../../../scenarios/decks/catalog.ts';

const corpus = [
  'soku-top10-high',
  'soku-iku-high',
  'soku-rivals-high',
  'soku-elo-tiers',
  'soku-cleista',
];
const targetChars = [0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18];
export async function auditMainstreamDecks(
  manifests: any,
  { sets, heldIds, heldSizes }: Record<string, any>,
) {
  const seen = new Set(),
    decks = new Map(targetChars.map((char) => [char, new Map()]));
  const iku: Record<string, any> = {},
    ikuSides: Record<string, any> = {};
  const counts = { heldOutRows: 0, sameSizeRows: 0, duplicateRows: 0, eligibleReplays: 0 };
  for (const { path, rows } of manifests) {
    for (const row of rows) {
      if (heldIds.has(row.id) || sets.has(String(row.set))) {
        counts.heldOutRows++;
        continue;
      }
      const sides = [0, 1].filter(
        (side) =>
          targetChars.includes(row.characters?.[side]) &&
          Number.isFinite(row.ratings?.[side]) &&
          row.ratings[side] >= 2300,
      );
      if (!row.verified?.ok || !sides.length) continue;
      const file = resolve(dirname(path), row.file);
      const { size } = await stat(file);
      if (heldSizes.has(size) || heldSizes.has(row.bytes)) {
        counts.sameSizeRows++;
        continue;
      }
      if (size !== row.bytes) throw Error('Manifest size mismatch: ' + row.id);
      const bytes = await readFile(file);
      const digest = createHash('sha256').update(bytes).digest('hex');
      if (bytes.length !== size) throw Error('Payload size changed: ' + row.id);
      if (seen.has(digest)) {
        counts.duplicateRows++;
        continue;
      }
      const replay = parseReplayBinary(bytes),
        players = [replay.player1, replay.player2];
      if (
        replay.frameCount !== row.verified.frameCount ||
        players.some((player, side) => player.character.id !== row.characters[side])
      ) {
        throw Error('Replay metadata mismatch: ' + row.id);
      }
      counts.eligibleReplays++;
      seen.add(digest);
      const ikuSide = sides.find((side) => row.characters[side] === 13);
      if (ikuSide !== undefined) {
        const char = row.characters[1 - ikuSide];
        iku[char] = (iku[char] ?? 0) + 1;
      }
      for (const side of sides) {
        const player = players[side],
          char = player.character.id;
        if (char === 13) {
          const other = row.characters[1 - side];
          ikuSides[other] = (ikuSides[other] ?? 0) + 1;
        }
        if (player.deck.length !== 20) continue;
        // 把二十张牌排序后再计数，合并牌序不同但组成相同的牌组，同时保留同一卡牌的副本数。
        const key = [...player.deck].sort((a, b) => a - b).join(',');
        const tally = decks.get(char);
        tally!.set(key, (tally!.get(key) ?? 0) + 1);
      }
    }
  }
  const top3 = Object.fromEntries(
    Array.from(decks, ([char, tally]) => {
      const ranked = [...tally].sort(
        ([first, count], [second, otherCount]) =>
          otherCount - count || first.localeCompare(second, 'en', { numeric: true }),
      );
      if (ranked.length < 3) throw Error('Insufficient decks for ' + char);
      return [
        char,
        ranked.slice(0, 3).map(([key, count]) => ({ deck: key.split(',').map(Number), count })),
      ];
    }),
  );
  return {
    ...counts,
    iku,
    ikuSides,
    top3,
    preservedYoumuCounts: MAINSTREAM_YOUMU_DECKS.map(
      (deck) => decks.get(5)!.get(deck.join(',')) ?? 0,
    ),
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const manifests = await Promise.all(
    corpus.map(async (name) => {
      const path = fileURLToPath(
        new URL(`../../../data/web-collect-rep/${name}/manifest.json`, import.meta.url),
      );
      return { path, rows: JSON.parse(await readFile(path, 'utf8')).replays };
    }),
  );
  const result = await auditMainstreamDecks(manifests, await readBenchmarkExclusions());
  console.log(JSON.stringify({ corpus, ...result }, null, 2));
}
