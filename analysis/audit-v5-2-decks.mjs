// 链路五 · 从高分录像核验现代牌组及历史评测用牌，输出牌组审计和符合条件的 GRPO 索引。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { parseReplayBinary, resolveReplayPath } from '../ml/replay-io.mjs';
import { loadMatchData } from '../battle/engine.mjs';
import { getModernOpponentDeck } from '../ml/opponent-decks.mjs';
import { trainingDecks, verifySnapshotDecks } from '../ml/youmu-decks.mjs';
import { restoreSnapshot } from './pressure/training-snapshot-pool.mjs';

const json = async (path) => JSON.parse(await readFile(path, 'utf8'));
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const base = 'output/analysis';
const rival = base + '/generic-macro-rivals-v3';
const files = ['reimu', 'sakuya', 'remilia', 'yuyuko', 'iku'].map((name) => [
  rival + '/' + name + '-eligible-replays.json',
  rival + '/' + name + '-dataset-audit.json',
  'selectionManifestSha256',
]);
files.push([
  base + '/ppo-macro-v5/verified-replays.json',
  base + '/ppo-macro-v5/selection-audit.json',
  'sha256',
]);
const data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i));
const counts = Array.from({ length: 20 }, () => new Map()),
  seen = new Set(),
  sources = [];
const twoModernSides = new Map();
for (const [path, auditPath, field] of files) {
  const audit = await json(auditPath),
    bytes = await readFile(path);
  assert.equal(audit.heldOutOverlap, 0);
  assert.equal(sha(bytes), audit[field]);
  const manifest = JSON.parse(bytes);
  sources.push({ path, sha256: audit[field], replays: manifest.replays.length });
  for (const row of manifest.replays) {
    assert.ok(row.verified.ok);
    if (seen.has(row.sha256)) continue;
    const payload = await readFile(resolveReplayPath(dirname(path), row.file));
    assert.equal(sha(payload), row.sha256);
    seen.add(row.sha256);
    const replay = parseReplayBinary(payload);
    assert.equal(replay.frameCount, row.verified.frameCount);
    const decks = [];
    [replay.player1, replay.player2].forEach((p, s) => {
      const char = p.character.id;
      assert.equal(char, row.characters[s]);
      if (!Number.isFinite(row.ratings[s]) || row.ratings[s] < 2300 || p.deck.length !== 20) return;
      if (
        p.deck.some(
          (id) =>
            (!data.cardTable(char).has(id) && !data.cardTable('common').has(id)) ||
            p.deck.filter((card) => card === id).length > 4,
        )
      )
        return;
      // 牌组频次按排序后的卡号归并，同时保留录像中的原始牌序。
      const key = [...p.deck].sort((a, b) => a - b).join(',');
      counts[char].set(key, 1 + (counts[char].get(key) ?? 0));
      decks.push([...p.deck]);
    });
    if (decks.length === 2) twoModernSides.set(row.sha256, { decks, ratings: row.ratings });
  }
}
const top = counts.map((rows) =>
  [...rows]
    .sort(([a, na], [b, nb]) => nb - na || a.localeCompare(b, 'en', { numeric: true }))
    .slice(0, 3)
    .map(([key, count]) => ({ cards: key.split(',').map(Number), count })),
);
assert.ok(top.every((row) => row.length));
const plan = await json('benchmarks/manifests/v5-1-eval-plan.json');
const legacyDecks = {};
for (const { id, suite, key, oppChar, decks } of plan.jobs) {
  if (id !== 'v51-final' || !decks) continue;
  (legacyDecks[suite] ??= {})[key] =
    counts[oppChar].get([...decks[1]].sort((a, b) => a - b).join(',')) ?? 0;
}
const modernDecks = top.map((_, char) =>
  [0, 1, 2].map((index) => {
    const cards = getModernOpponentDeck(char, index);
    for (const type of ['lua', 'neural', 'defense-sparring']) {
      const pair = trainingDecks(data, 215, { type, char }, { modernDecks: true }, () => index / 3);
      assert.deepEqual(pair, [getModernOpponentDeck(5, index), cards]);
    }
    const witnessedInSelection = counts[char].get([...cards].sort((a, b) => a - b).join(',')) ?? 0;
    assert.ok(
      witnessedInSelection > 0,
      'Modern deck has no verified >=2300 witness for character ' + char + ' index ' + index,
    );
    return { cards, witnessedInSelection };
  }),
);
const bytes = await readFile(base + '/grpo-snapshots-v5-2.json'),
  pool = JSON.parse(bytes),
  anchors = [];
assert.equal(pool.audit.heldOutOverlap, 0);
for (const [index, { packed, ...descriptor }] of pool.snapshots.entries()) {
  const { sha256, frame, side, tag } = descriptor;
  const eligible = twoModernSides.get(sha256);
  if (!eligible) continue;
  const { state } = restoreSnapshot(Buffer.from(packed, 'base64'), descriptor, 5);
  verifySnapshotDecks(data, state, eligible.decks);
  anchors.push({ index, sha256, frame, side, tag, ...eligible });
}
const out = base + '/v5-2-youmu/';
const write = (name, result) => writeFile(out + name, JSON.stringify(result, null, 2) + '\n');
await write('deck-audit.json', {
  sources,
  uniqueReplays: seen.size,
  top,
  modernDecks,
  legacyDecks,
});
await write('modern-grpo-indices.json', {
  poolSha256: sha(bytes),
  indices: anchors.map((a) => a.index),
  anchors,
});
console.log(anchors.length, 'verified two-sided modern anchors');
