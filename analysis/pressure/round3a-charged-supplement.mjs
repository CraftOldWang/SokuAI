// 链路六 · 从 U420 开局重建灵梦应对 3[A]、6[A] 的补充样本，单独写入审计文件。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fighting, initialize, loadMatchData, stepper } from './pressure-engine.mjs';
import { pack, restoreSnapshot } from './training-snapshot-pool.mjs';
import { controlledCharge } from './round3a-charged.mjs';
const { playerMetadata } = await import('../../ml/export-replay.mjs');
const { verifySnapshotDecks } = await import('../../ml/youmu-decks.mjs');
const root = 'output/analysis/v3-4-normal-rivals',
  name = 'reimu';
const frozen = join(root, 'snapshots-' + name + '.json'),
  audit = JSON.parse(await readFile(frozen.replace('.json', '-audit.json')));
const first = audit.sources.find((s) => s.sourceYoumu === 'u420');
const tape = await readFile(join(root, 'mining-tapes', first.file));
const digest = (buffer) => createHash('sha256').update(buffer).digest('hex');
assert.equal(digest(tape), first.sha256);
const t = JSON.parse(tape),
  k = t.key,
  input = Buffer.from(t.input, 'base64'),
  data = await loadMatchData(5, 0);
const seed = initialize(
  {
    player1: playerMetadata(k.decks[0], 0, 5),
    player2: playerMetadata(k.decks[1], 1, 0),
    stageId: 14,
    musicId: 43,
    postPlayer: 1,
    randomSeed: k.seed,
  },
  data,
  {},
);
const step = stepper(seed, data, { event() {} });
while (seed.matchState !== fighting)
  step(input.readUInt16LE(seed.inputIndex * 4), input.readUInt16LE(seed.inputIndex * 4 + 2));
const rows = [];
for (const [id, tag] of [
  [304, 'uncovered_3a'],
  [302, 'uncovered_6a'],
]) {
  const { state, receipt } = controlledCharge(seed, data, 1, id);
  const key = {
    targetChar: 0,
    opponent: 5,
    side: 1,
    replay: first.file,
    set: 'dev-rollout-' + k.seed,
    sha256: first.sha256,
    origin: 'controlled-rollout',
    sourceYoumu: 'u420',
    modernSnapshotDecks: k.decks,
    round: state.currentRound,
    frame: state.frame,
    category: 'post_escape',
    tag,
  };
  const record = pack(key, state);
  const copy = restoreSnapshot(Buffer.from(record.packed, 'base64'), key, 0).state;
  const repro = structuredClone(seed),
    advance = stepper(repro, data, { event() {} });
  for (const pair of receipt.inputPrefix) advance(...pair);
  // 按输入前缀重放的结果必须与解包状态完全一致，才记录这条练习。
  assert.deepEqual(copy, repro);
  verifySnapshotDecks(data, copy, k.decks);
  assert.equal(copy.players[0].actionId, id);
  assert.equal(copy.players[0].sequenceId, 1);
  assert.equal(receipt.branch.kind, '28');
  assert.equal(receipt.branch.receipt.action, 208);
  rows.push({ record, receipt });
}
assert.equal(digest(await readFile(frozen)), audit.poolSha256);
await writeFile(
  join(root, 'supplemental-reimu-charged-audit.json'),
  JSON.stringify({
    trained: false,
    reason: 'Prepared after Reimu training bank was frozen.',
    poolSha256: audit.poolSha256,
    source: first.file,
    rows,
  }) + '\n',
);
console.log(
  rows.map(({ record, receipt: r }) => [
    record.tag,
    record.frame,
    r.branch.receipt.frame,
    r.referenceContact.frame,
    r.branch.clearedAt,
  ]),
);
