import assert from 'node:assert/strict';
import { mkdir, readFile, readdir, realpath, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadMatchData, replayStepper } from '../../../battle/engine.ts';
import { fighting, initialize } from '../../../battle/queries/replay.ts';
import { inAirTech, techCandidate, techDefense } from '../../../battle/queries/tech.ts';
import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
import {
  grpoFormat,
  inputPath,
  packSnapshot,
  replayIdentity,
  sha256,
  unpackSnapshot,
} from '../../../scenarios/snapshots/index.ts';
import type { Replay, SnapshotRow } from '../../../scenarios/snapshots/index.ts';
import { parseReplayBinary } from '../replay-io.ts';
import { benchmarkSets } from '../replay-sets.ts';

const root = resolve(import.meta.dirname, '../../..');
const corpus = join(root, 'data/web-collect-rep');
const ikuSource = 'soku-iku-high';
const categories = ['okizeme', 'pressure', 'combo_confirm', 'tech_catch'] as const;
const quota = 10;
const targetChar = 5;
const opponent = 13;
type Category = (typeof categories)[number];
type ManifestReplay = Replay & {
  rivalId?: number;
  verified?: { ok: boolean; frameCount: number; reachedFighting?: boolean };
};

async function catalogsForU200() {
  const readCatalog = async (source: string) => {
    const file = inputPath(join(corpus, source, 'manifest.json'));
    assert.equal(inputPath(await realpath(file)), file);
    const bytes = await readFile(file);
    const { replays } = JSON.parse(bytes.toString('utf8')) as { replays: ManifestReplay[] };
    return { source, replays, manifestSha256: sha256(bytes) };
  };
  const sources = await readdir(corpus, { withFileTypes: true });
  return Promise.all(
    sources.filter((entry) => entry.isDirectory()).map((entry) => readCatalog(entry.name)),
  );
}

function replayFence(catalogs: Awaited<ReturnType<typeof catalogsForU200>>, excludeTop10: boolean) {
  const excludedSets = new Set<string>();
  for (const { source, replays } of catalogs) {
    // The pinned pressure and combo replays come from the top-10 catalog.
    // Exclude that entire catalog for Iku, including any renamed copies by size.
    const holdout =
      excludeTop10 && source === 'soku-top10-high'
        ? replays.map((row) => String(row.set))
        : benchmarkSets(replays.map((row) => ({ ...row, oppId: row.oppId ?? row.rivalId ?? -1 })));
    for (const set of holdout) excludedSets.add(set);
  }
  const excluded = catalogs.flatMap(({ replays }) =>
    replays.filter((row) => excludedSets.has(String(row.set))),
  );
  for (const row of excluded) assert.ok(Number.isSafeInteger(row.bytes) && row.bytes > 0, row.id);
  const excludedIds = new Set(excluded.map((row) => row.id));
  const excludedSizes = new Set(excluded.map((row) => row.bytes));
  const excludedHashes = new Set(excluded.flatMap((row) => (row.sha256 ? [row.sha256] : [])));
  return { excludedSets, excludedIds, excludedSizes, excludedHashes };
}

/** Apply the original Track 2 set partition to each full source catalog. */
export async function loadU200ReplayFence() {
  return replayFence(await catalogsForU200(), false);
}

async function trainingReplays() {
  const catalogs = await catalogsForU200();
  const iku = catalogs.find((catalog) => catalog.source === ikuSource);
  assert.ok(iku, 'Missing Iku training catalog');
  const { excludedSets, excludedIds, excludedSizes, excludedHashes } = replayFence(catalogs, true);
  const eligible = iku.replays.filter(
    (row) =>
      row.verified?.ok &&
      row.verified.reachedFighting &&
      row.characters.includes(targetChar) &&
      row.characters.includes(opponent) &&
      !excludedSets.has(String(row.set)) &&
      !excludedIds.has(row.id) &&
      !excludedSizes.has(row.bytes) &&
      !excludedHashes.has(row.sha256 ?? ''),
  );
  assert.equal(new Set(eligible.map((row) => row.id)).size, eligible.length);
  async function read(row: ManifestReplay) {
    const path = inputPath(join(corpus, ikuSource, 'replays', basename(row.file)));
    assert.equal(path, inputPath(resolve(corpus, ikuSource, row.file)));
    assert.equal(path, inputPath(await realpath(path)));
    const { size } = await stat(path);
    assert.ok(!excludedSizes.has(size) && size === row.bytes, row.id);
    const bytes = await readFile(path);
    const digest = sha256(bytes);
    assert.equal(bytes.length, size, row.id);
    assert.ok(!excludedHashes.has(digest), row.id);
    if (row.sha256) assert.equal(digest, row.sha256, row.id);
    const replay = parseReplayBinary(bytes);
    assert.deepEqual([replay.player1.character.id, replay.player2.character.id], row.characters);
    assert.equal(replay.frameCount, row.verified!.frameCount);
    assert.deepEqual([replay.player1.deck.length, replay.player2.deck.length], [20, 20]);
    return { replay, digest };
  }
  const partition = {
    manifestSha256: iku.manifestSha256,
    eligibleReplays: eligible.length,
    excludedSets: excludedSets.size,
    excludedReplayIds: excludedIds.size,
    excludedByteSizes: excludedSizes.size,
    heldOutOverlap: 0,
  };
  return { eligible, read, partition };
}

function reachesTech(state: BattleState, side: Side, data: BattleData) {
  const defender = side === 0 ? 1 : 0;
  const branch = structuredClone(state);
  const step = replayStepper(branch, data);
  const respond = techDefense({ response: 'tech_guard', rng: () => 0 });
  for (let frame = 0; frame < 16; frame++) {
    const word = respond(branch, defender);
    step(side === 0 ? 0 : word, side === 0 ? word : 0);
    const iku = branch.players[defender];
    if (inAirTech(iku)) return true;
    if (!techCandidate(iku) || branch.matchState !== fighting) break;
  }
  return false;
}

function matches(state: BattleState, side: Side, category: Category, data: BattleData) {
  const p = state.players[side],
    q = state.players[1 - side];
  const distance = Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY);
  if (state.matchState !== fighting || p.hp <= 0 || q.hp <= 0) return false;
  switch (category) {
    case 'okizeme':
      return q.actionId === 98 && q.currentFrame <= 1 && distance <= 350;
    case 'pressure':
      return q.actionId >= 150 && q.actionId <= 166 && q.currentFrame <= 3 && distance <= 235;
    case 'combo_confirm':
      return (
        q.actionId >= 50 &&
        q.actionId <= 99 &&
        p.comboCount === 1 &&
        p.actionId >= 300 &&
        p.actionId < 400 &&
        distance < 260 &&
        q.hitstop > 0
      );
    case 'tech_catch':
      return techCandidate(q) && distance < 400 && reachesTech(state, side, data);
  }
}

/** Verify the selected Iku rows against the training partition and their replay bytes. */
export async function verifyU200IkuSnapshots(snapshots: readonly SnapshotRow[]) {
  const [{ eligible, read, partition }, data] = await Promise.all([
    trainingReplays(),
    loadMatchData([targetChar, opponent]),
  ]);
  const byId = new Map(eligible.map((row) => [row.id, row]));
  const digests = new Map<string, string>();
  const sets = new Set<string>();
  const identities = new Set<string>();
  const breakdown: Record<Category, number> = {
    okizeme: 0,
    pressure: 0,
    combo_confirm: 0,
    tech_catch: 0,
  };
  for (const row of snapshots) {
    const source = byId.get(row.replay);
    assert.ok(source && String(source.set) === String(row.set), row.replay);
    assert.equal(row.sourceType, 'human_replay');
    assert.equal(row.targetChar, targetChar);
    assert.equal(row.opponent, opponent);
    assert.equal(source.characters[row.side], targetChar);
    assert.equal(source.characters[1 - row.side], opponent);
    assert.ok(categories.includes(row.category as Category));
    const category = row.category as Category;
    if (!digests.has(source.id)) digests.set(source.id, (await read(source)).digest);
    assert.equal(row.sha256, digests.get(source.id));
    const identity = replayIdentity(row);
    assert.ok(!identities.has(identity), identity);
    identities.add(identity);
    sets.add(String(row.set));
    assert.ok(matches(unpackSnapshot(row).state, row.side, category, data), identity);
    breakdown[category]++;
    assert.ok(breakdown[category] <= quota);
  }
  return { ...partition, breakdown, uniqueReplays: digests.size, uniqueSets: sets.size };
}

export async function extractU200IkuSnapshots() {
  const [{ eligible, read }, data] = await Promise.all([
    trainingReplays(),
    loadMatchData([targetChar, opponent]),
  ]);
  const counts = new Map(categories.map((category) => [category, 0]));
  const distinctReplays = new Set<string>();
  const snapshots: SnapshotRow[] = [];
  // Interleave complete sets before taking a second replay from a set.
  const sets = [...Map.groupBy(eligible, (row) => row.set).values()];
  const ordered = Array.from({ length: Math.max(0, ...sets.map((rows) => rows.length)) }, (_, i) =>
    sets.flatMap((rows) => (rows[i] ? [rows[i]] : [])),
  ).flat();
  for (const row of ordered) {
    const { replay, digest } = await read(row);
    if (distinctReplays.has(digest)) continue;
    distinctReplays.add(digest);
    const side = (row.characters[0] === targetChar ? 0 : 1) satisfies Side;
    const state = initialize(replay, data, {});
    let confirmedKnockdown = false;
    const step = replayStepper(state, data, {
      event(e) {
        if (e.side === side && e.kind === 'comboHit' && e.amount > 0) confirmedKnockdown = true;
      },
    });
    const pending = new Set(categories.filter((category) => counts.get(category)! < quota));
    let nextCapture = 0;
    while (state.inputIndex < replay.frameCount && state.matchState !== 5 && pending.size) {
      assert.ok(state.frame < replay.frameCount + 10000, 'Replay stalled: ' + row.id);
      step(
        replay.player1.inputWords[state.inputIndex],
        replay.player2.inputWords[state.inputIndex],
      );
      const q = state.players[1 - side];
      if (state.matchState !== fighting || q.actionId < 50 || q.actionId > 99)
        confirmedKnockdown = false;
      if (state.frame < nextCapture) continue;
      for (const category of pending) {
        if (category === 'okizeme' && !confirmedKnockdown) continue;
        if (!matches(state, side, category, data)) continue;
        snapshots.push(
          packSnapshot(
            {
              sourceType: 'human_replay',
              targetChar,
              opponent,
              side,
              category,
              tag: category,
              replay: row.id,
              set: row.set,
              frame: state.frame,
              round: state.currentRound,
              sha256: digest,
            },
            state,
          ),
        );
        counts.set(category, counts.get(category)! + 1);
        pending.delete(category);
        nextCapture = state.frame + 45;
        break;
      }
    }
    if ([...counts.values()].every((count) => count === quota)) break;
  }
  return snapshots;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const snapshots = await extractU200IkuSnapshots();
  const audit = await verifyU200IkuSnapshots(snapshots);
  const file = join(root, 'output/track2/human_snapshots/iku_u200.json');
  const bytes = JSON.stringify({
    format: grpoFormat,
    targetChar,
    source: 'human_replay',
    snapshots,
  });
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, bytes);
  console.log({ ...audit, snapshots: snapshots.length, sha256: sha256(bytes) });
}
