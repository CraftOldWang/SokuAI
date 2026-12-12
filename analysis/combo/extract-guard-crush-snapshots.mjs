// 链路六 · 从录像定位破防接触帧，平衡抽取候选并写出 V4.3 连段训练池及审计明细。
import assert from 'node:assert/strict';
import { rename, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import {
  crush,
  fighting,
  loadMatchData,
  observer,
  readReplay,
  walk,
} from '../pressure/pressure-engine.mjs';
import { pack, top10 } from '../pressure/training-snapshot-pool.mjs';
import { comboHoldout, verifyComboOverlap, verifyOverlap } from './extract-combo-snapshots.mjs';
import { highRoot, output, readJson, readSplit, sha256 } from './split.mjs';

async function scan(rows) {
  const data = await loadMatchData(top10);
  const samples = [];
  for (const row of rows) {
    const replay = await readReplay(resolve(highRoot, row.file), row);
    const obs = observer(data);
    const previous = [-1, -1];
    walk(replay, data, obs, (state) => {
      for (const side of [0, 1]) {
        const p = state.players[side],
          q = state.players[1 - side];
        const entered = crush(q.actionId) && !crush(previous[side]);
        previous[side] = q.actionId;
        if (
          !entered ||
          state.matchState !== fighting ||
          p.characterId !== 5 ||
          p.hp <= 0 ||
          q.hp <= 0
        )
          continue;
        const contact = obs.sides[side].contacts.at(-1);
        // 只采接触发生的当帧，避免把持续数帧的破防状态重复计作新机会。
        if (contact?.f !== state.frame) continue;
        const key = {
          opponent: q.characterId,
          set: row.set,
          replay: row.id,
          side,
          frame: state.frame,
          round: state.currentRound,
          category: 'guard_crush_followup',
        };
        samples.push({
          key,
          meta: {
            sha256: row.sha256,
            starter: contact.a,
            source: contact.source,
            airborne: q.actionId === 145,
          },
          record: pack(key, state),
        });
      }
    });
  }
  return samples;
}

function scanPartition(rows) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: rows });
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.once('exit', (code) => {
      if (code) reject(Error(`Guard crush scan exited ${code}`));
    });
  });
}

function count(rows, field) {
  return Object.fromEntries(
    Object.entries(Object.groupBy(rows, field)).map(([key, rows]) => [key, rows.length]),
  );
}

function balanced(samples, quota, counts = new Map()) {
  const cells = Map.groupBy(samples, (s) => s.key.opponent);
  const chosen = [],
    replays = new Map();
  const rank = (s) => sha256(`${s.meta.sha256}/${s.key.side}/${s.key.frame}`);
  for (const rows of cells.values()) for (const row of rows) row.rank = rank(row);
  while (cells.size && chosen.length < quota) {
    const [id, rows] = [...cells].sort(
      ([a], [b]) => (counts.get(a) ?? 0) - (counts.get(b) ?? 0),
    )[0];
    rows.sort(
      (a, b) =>
        (replays.get(a.key.replay) ?? 0) - (replays.get(b.key.replay) ?? 0) ||
        a.rank.localeCompare(b.rank),
    );
    const row = rows.shift();
    chosen.push(row);
    replays.set(row.key.replay, (replays.get(row.key.replay) ?? 0) + 1);
    counts.set(id, (counts.get(id) ?? 0) + 1);
    if (!rows.length) cells.delete(id);
  }
  return chosen;
}

async function run() {
  const [split, base, baseline] = await Promise.all([
    readSplit(),
    readJson(resolve(output, 'combo-train-snapshots-v4-top10.json')),
    readJson(resolve(output, '../../benchmarks/held-out/combo-benchmark-baseline.json')),
  ]);
  assert.equal(split.train.length, 1472);
  assert.equal(split.sets.size, 14);
  assert.equal(split.ids.size, 27);
  assert.equal(base.snapshots.length, 350);
  const partitions = Array.from({ length: 6 }, (_, i) => split.train.filter((_, j) => j % 6 === i));
  const found = (await Promise.all(partitions.map(scanPartition))).flat();
  const holdout = comboHoldout(baseline);
  const allowed = found.filter(
    ({ key, meta }) =>
      !holdout.sets.has(String(key.set)) &&
      !holdout.ids.has(key.replay) &&
      !holdout.hashes.has(meta.sha256),
  );
  const identity = (hash, key) => `${hash}/${key.side}/${key.frame}`;
  const seen = new Set(
    base.snapshots.map((key) => identity(split.byId.get(key.replay).sha256, key)),
  );
  const unique = allowed.filter(({ key, meta }) => {
    const id = identity(meta.sha256, key);
    if (seen.has(id)) return false;
    seen.add(id);
    return true;
  });
  // The requested 120-row cap leaves two melee slots per matchup when
  // 22B candidates are plentiful. Spare capacity in either group is reusable.
  const totals = new Map();
  const melee = balanced(
    unique.filter((s) => s.meta.source >= 300 && s.meta.source < 400),
    20,
    totals,
  );
  const shots = balanced(
    unique.filter((s) => s.meta.starter === 560),
    120 - melee.length,
    totals,
  );
  const chosen = [...shots, ...melee];
  assert.ok(
    chosen.length >= 100 && melee.length > 0 && shots.length > 0,
    'Insufficient guard-crush coverage',
  );
  for (const { key } of chosen) {
    const row = (base.counts[key.opponent] ??= {});
    row[key.category] = (row[key.category] ?? 0) + 1;
  }
  base.snapshots.push(...chosen.map((s) => s.record));
  const overlap = verifyOverlap(base.snapshots, split);
  const comboOverlap = verifyComboOverlap(
    base.snapshots.map((key) => ({ key, meta: { sha256: split.byId.get(key.replay).sha256 } })),
    holdout,
  );
  const path = resolve(output, 'combo-train-snapshots-v4-3-top10.json');
  const json = JSON.stringify(base);
  const audit = {
    scannedReplays: split.train.length,
    heldSets: split.sets.size,
    heldReplays: split.ids.size,
    overlap,
    comboOverlap,
    poolSha256: sha256(json),
    total: base.snapshots.length,
    added: chosen.length,
    candidates: count(unique, (s) => s.meta.starter),
    byStarter: count(chosen, (s) => s.meta.starter),
    byOpponent: count(chosen, (s) => s.key.opponent),
    byAirborne: count(chosen, (s) => s.meta.airborne),
    snapshots: chosen.map(({ key, meta }) => ({ ...key, ...meta })),
  };
  await writeFile(path + '.partial', json);
  await rename(path + '.partial', path);
  await writeFile(path.replace(/\.json$/, '-audit.json'), JSON.stringify(audit, null, 2) + '\n');
  console.log({ ...audit, snapshots: undefined });
}

if (isMainThread) await run();
else parentPort.postMessage(await scan(workerData));
