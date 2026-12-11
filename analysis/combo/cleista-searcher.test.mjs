import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { unpack } from './extract-combo-snapshots.mjs';
import { auditDemoPool } from './build-cleista-demos.mjs';
import { sha256 } from '../pressure/grpo-snapshot-pool.mjs';
import {
  parseCleistaRoute,
  playCleistaRoute,
  prepareCleistaSearch,
  searchCleistaCombos,
} from './cleista-searcher.mjs';
import {
  exportCleistaDemos,
  mapCleistaRoute,
  replayMacroTrajectory,
} from './cleista-macro-mapper.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const analysis = new URL('../../output/analysis/', import.meta.url);
const json = async (name) => JSON.parse(await readFile(new URL(name, analysis), 'utf8'));
const loadAnchors = () => json('grpo-snapshots-v4-4.json');
const readAnchor = async (replay, frame) => {
  const { snapshots } = await loadAnchors();
  const row = snapshots.find((row) => row.replay === replay && row.frame === frame);
  assert.ok(row, 'Missing pinned training anchor');
  return unpack(row);
};

function replay(prepared, mapped) {
  assert.ok(mapped?.verified);
  const verified = replayMacroTrajectory({ ...prepared, schema: mapped.schema }, mapped.decisions);
  for (const key of ['damage', 'hits', 'limit', 'spiritSpent', 'meterSpent', 'lastHitFrame']) {
    assert.equal(verified[key], mapped[key], key);
  }
  assert.deepEqual(verified.entries, mapped.entries);
  for (const [i, { macroId, delayBucket }] of mapped.decisions.entries()) {
    const row = verified.rows[i];
    assert.equal(row.macroMask[macroId], 1);
    assert.ok(row.delayMask[macroId] & (1 << delayBucket));
    if (!(row.flags & 2)) assert.ok(row.delayMask.every((bits) => bits <= 1));
  }
  return verified;
}

const describe = (result) =>
  `${result.expected} · ${result.damage} damage / ${result.hits} hits · limit ${result.limit} · spirit ${result.spiritSpent}`;

test('headless Cleista honors explicit 放帧 and filters unavailable skills and spells', async (t) => {
  const result = await searchCleistaCombos({
    position: 'corner',
    playerX: 1194,
    dummyX: 1240,
    effort: 'quick',
    maxLength: 2,
    starter: '5A:0 5AA:3',
    maxTicks: 2500,
    beam: 4,
    offsets: [0, 3, 4],
    airOffsets: [0, 2],
    movementOffsets: [0, 4],
    skills: false,
    spells: true,
    deck: [],
    hand: [],
  });
  assert.ok(result.ticks > 0 && result.ticks <= 2500);
  assert.deepEqual(result.cfg.airOffsets, [0, 2]);
  assert.deepEqual(result.cfg.offsets, [0, 3, 4]);
  assert.deepEqual(result.cfg.movementOffsets, [0, 4]);
  assert.equal(result.state.players[0].positionX, 1194);
  const route = result.routes.find((route) => route.expected === '5a 5aa:3');
  assert.ok(route?.verified);
  assert.equal(route.damage, 394);
  assert.equal(route.hits, 2);
  assert.ok(route.entries[1].frame > route.entries[0].frame + 3);
  assert.equal(parseCleistaRoute('5A → 5AA:3', 5)[1].delay, 3);
  assert.throws(() => parseCleistaRoute('5a:601', 5), /Invalid Cleista route/);
  assert.throws(() => playCleistaRoute(result, '5a d623c'), /Invalid Cleista route/);
  assert.throws(() => playCleistaRoute(result, '5a sc203'), /Invalid Cleista route/);
  assert.equal(playCleistaRoute(result, '5a 5aa:60').verified, false);

  const frames = route.words.map((word, i) => [word, route.defenderWords[i]]);
  const mapped = await mapCleistaRoute({ prepared: result }, frames);
  assert.equal(replay(result, mapped).damage, 394);
  assert.throws(() => replayMacroTrajectory(result, [{ macroId: 28, delayBucket: 5 }]), /Masked/);
  t.diagnostic(describe(route));
});

test('Youmu converts the exact 22B crush with a high jump cancel, j.2A and grounded 2C', async (t) => {
  const snapshot = await readAnchor('20261107-youmu-utsuho-102', 10085);
  const start = await searchCleistaCombos({
    snapshot,
    seeds: ['hj9 j.2A:16 2C'],
    maxLength: 3,
    maxTicks: 1800,
  });
  assert.equal(start.kind, 'crush');
  assert.equal(start.state.players[start.side].actionId, 560);
  assert.equal(start.state.players[1 - start.side].actionId, 143);
  assert.deepEqual(
    start.state.players.map((p) => p.mem),
    snapshot.state.players.map((p) => p.mem),
  );
  const raw = start.verifiedSeeds.find((route) => route.expected === 'hj9 j2a:16 2c');
  assert.ok(raw?.verified);
  assert.equal(raw.contacts[0].actionId, 308);
  assert.ok(raw.contacts.some((hit) => hit.actionId === 412));
  const mapped = await mapCleistaRoute({ prepared: start, macroBeam: 14, maxStates: 250 }, raw);
  const verified = replay(start, mapped);
  assert.deepEqual(
    mapped.decisions.filter((step) => step.macroId).map((step) => step.macroId),
    [9, 30, 38],
  );
  assert.equal(mapped.entries.find(Boolean).from, 560);
  assert.equal(verified.contacts[0].victimActionId, 143);
  assert.equal(verified.contacts[0].actionId, 308);
  assert.ok(verified.contacts.some((hit) => hit.actionId === 412));
  assert.ok(verified.damage >= 1000);
  t.diagnostic(describe(mapped));
});

test('side 1 continuation and a Remilia 564 rebound punish use live snapshots', async (t) => {
  const snapshot = await readAnchor('20261102-utsuho-youmu-151', 3030);
  const start = await prepareCleistaSearch({ snapshot });
  assert.equal(start.side, 1);
  assert.equal(start.state.players[1].characterId, 5);
  const { snapshots } = await loadAnchors();
  const confirmRow = snapshots.find(
    (row) => row.side === 1 && row.category === 'combo_confirm' && row.frame === 5638,
  );
  assert.ok(confirmRow);
  const confirm = await searchCleistaCombos({
    snapshot: unpack(confirmRow),
    maxLength: 3,
    maxTicks: 4500,
  });
  const continued = confirm.routes.find((route) => route.expected === 'd623c');
  assert.ok(continued?.verified);
  assert.equal(
    replay(confirm, await mapCleistaRoute({ prepared: confirm }, continued)).damage,
    989,
  );

  const rebound = await prepareCleistaSearch({
    snapshot: unpack(snapshots.find((row) => row.category === 'remilia_22b')),
  });
  assert.equal(rebound.state.players[1 - rebound.side].actionId, 564);
  const mapped = await mapCleistaRoute(
    { prepared: rebound },
    playCleistaRoute(rebound, 'j66 j2a:17'),
  );
  const verified = replay(rebound, mapped);
  assert.equal(verified.damage, 1000);
  assert.equal(verified.contacts[0].victimActionId, 564);
  t.diagnostic(describe(continued));
  t.diagnostic(describe(mapped));
});

test('generic Yuyuko and Youmu demo binaries load in Python train_bc_macro.Dataset', async (t) => {
  const temp = await mkdtemp(join(tmpdir(), 'cleista-demo-test-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const directories = [];
  for (const [character, expected, damage] of [
    [5, '5a d623c:3', 1340],
    [7, '5a 3a', 1653],
  ]) {
    const demos = [];
    for (const [i, dummyX] of [1240, 1238].entries()) {
      const start =
        character === 7 && i === 0
          ? await searchCleistaCombos({
              character,
              dummyX,
              maxTicks: 2000,
              maxLength: 2,
              starter: '5a',
            })
          : await prepareCleistaSearch({ character, dummyX });
      const raw =
        character === 7 && i === 0
          ? start.routes.find((route) => route.expected === expected)
          : playCleistaRoute(start, expected);
      assert.ok(raw?.verified);
      const mapped = await mapCleistaRoute({ prepared: start, macroBeam: 6, maxStates: 45 }, raw);
      assert.equal(replay(start, mapped).damage, damage);
      demos.push({
        ...mapped,
        anchorId: `fixture-${character}-${i}`,
        tag: 'starter',
        replayId: `fixture-${character}-${i}`,
        group: `group-${i}`,
        oppChar: 5,
        round: 0,
      });
    }
    const dir = join(temp, String(character));
    const meta = await exportCleistaDemos(dir, demos);
    assert.equal(meta.oppActLayout, 'fixed-1024-unk0');
    assert.equal(meta.episodes.length, 2);
    assert.deepEqual(
      [meta.selfDim, meta.envDim, meta.featureVersion],
      character === 5 ? [138, 190, 4] : [115, 91, 3],
    );
    const summary = JSON.parse(await readFile(join(dir, 'routes.json'), 'utf8'));
    assert.deepEqual(summary.routes[0].decisions, demos[0].decisions);
    assert.equal(summary.routes[0].damage, damage);
    const flags = await readFile(join(dir, 'flags.u8'));
    let removedSupervision = 0;
    for (const [i, demo] of demos.entries()) {
      const { start, length, valid, frames } = meta.episodes[i];
      const firstMove = demo.decisions.findIndex((step) => step.macroId !== 0);
      const lastMove = demo.decisions.findLastIndex((step) => step.macroId !== 0);
      assert.equal(length, demo.rows.length);
      assert.equal(
        frames,
        demo.rows.reduce((sum, row) => sum + row.dt, 0),
      );
      const expectedFlags = demo.rows.map((row, index) => {
        if (index >= firstMove && index <= lastMove) return row.flags;
        if (index > lastMove) removedSupervision += row.flags & 1;
        return row.flags & ~1;
      });
      assert.deepEqual([...flags.subarray(start, start + length)], expectedFlags);
      assert.equal(valid, expectedFlags.filter((flag) => flag & 1).length);
      assert.ok(valid > 0);
    }
    assert.ok(removedSupervision > 0, 'fixture must contain eligible post-route WAITs');
    if (character === 7) assert.ok(demos[0].decisions.some((step) => step.delayBucket > 0));
    directories.push(dir);
    t.diagnostic(describe(demos[0]));
  }
  const python = spawnSync(
    process.env.PYTHON ?? 'python',
    [
      '-B',
      '-c',
      `
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, "ml")
from train_bc_macro import Dataset
for folder in sys.argv[1:]:
    args = SimpleNamespace(data=Path(folder), val_groups=1, seed=7, seq_len=16,
                           stride=8, class_weight_pow=0.5, wait_weight=1.0)
    dataset = Dataset(args)
    assert dataset.valid > 0 and dataset.train_steps > 0 and dataset.val_steps > 0
    print(f"Dataset OK {dataset.metadata['macro_schema']} ({dataset.valid} valid, {dataset.frames} frames)")
`,
      ...directories,
    ],
    { cwd: root, encoding: 'utf8', timeout: 60000, windowsHide: true },
  );
  assert.equal(python.status, 0, python.stderr || python.error?.message);
  t.diagnostic(python.stdout.trim());
});

test('the CLI pool audit binds training snapshots to the verified source digest', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'cleista-held-out-test-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const row = (await loadAnchors()).snapshots[0];
  const pool = join(dir, 'training.json');
  const bytes = JSON.stringify({ snapshots: [row] });
  const key = JSON.stringify([
    row.replay,
    String(row.set),
    row.side,
    row.round,
    row.frame,
    row.opponent,
  ]);
  const proof = [{ sha256: sha256(bytes), heldOutOverlap: 0, anchors: [[key, row.sha256]] }];
  await writeFile(pool, bytes);
  const eligible = await auditDemoPool(pool, proof);
  assert.equal(eligible.rows.length, 1);
  assert.equal(eligible.restore(eligible.rows[0].row).state.frame, row.frame);
  await writeFile(pool, bytes + '\n');
  await assert.rejects(auditDemoPool(pool, proof), /Missing independent training pool audit/);
});
