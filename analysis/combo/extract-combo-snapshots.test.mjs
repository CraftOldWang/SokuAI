import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import test from 'node:test';
import { fighting } from '../pressure/pressure-engine.mjs';
import { loadTrainingPool, top10 } from '../pressure/training-snapshot-pool.mjs';
import {
  comboHoldout,
  eligibleSpells,
  v4PoolPath,
  verifyComboOverlap,
  verifyOverlap,
  wireCategory,
} from './extract-combo-snapshots.mjs';
import { confirmable, hitstun } from './openings.mjs';
import { output, readJson, readSplit, sha256 } from './split.mjs';

test('spell confirms check all first three slots against weather-adjusted cost', () => {
  const player = {
    characterId: 5,
    hand: {
      cards: [
        { id: 205, cost: 5 },
        { id: 202, cost: 3 },
        { id: 203, cost: 5 },
        { id: 200, cost: 1 },
      ],
    },
  };
  const state = { players: [player], weather: { active: 21 } };
  const selected = () =>
    eligibleSpells(state, 0).map(({ id, slot, effectiveCost }) => [id, slot, effectiveCost]);
  assert.deepEqual(selected(), [[202, 1, 3]]);
  state.weather.active = 2;
  assert.deepEqual(selected(), [
    [203, 2, 4],
    [202, 1, 2],
    [205, 0, 4],
  ]);
  state.weather.active = 11;
  player.hand.cards.pop();
  assert.deepEqual(selected(), [
    [203, 2, 1],
    [202, 1, 1],
    [205, 0, 1],
  ]);
  player.hand.cards = [
    { id: 20, cost: 1 },
    { id: 101, cost: 1 },
  ];
  assert.deepEqual(selected(), []);
  player.hand.cards = [{ id: 203, cost: 5 }];
  player.characterId = 2;
  assert.deepEqual(selected(), []);
});

test('v4 pool restores 250 balanced hit confirms and 100 affordable spell confirms outside both holdouts', async () => {
  const [split, baseline, pool, loader, audit, bytes] = await Promise.all([
    readSplit(),
    readJson(resolve(output, 'combo-benchmark-baseline.json')),
    readJson(v4PoolPath),
    loadTrainingPool(v4PoolPath),
    readJson(v4PoolPath.replace(/\.json$/, '-audit.json')),
    readFile(v4PoolPath),
  ]);
  assert.equal(audit.poolSha256, sha256(bytes));
  assert.equal(pool.snapshots.length, 350);
  assert.equal(audit.snapshots.length, 350);
  assert.equal(split.sets.size, 14);
  assert.equal(split.ids.size, 27);
  assert.deepEqual(verifyOverlap(pool.snapshots, split), { set: 0, replay: 0, sha256: 0 });
  const holdout = comboHoldout(baseline);
  assert.equal(holdout.snapshots.size, 60);
  const metadata = audit.snapshots.map((meta, i) => ({ meta, key: pool.snapshots[i] }));
  assert.deepEqual(verifyComboOverlap(metadata, holdout), {
    set: 0,
    replay: 0,
    sha256: 0,
    snapshot: 0,
  });
  assert.throws(() =>
    verifyComboOverlap([{ key: baseline.snapshots[0], meta: baseline.snapshots[0] }], holdout),
  );
  const spellSlots = [0, 0, 0],
    ordinaryCounts = new Map();
  for (const [i, row] of pool.snapshots.entries()) {
    const { state, key } = loader.restore(row),
      meta = audit.snapshots[i];
    const p = state.players[key.side],
      q = state.players[1 - key.side];
    for (const [field, value] of Object.entries(key)) assert.equal(meta[field], value);
    assert.equal(meta.sha256, split.byId.get(key.replay).sha256);
    assert.equal(state.matchState, fighting);
    assert.ok(confirmable.has(meta.starter) && !hitstun(p.actionId) && hitstun(q.actionId));
    assert.ok(q.realLimit < 100 && q.hp > 2000 && p.comboDamage > 0);
    if (meta.bucket === 'spell_confirm') {
      const slot = key.spellConfirmSlot;
      const spell = eligibleSpells(state, key.side).find((s) => s.slot === slot);
      assert.deepEqual(spell, meta.spell);
      assert.equal(spell.id, key.spellConfirmCardId);
      spellSlots[slot]++;
    } else {
      const cell = [key.opponent, meta.bucket].join('/');
      assert.equal(key.category, wireCategory[meta.bucket]);
      ordinaryCounts.set(cell, (ordinaryCounts.get(cell) ?? 0) + 1);
    }
  }
  assert.equal(spellSlots[0], 50);
  assert.equal(spellSlots[1] + spellSlots[2], 50);
  for (const opponent of top10)
    for (const bucket of Object.keys(wireCategory)) {
      assert.equal(ordinaryCounts.get([opponent, bucket].join('/')), 5);
    }
});
