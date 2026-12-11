import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import test from 'node:test';
import { output, readJson, readSplit } from '../analysis/combo/split.mjs';
import { loadTrainingPool } from '../analysis/pressure/training-snapshot-pool.mjs';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { remilia22bOpponent, remiliaCategories, specialistDrill } from './specialist-drill.mjs';

test('all added Remilia states block 22B or damage 564 on their audited simulator input route', async () => {
  const [pool, audit, split, data] = await Promise.all([
    loadTrainingPool(resolve(output, 'specialist-train-snapshots-v4-3-top10.json'), {
      specialist: true,
    }),
    readJson(resolve(output, 'specialist-train-snapshots-v4-3-top10-audit.json')),
    readSplit(),
    loadMatchData(5, 6),
  ]);
  const rows = [...pool.groups.values()].flat();
  assert.equal(rows.length, 320);
  for (const row of rows) {
    if (row.seed === undefined) assert.ok(!split.overlaps(split.byId.get(row.replay)));
    else assert.ok(!split.overlaps({ id: row.replay, set: row.set, sha256: row.sha256 }));
  }
  for (const category of remiliaCategories)
    assert.equal(rows.filter((row) => row.category === category).length, 40);
  for (const sample of audit.snapshots) {
    const row = rows.find(
      (row) =>
        row.seed === sample.seed && row.frame === sample.frame && row.category === sample.category,
    );
    let { state } = pool.restore(row);
    const drill = specialistDrill(state, 0, row.category, { punishBonus: 3 });
    let reward = 0,
      blocked = false,
      damage = 0,
      rebound = false;
    const words = [...sample.witness.words, ...(sample.witness.followup?.words ?? [])];
    for (const word of words) {
      const next = advance(state, word, remilia22bOpponent(state, 1), data, {
        stats: {
          event(e) {
            drill.event(e);
            blocked ||= e.kind === 'blockedContact' && e.side === 0 && e.actionId === 560;
            if (e.kind === 'comboHit' && e.side === 0) damage += e.amount;
          },
        },
      });
      reward += drill.tick(state, next);
      state = next;
      rebound ||= state.players[1].actionId === 564;
    }
    if (row.category === remiliaCategories[0]) {
      assert.ok(sample.offset >= -15 && sample.offset <= -8 && blocked);
      assert.ok(rebound);
    }
    assert.ok(damage > 0);
    assert.equal(reward, 3);
    assert.equal(drill.stats.cleanPunishes, 1);
  }
});
