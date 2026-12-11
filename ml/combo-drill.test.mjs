import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import test from 'node:test';
import { loadTrainingPool, top10 } from '../analysis/pressure/training-snapshot-pool.mjs';
import { highRoot, output, readSplit } from '../analysis/combo/split.mjs';
import { readReplay } from '../analysis/pressure/pressure-engine.mjs';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { createComboDrill } from './combo-drill.mjs';

test('real crush starts wait for recovery and credit the full replay conversion and Limit-100', async () => {
  const [pool, split, data] = await Promise.all([
    loadTrainingPool(resolve(output, 'combo-train-snapshots-v4-3-top10.json'), { combo: true }),
    readSplit(),
    loadMatchData(top10),
  ]);
  const rows = [...pool.groups.values()].flat();
  assert.equal(rows.length, 470);
  const crushes = rows.filter((s) => s.category === 'guard_crush_followup');
  assert.equal(crushes.length, 120);
  for (const row of rows) assert.ok(!split.overlaps(split.byId.get(row.replay)));
  let converted = false;
  for (const row of crushes) {
    const { state: initial } = pool.restore(row);
    const side = row.side,
      hp = initial.players[1 - side].hp;
    const missed = createComboDrill(initial, side, { comboDropPenalty: 2 });
    assert.equal(missed.tick(initial, false), 0);
    assert.equal(missed.done, false);
    assert.equal(missed.stats.comboDamage, 0);
    if (converted) continue;
    const source = split.byId.get(row.replay);
    const replay = await readReplay(resolve(highRoot, source.file), source);
    const drill = createComboDrill(initial, side, { limit100Bonus: 7, comboDropPenalty: 2 });
    let state = initial,
      reward = 0;
    for (let tick = 0; tick < 200 && !drill.done; tick++) {
      const frame = state.inputIndex;
      state = advance(
        state,
        replay.player1.inputWords[frame] ?? 0,
        replay.player2.inputWords[frame] ?? 0,
        data,
        {},
      );
      reward += drill.tick(state, state.matchState !== initial.matchState);
    }
    if (!drill.stats.comboLimit100) continue;
    assert.equal(drill.stats.comboDamage, hp - state.players[1 - side].hp);
    assert.ok(drill.stats.comboDamage > 0 && drill.stats.comboMaxHits > 0);
    assert.equal(drill.stats.comboDropped, false);
    assert.equal(reward, 7);
    converted = true;
  }
  assert.ok(converted, 'No replay conversion reached Limit-100');
});
