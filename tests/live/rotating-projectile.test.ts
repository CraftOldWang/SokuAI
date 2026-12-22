import assert from 'node:assert/strict';
import test from 'node:test';
import { neutralTick } from '../../agents/neural/live.ts';
import { CHARACTER_ID } from '../../battle/constants/index.ts';
import { loadMatchData } from '../../battle/engine.ts';
import { extObj, ext2Obj } from '../../battle/live/layout.ts';
import { projectTick } from '../../battle/live/projection.ts';
import {
  collectProjectileThreatSummary,
  createProjectileThreatScratch,
  getPlayerWeather,
  projectMoveBoxes,
  readActorInt16,
  readActorInt32,
} from '../../battle/queries/index.ts';
import { createLayout, FeatureWriter } from '../../features/index.ts';

const { YOUMU, PATCHOULI } = CHARACTER_ID;
const data = await loadMatchData([YOUMU, PATCHOULI]);
const tick = neutralTick();
tick.frame.players[1].character = PATCHOULI;
tick.ext.sent[1] = 1;
tick.ext.objects.push({
  ...extObj.read(new DataView(new ArrayBuffer(extObj.size)), 0),
  id: 1,
  action: 801,
  active: 1,
  dir: -1,
  x: 600,
  hurt: [],
  attack: [],
  attackRotBox: [],
});
tick.ext2.objects.push({
  ...ext2Obj.read(new DataView(new ArrayBuffer(ext2Obj.size)), 0),
  id: 1,
  collisionLimit: 1,
});
const state = projectTick(tick, data);
const shot = state.objectManagers[1].slots[0]!;
const group = data.actionSequences(PATCHOULI, shot.actionId);
assert.ok(group.kind === 'ok');
const frame = group.sequences[shot.sequenceId].frames![shot.poseId];

test('live Patchouli shot projects with zero rotation and reaches threat features', () => {
  assert.equal(shot.mem.byteLength, 0);
  assert.equal(frame.frameFlags.unk400000, true);
  const bounds = new Int32Array(20);
  assert.equal(projectMoveBoxes(shot, frame.attackBoxes, true, true, bounds), 1);
  assert.deepEqual([...bounds.slice(0, 4)], [562, 613, -20, 20]);
  const summary = collectProjectileThreatSummary(state, data, 0, createProjectileThreatScratch());
  assert.equal(summary[26], 38 / 600);
  const writer = new FeatureWriter(createLayout(['projectile-threats']));
  const { dense } = writer.write({ state, data, side: 0 });
  assert.equal(dense[26], Math.fround(summary[26]));
});

test('empty live object memory uses missing-field defaults', () => {
  assert.equal(readActorInt16(shot, 264), 0);
  assert.equal(readActorInt32(shot, 268), 0);
  assert.equal(getPlayerWeather(shot), undefined);
});

test('full object and player images preserve signed rotation and pivot projection', () => {
  for (const actor of [shot, state.players[0]]) {
    const mem = new Uint8Array(actor === shot ? 0x3b0 : 0x930);
    const view = new DataView(mem.buffer);
    view.setFloat32(300, 90.5, true);
    view.setFloat32(264, 7.5, true);
    view.setFloat32(268, 3.5, true);
    const actual = new Int32Array(20);
    const expected = new Int32Array(20);
    projectMoveBoxes({ ...actor, mem }, frame.attackBoxes, true, true, actual);
    projectMoveBoxes(actor, frame.attackBoxes, true, true, expected, 90, 7, -3);
    assert.deepEqual(actual, expected);
  }
});
