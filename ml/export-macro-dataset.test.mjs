import assert from 'node:assert/strict';
import test from 'node:test';
import { summarizeAllMatchups } from './export-macro-dataset.mjs';

test('mirror perspectives and empty replays count once per source file', () => {
  const selected = [
    {replayId: 'a', side: 0, mirror: true, oppCharId: 5, recordedFrames: 200},
    {replayId: 'b', side: 1, mirror: false, oppCharId: 7, recordedFrames: 0},
  ];
  const episodes = [0,1].map(side => ({replayId:'a', side, oppChar:5, length:3, valid:2, outOfRange:1}));
  const stats = summarizeAllMatchups(episodes, selected, 'any');
  assert.equal(stats.totalPerspectives, 3);
  assert.deepEqual(stats.emptyPerspectives, [{replayId:'b', side:1, oppCharId:7, recordedFrames:0}]);
  assert.deepEqual(stats.perCharacter[5], {id:5, replays:1, decisions:6, valid:4, outOfRange:2});
  assert.deepEqual(stats.perCharacter[7], {id:7, replays:1, decisions:0, valid:0, outOfRange:0});
  assert.equal(stats.outOfRangeOppAct, 2);
});
