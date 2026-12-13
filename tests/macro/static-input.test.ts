import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { extractBattleFacts } from '../../macro/planner/static/facts.ts';
import { motionAllowed } from '../../macro/planner/static/input.ts';
import { buildMoveTable } from '../../macro/planner/static/move-table.ts';

const data = await loadMatchData([0, 5, 7]);
const state = startMatch(data, 0, 42, 14, 5);
const facts = extractBattleFacts(state, 0, data);
const table = buildMoveTable(data, 0);

test('an earlier motion can consume the button or take priority over the planned motion', () => {
  const cleanHistory = { ...facts, grounded: true, facing: 1 as const, history: [], prevWord: 0 };
  const quarterCircleC = [2, 10, 8 | 64];
  assert(motionAllowed(cleanHistory, table, 44, quarterCircleC, 0));
  const earlier236B = { ...cleanHistory, history: [8, 10, 2 | 32] };
  assert(!motionAllowed(earlier236B, table, 44, quarterCircleC, 0));
  assert(motionAllowed(earlier236B, table, 44, quarterCircleC, 15));
  const earlier421B = { ...cleanHistory, history: [1, 8, 9 | 32] };
  assert(!motionAllowed(earlier421B, table, 44, quarterCircleC, 0));
});

test('the planned receipt must account for a double tap already in input history', () => {
  const inputs = [0, 8, 0, 8];
  const airborne = { ...facts, grounded: false, facing: 1 as const, history: [], prevWord: 0 };
  assert(motionAllowed(airborne, table, 11, inputs, 0, 0, () => true));
  const earlierTap = { ...airborne, history: [0, 2] };
  assert(!motionAllowed(earlierTap, table, 11, inputs, 0, 0, () => true));
  assert(motionAllowed(earlierTap, table, 11, inputs, 0, 0, () => false));
});

test('Yuyuko air 421 takes priority only when its skill is learned', () => {
  const yuyuko = startMatch(data, 7, 42, 14, 5);
  const air = {
    ...extractBattleFacts(yuyuko, 0, data),
    grounded: false,
    facing: -1 as const,
    history: [2, 2, 2],
    prevWord: 8,
  };
  const air214 = [2, 10, 40];
  const table = buildMoveTable(data, 7);
  assert(motionAllowed(air, table, 47, air214, 0));
  const skills = [...air.skills];
  skills[2] = 1;
  assert(!motionAllowed({ ...air, skills }, table, 47, air214, 0));
});
