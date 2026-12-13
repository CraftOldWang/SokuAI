import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import type { MacroPlan } from '../../contracts/index.ts';
import { createGenericMacroExecutor } from '../../macro/executor/generic.ts';

test('generic executor consumes explicit plans in either planner mode', async () => {
  const data = await loadMatchData(0, 5);
  const state = startMatch(data, 0);
  const plans: (MacroPlan[] | undefined)[] = [];
  plans[28] = [{ words: [16], wait: 1, waitWord: 8, elapsed: 2, expected: 300 }];

  for (const plannerMode of ['forecast', 'static'] as const) {
    const executor = createGenericMacroExecutor({ data, side: 0, charId: 0, plannerMode });
    executor.startMacro(state, 28, 0, plans);
    assert.equal(executor.nextWord(state), 8);
    state.frame++;
    assert.equal(executor.nextWord(state), 16);
  }
});

test('generic executor requires a supplied plan in static mode', async () => {
  const data = await loadMatchData(0, 5);
  const state = startMatch(data, 0);
  const executor = createGenericMacroExecutor({ data, side: 0, charId: 0, plannerMode: 'static' });
  assert.throws(() => executor.startMacro(state, 0), /Illegal generic macro/);
  assert.throws(() => executor.startMacro(state, 0, 0, []), /Illegal generic macro/);
});
