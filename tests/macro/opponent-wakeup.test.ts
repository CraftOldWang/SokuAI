import assert from 'node:assert/strict';
import test from 'node:test';
import { MacroController } from '../../agents/neural/macro-controller.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { createBattleView } from '../../battle/view.ts';
import { createYoumuMacroExecutor } from '../../macro/executor/youmu.ts';

const data = await loadMatchData(5, 5);
const basicHoldCadence = 4;

function hold(macroId: number, opponent: number, interruptOnOpponentAction?: boolean) {
  const state = startMatch(data);
  state.players[1].actionId = opponent;
  const executor = createYoumuMacroExecutor({
    data,
    side: 0,
    actionable: true,
    basicHoldCadence,
    interruptOnOpponentAction,
  });
  executor.startMacro(state, macroId);
  function tick(opp: number, self = 0) {
    executor.nextWord(state);
    state.frame++;
    state.players[1].actionId = opp;
    state.players[0].actionId = self;
    return executor.needsDecision(state);
  }
  return { executor, tick };
}

test('WAIT and GUARD wake on attack changes by default, delayed holds run to cadence', () => {
  for (const macroId of [0, 2]) {
    for (const [before, after] of [[0, 300], [300, 0], [300, 301]]) {
      assert.equal(hold(macroId, before).tick(after), true);
      assert.equal(hold(macroId, before, true).tick(after), true);
      const { executor, tick } = hold(macroId, before, false);
      for (let frame = 1; frame <= basicHoldCadence; frame++)
        assert.equal(tick(after), frame === basicHoldCadence);
      assert.equal(executor.status().interruptReason, null);
    }
  }
});

test('delayed holds still interrupt immediately on guardstun and hitstun', () => {
  for (const [action, reason] of [[151, 'guardstun'], [50, 'hitstun']] as const) {
    const { executor, tick } = hold(2, 0, false);
    assert.equal(tick(300), false);
    assert.equal(tick(300, action), true);
    assert.equal(executor.status().interruptReason, reason);
  }
});

test('MacroController wakes WAIT on attack onset at 0f but waits for cadence at 12f', () => {
  for (const obsDelayFrames of [0, 12]) {
    const state = startMatch(data);
    const controller = new MacroController(
      { data, side: 0, charId: 5, seed: 1 },
      { obsDelayFrames, basicHoldCadence, youmuPlannerMode: 'static' },
    );
    const inspect = () => controller.inspect({ ...createBattleView(state), state });
    assert.ok(inspect());
    controller.word({ macroId: 0, delayBucket: 0 });
    const wake = obsDelayFrames === 0 ? 1 : basicHoldCadence;
    for (let frame = 1; frame <= wake; frame++) {
      state.frame++;
      state.players[1].actionId = 300;
      assert.equal(!!inspect(), frame === wake);
      if (frame < wake) controller.word();
    }
  }
});
