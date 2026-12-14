import test from 'node:test';
import assert from 'node:assert/strict';
import { startMatch, loadMatchData, replayStepper } from '../../battle/engine.ts';
import { createBattleView } from '../../battle/view.ts';
import { NeuralFrameAgent } from '../../agents/neural/neural-agent.ts';
import { makeRng } from '../../agents/random.ts';
import { createLayout } from '../../features/index.ts';

const data = await loadMatchData([1, 5, 13, 19]);
for (const id of [1, 13, 19]) {
  test('full and ranked forecasts agree through ongoing macros for character ' + id, () => {
    const initial = startMatch(data, id, 23, 14, 5);
    const step = replayStepper(initial, data);
    function agent(complete: boolean) {
      const random = makeRng(123);
      let decisions = 0;
      const neural = new NeuralFrameAgent(
        {
          reset() {},
          infer() {
            decisions++;
            return {
              macroLogits: Array.from({ length: 55 }, () => random()),
              delayLogits: [2, 1, 0, 1, 2, 3],
            };
          },
        },
        {
          layout: createLayout(['self', 'actions']),
          macroMode: 'generic',
          charId: id,
          temperature: 0,
          basicHoldCadence: 4,
          opponentPlannerMode: 'forecast',
          onDecision: complete ? () => {} : undefined,
        },
      );
      neural.reset({ side: 0, data, charId: id, seed: 1 });
      return { neural, decisions: () => decisions };
    }
    const a = agent(false),
      b = agent(true);
    for (let frame = 0; frame < 280; frame++) {
      const view = { ...createBattleView(initial), state: initial };
      const word = a.neural.step(view);
      assert.equal(word, b.neural.step(view), 'frame ' + frame);
      assert.equal(a.decisions(), b.decisions());
      step(word, frame % 29 === 0 ? 32 : 4);
    }
    assert.ok(a.decisions() > 12);
  });
}
