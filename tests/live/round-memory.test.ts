import test from 'node:test';
import assert from 'node:assert/strict';
import { neutralTick, LiveRunner } from '../../agents/neural/live.ts';
import { decodeModel } from '../../agents/neural/policy.ts';
import { loadMatchData } from '../../battle/engine.ts';
import { modelFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/index.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';

const data = await loadMatchData([5, 13]);
for (const resetOnRound of [true, false])
  test('live BO3 resetOnRound=' + resetOnRound, async () => {
    const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
    const layout = createLayout(['self']);
    const policy = await decodeModel({
      arch: 'gru_macro',
      weights: { ...fixture.weights, 'enc.0.weight': matrix(7, layout.denseDim) },
      hiddenDim: fixture.hiddenDim,
      fingerprints: modelFingerprints(),
      recipe: {
        blockIds: layout.blockIds,
        layoutFingerprint: layout.fingerprint,
        macroMode: 'youmu',
        embeddings: [],
        recurrentSemantics: { resetOnRound, observeForcedSpan: false },
      },
    });
    const runner = new LiveRunner(policy, data, 0);
    function step(seq: number, round: number, opp = 5) {
      const tick = neutralTick();
      tick.seq = seq;
      tick.frame.round = round;
      tick.frame.players[1].character = opp;
      return runner.step(tick);
    }
    assert.equal(step(1, 0).reset, true);
    assert.equal(step(2, 0).reset, false);
    const second = step(3, 1);
    assert.equal(second.reset, resetOnRound);
    assert.equal(second.view!.reset, true);
    assert.equal(step(4, 0).reset, true);
    assert.equal(step(6, 1).reset, true);
    assert.equal(step(7, 1, 13).reset, true);
    const exit = neutralTick();
    exit.seq = 8;
    exit.frame.matchState = 6;
    assert.equal(runner.step(exit).word, 0);
    assert.equal(step(9, 1, 13).reset, true);
    runner.reset();
    assert.equal(step(10, 1, 13).reset, true);
  });
