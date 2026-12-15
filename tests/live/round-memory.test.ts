import test from 'node:test';
import assert from 'node:assert/strict';
import { neutralTick, LiveRunner } from '../../agents/neural/live.ts';
import { decodeModel } from '../../agents/neural/policy.ts';
import { loadMatchData } from '../../battle/engine.ts';
import { modelFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/index.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { makeRng } from '../../agents/random.ts';
import { NeuralFrameAgent } from '../../agents/neural/neural-agent.ts';
import { decodeMacroModel } from '../../agents/neural/loader.ts';

const data = await loadMatchData([5, 13]);

test('sampled live input uses the simulator RNG across rounds, rematches and warm-up', async () => {
  const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const layout = createLayout(['self']);
  const source = {
    arch: 'gru_macro' as const,
    weights: { ...fixture.weights, 'enc.0.weight': matrix(7, layout.denseDim) },
    hiddenDim: fixture.hiddenDim,
    fingerprints: modelFingerprints(),
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu' as const,
      embeddings: [],
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
    },
  };
  const policy = await decodeModel(source);
  const opts = { temperature: 0.55, seed: 8240931 };
  const live = new LiveRunner(policy, data, 0, opts);
  live.warmUp();
  function roundTrip() {
    const baseline = new NeuralFrameAgent(decodeMacroModel(source), {
      rng: makeRng(opts.seed),
      youmuPlannerMode: 'static',
      temperature: opts.temperature,
    });
    baseline.reset({ data, side: 0, seed: opts.seed, charId: 5 });
    const words = [];
    for (let i = 0; i < 120; i++) {
      const tick = neutralTick();
      tick.seq = i;
      tick.frame.round = i < 60 ? 0 : 1;
      const observed = live.step(tick);
      assert.equal(observed.word, baseline.step(observed.view!), 'frame ' + i);
      words.push(observed.word);
    }
    return words;
  }
  const first = roundTrip();
  live.reset();
  assert.deepEqual(roundTrip(), first);
  assert.notDeepEqual(first.slice(0, 60), first.slice(60));
  for (const invalid of [
    { temperature: -1 },
    { temperature: NaN },
    { seed: 0 },
    { seed: 2 ** 32 },
    { seed: 1.25 },
  ])
    assert.throws(() => new LiveRunner(policy, data, 0, invalid), /temperature or seed/);
});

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
    runner.reset();
    assert.equal(step(8, 1, 13).reset, true);
  });
