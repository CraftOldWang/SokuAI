import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { contractFingerprints } from '../../contracts/index.ts';
import { createLayout, allocateObservation } from '../../features/index.ts';
import { MACRO_COUNT, DELAY_COUNT } from '../../macro/vocabulary.ts';
import {
  NeuralFrameAgent,
  decodeMacroModel,
  normalDefenseProfiles,
  type ModelSource,
  type FrameView,
  type InferenceBackend,
} from '../../agents/index.ts';
import { runMatch, MacroEnv, buildOpponent, type Decision } from '../../env/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
import { recurrentFixture, matrix } from '../helpers/policy-fixtures.mjs';

const data = await loadMatchData();
const layout = createLayout(['self', 'actions']);
function model(): ModelSource {
  const fixture = recurrentFixture({ charId: 5 });
  const weights: ModelSource['weights'] = fixture.weights;
  weights['enc.0.weight'] = matrix(7, layout.denseDim + 48);
  return {
    arch: 'gru_macro',
    weights,
    hiddenDim: fixture.hiddenDim,
    fingerprints: contractFingerprints(),
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
      embeddings: [
        { table: 'self_act_emb.weight', vocab: fixture.selfVocab },
        { table: 'opp_act_emb.weight', vocab: fixture.oppVocab },
      ],
    },
  };
}
test('recipe GRU validates contracts, normalization and layout, and resets its hidden state', () => {
  const source = model();
  const backend = decodeMacroModel(source);
  const input = allocateObservation(layout);
  input.dense[0] = 0.5;
  const result = backend.infer(input);
  assert.equal(result.macroLogits.length, MACRO_COUNT);
  assert.ok(typeof result.delayLogits === 'function');
  assert.equal(result.delayLogits(2).length, DELAY_COUNT);
  assert.notDeepEqual(backend.infer(input).macroLogits, result.macroLogits);
  backend.reset(source.recipe.recurrentSemantics);
  assert.deepEqual(backend.infer(input).macroLogits, result.macroLogits);
  assert.throws(() => decodeMacroModel({ ...source, denseStd: [0] }), /shape/);
  assert.throws(
    () =>
      decodeMacroModel({ ...source, recipe: { ...source.recipe, blockIds: ['actions', 'self'] } }),
    /fingerprint/,
  );
  for (const key of Object.keys(source.fingerprints) as (keyof ModelSource['fingerprints'])[]) {
    assert.throws(
      () =>
        decodeMacroModel({
          ...source,
          fingerprints: { ...source.fingerprints, [key]: '0'.repeat(64) },
        }),
      /fingerprint/,
    );
  }
});
test('Lua, recipe GRU and all five scripted profiles play through the shared match loop', async () => {
  const neural = await buildOpponent({ type: 'neural', backend: decodeMacroModel(model()) });
  const lua = await buildOpponent({ type: 'lua', scriptId: 'local-youmu-normal' });
  const opponents = [lua];
  for (const profile of normalDefenseProfiles)
    opponents.push(await buildOpponent({ type: 'scripted', profile }));
  for (const opponent of opponents) {
    const result = await runMatch({
      data,
      seed: 17,
      runtime: new LocalSimulatorRuntime(startMatch(data), data),
      agents: [neural, opponent],
      maxFrames: 12,
    });
    assert.equal(result.rounds[0].frames, 12);
    assert.equal(result.inputPairs.length, 12);
  }
});

test('real KO, intermission and forced macro ticks have identical recurrence and inputs', async () => {
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  initial.players[1].hp = 1;
  const context = { side: 0 as const, data, seed: 1, charId: 5 };
  for (const resetOnRound of [true, false])
    for (const observeForcedSpan of [true, false]) {
      const semantics = { resetOnRound, observeForcedSpan };
      const actor: string[] = [],
        rollout: string[] = [];
      const logits = new Float32Array(MACRO_COUNT);
      logits[28] = 1;
      const backend: InferenceBackend = {
        reset: () => actor.push('reset'),
        infer: (input) => {
          actor.push(input.tokens.join());
          return { macroLogits: logits, delayLogits: new Float32Array(DELAY_COUNT) };
        },
      };
      const agent = new NeuralFrameAgent(backend, { layout, semantics });
      agent.reset(context);
      let finalFrame: FrameView | undefined;
      let frames = 0,
        forced = 0,
        decisions = 0;
      const env = new MacroEnv({
        data,
        layout,
        semantics,
        horizon: 1800,
        gamma: 1,
        opponent: await buildOpponent({ type: 'noop' }),
        recurrent: {
          reset: () => rollout.push('reset'),
          observe: (input, locked) => {
            rollout.push(input.tokens.join());
            if (locked) forced++;
            else decisions++;
          },
        },
        observers: [
          {
            onFrame({ before, after, inputs }) {
              finalFrame = after;
              assert.equal(agent.step(before), inputs[0]);
              frames++;
            },
          },
        ],
      });
      let decision: Decision = env.reset({ kind: 'drill', initial, seed: 1 });
      const round = decision.round;
      for (let i = 0; i < 30 && decision.round === round; i++) {
        const macroId = decision.masks.macroMask[28] ? 28 : decision.masks.macroMask.indexOf(1);
        const t = env.step({ macroId, delayBucket: 0 });
        assert.equal(t.finalObservation, null);
        decision = t.next;
      }
      assert.notEqual(decision.round, round);
      assert.equal(decision.resetRecurrent, resetOnRound);
      assert.equal(rollout.filter((v) => v === 'reset').length, resetOnRound ? 2 : 1);
      assert.equal(forced, observeForcedSpan ? frames + 1 - decisions : 0);
      assert.ok(frames > decisions);
      // Consume the first decision of the next round on both paths.
      assert.ok(finalFrame);
      agent.step(finalFrame);
      assert.deepEqual(actor, rollout);
    }
});
test('agents use only lower layers', () =>
  checkImports('agents', ['battle', 'features', 'macro', 'contracts', 'metrics']));
