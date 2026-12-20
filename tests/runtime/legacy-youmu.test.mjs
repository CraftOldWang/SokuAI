import { migratedActor } from '../helpers/migrated-actor.ts';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { createAgent, decodeModel, loadModel, makeRng } from '../../agents/neural/policy.ts';
import { loadMatchData, replayStepper, startMatch } from '../../battle/engine.ts';
import { fighting, initialize } from '../../battle/queries/replay.ts';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';

import { FeatureWriter, createLayout } from '../../features/index.ts';
import { extractSelfFeaturesV2, extractEnvFeaturesV2, SELF_DIM_V2 } from '../../features/frame.ts';
import { extractMacroExtraFeatures, createMacroExecutor } from '../../features/youmu.ts';
import { persistentMyon } from '../../macro/mechanics/myon.ts';
import { recurrentFixture, matrix, fixture } from '../helpers/policy-fixtures.mjs';

test('legacy self and environment retain training ranges while recipe blocks stay bounded', async () => {
  const data = await loadMatchData(5, 2);
  const state = startMatch(data, 5, 7, 14, 2);
  const [self, opp] = state.players;
  self.actionId = 97;
  new DataView(self.mem.buffer, self.mem.byteOffset).setInt16(2000, -1200, true);
  self.untech = 240;
  opp.untech = 300;
  self.currentFrame = 1200;
  Object.assign(persistentMyon(state, 0), { sequenceId: 2, currentFrame: 1350, hitstop: 269 });
  for (const version of [{ v4: true }, { v5: true }]) {
    const values = [
      ...extractSelfFeaturesV2(state, 0, data),
      ...extractMacroExtraFeatures(state, 0, { data, ...version }),
    ];
    assert.deepEqual(
      [14, 16, 76, 90, 91].map((i) => values[i]),
      [4, 20, -600, 15, 3],
    );
    assert.equal(extractEnvFeaturesV2(state, 0, data)[10], 5);
  }
  const writer = new FeatureWriter(createLayout(['macro-context', 'myon']));
  const { dense } = writer.write({ state, side: 0, data });
  assert.deepEqual(
    [76, 90, 91].map((i) => dense[i - SELF_DIM_V2]),
    [0, 2, 2],
  );
});

test('legacy WAIT spends four active ticks after hitstop, recipe WAIT spends one elapsed frame', async () => {
  const data = await loadMatchData(5, 2);
  const state = startMatch(data, 5, 7, 14, 2);
  state.players[0].hitstop = 5;
  const tick = replayStepper(state, data);
  const legacy = createMacroExecutor({
    side: 0,
    data,
    v5: true,
    holdCadence: 4,
    basicHoldCadence: 4,
    legacyActiveHold: true,
  });
  const recipe = createMacroExecutor({ side: 0, data, v5: true });
  legacy.startMacro(state, 0);
  recipe.startMacro(state, 0);
  assert.equal(recipe.nextWord(state), 0);
  for (let frame = 0; frame < 9; frame++) {
    assert.equal(legacy.needsDecision(state), false);
    tick(legacy.nextWord(state), 0);
    if (frame === 0) assert.ok(recipe.needsDecision(state));
  }
  assert.ok(legacy.needsDecision(state));
  assert.equal(legacy.lastOutcome().elapsedFrames, 9);
});

test('legacy defense defaults follow feature version and an explicit override reaches planner and executor', async () => {
  const data = await loadMatchData(5, 2);
  const model = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const v4 = await decodeModel(model);
  assert.equal(v4.defensePlanVersion, 1);
  const v5 = await decodeModel({
    ...model,
    ...fixture(142, 215),
    oppVocab: model.oppVocab,
    featureVersion: 5,
    macroSchema: 'youmu-allchar-macro-v5',
    weights: { ...model.weights, 'enc.0.weight': matrix(7, 142 + 215 + 48 + 80) },
  });
  assert.equal(v5.defensePlanVersion, 2);
  const seen = [];
  const runtime = v4.macroRuntime;
  const agent = createAgent(
    {
      ...v4,
      macroRuntime: {
        ...runtime,
        createMacroExecutor(options) {
          assert.equal(options.legacyActiveHold, true);
          seen.push(options.defensePlanVersion);
          return runtime.createMacroExecutor(options);
        },
        extractMacroMasks(state, side, options) {
          seen.push(options.defensePlanVersion);
          return runtime.extractMacroMasks(state, side, options);
        },
      },
    },
    { data, side: 0, defensePlanVersion: 2, rng: makeRng(1) },
  );
  agent.word(startMatch(data, 5, 7, 14, 2));
  assert.deepEqual(seen, [2, 2]);
});

for (const [id, version, rival, expected, defense] of [
  [37, '4_3', 'v2_final', 6633, 1],
  [55, '5_3', 'v3_4_normal', 10886, 2],
]) {
  const model = 'models/youmu_ppo_macro_v' + version + '_final.json';
  const file =
    'showcases/' + id + '_ppo_macro_v' + version + '_vs_sakuya_macro_' + rival + '_bo3_deck20.rep';
  test(
    'showcase #' + id + ' reproduces all ' + expected + ' fighting frames with zero P1 input diffs',
    async (t) => {
      for (const path of [file, model]) if (!existsSync(path)) return t.skip('Missing ' + path);
      const policy = await loadModel(migratedActor(model));
      assert.equal(policy.defensePlanVersion, defense);
      const replay = parseReplayBinary(readFileSync(file));
      const data = await loadMatchData(5, 2);
      const state = initialize(replay, data, {});
      const tick = replayStepper(state, data);
      let agent,
        rounds = 0,
        frames = 0,
        diffs = 0,
        first;
      while (state.inputIndex < replay.frameCount) {
        assert.ok(state.frame < replay.frameCount + 3000, 'replay stalled');
        const i = state.inputIndex;
        const p1 = replay.player1.inputWords[i];
        if (state.matchState === fighting) {
          if (!agent) {
            const seed = replay.randomSeed + rounds++ * 1000;
            agent = createAgent(policy, { data, side: 0, temp: 0.6, rng: makeRng(seed * 9973) });
          }
          const actual = agent.word({ ...state }) & 0xffff;
          if (actual !== p1) {
            diffs++;
            first ??= { i, actual, p1, rounds };
          }
          frames++;
        } else agent = undefined;
        // Always advance with recorded inputs so an error cannot change later observations.
        tick(p1, replay.player2.inputWords[i]);
      }
      t.diagnostic(JSON.stringify({ frames, rounds, diffs, first }));
      assert.equal(frames, expected);
      assert.equal(diffs, 0);
    },
  );
}
