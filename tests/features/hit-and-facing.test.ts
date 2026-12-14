import assert from 'node:assert/strict';
import test from 'node:test';
import type { FrameAgent } from '../../agents/frame-agent.ts';
import { MacroController } from '../../agents/neural/macro-controller.ts';
import { INPUT_BITS } from '../../battle/constants/common.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { cloneBattleState } from '../../battle/state.ts';
import type { PlayerState, Side } from '../../battle/types.ts';
import { extractEnvFeaturesV2 } from '../../features/frame.ts';
import { Episode } from '../../env/episode.ts';
import { runMatch } from '../../env/match.ts';
import { createLayout, FeatureWriter, route2BlockIds } from '../../features/index.ts';
import {
  createYoumuMacroExecutor,
  extractYoumuMacroMasks,
  forcedSpan,
  hasYoumuMacroDecision,
  inverse,
  tapeFor,
} from '../../macro/index.ts';
import { realizedEvent } from '../../ml/datasets/export-macro-dataset.ts';

const data = await loadMatchData(5, 5);
const { RIGHT, UP, A, B, C, D } = INPUT_BITS;
const layout = createLayout(route2BlockIds);

for (const combat of [true, false]) {
  test(
    'BC lookahead and live observations agree for both seats during ' +
      (combat ? 'a counter combo' : 'a Flight crossup'),
    async () => {
      const state = startMatch(data);
      state.players[0].positionX = combat ? 1185 : 600;
      state.players[1].positionX = combat ? 1225 : 690;
      const length = combat ? 130 : 70;
      const start = state.inputIndex;
      const frameCount = start + length;
      const inputs = [new Uint16Array(frameCount), new Uint16Array(frameCount)];
      if (combat) {
        inputs[0][start] = RIGHT | A;
        inputs[1][start] = B;
        inputs[0][start + 16] = RIGHT | C;
      } else {
        inputs[0][start] = UP;
        inputs[0].fill(RIGHT | D, start + 10, start + 34);
      }
      const replay = {
        frameCount,
        player1: { inputWords: inputs[0] },
        player2: { inputWords: inputs[1] },
      };
      const live: Float32Array[][] = [[], []];
      function player(side: Side): FrameAgent {
        let controller: MacroController;
        return {
          id: 'replay',
          reset(context) {
            controller = new MacroController(context, { layout });
          },
          step(view) {
            live[side].push(controller.observation(view).dense.slice(-18));
            return inputs[side][view.inputIndex];
          },
        };
      }
      await runMatch({
        data,
        seed: 7,
        runtime: new LocalSimulatorRuntime(cloneBattleState(state), data),
        maxFrames: length,
        agents: [player(0), player(1)],
      });
      if (combat) {
        assert.deepEqual([...live[0][15].slice(0, 4)], [0, 0, 0, 0]);
        assert.deepEqual([...live[0][16].slice(0, 4)], [1, 1, 0, 0]);
        assert.deepEqual([...live[1][16].slice(0, 4)], [0, 0, 1, 1]);
        assert.deepEqual([...live[0][53].slice(0, 4)], [0, 1, 0, 0]);
        assert.deepEqual([...live[0][127].slice(0, 4)], [0, 0, 0, 0]);
      } else {
        assert.deepEqual([...live[0][29].slice(10, 12)], [0, 0]);
        assert.deepEqual([...live[0][30].slice(10, 12)], [1, 1]);
        assert.deepEqual([...live[0][35].slice(10, 12)], [0, 1]);
      }
      const writer = new FeatureWriter(createLayout(['hit-and-facing']));
      for (const side of [0, 1] as const) {
        const options = {
          data,
          side,
          actionable: true,
          v3: true,
          v4: true,
          v5: true,
          executor: createYoumuMacroExecutor,
          labelEvent: (before: PlayerState, after: PlayerState) =>
            realizedEvent(before, after, true, true),
        };
        const tape = tapeFor(state, replay, data, side, true, options);
        // Preload even the follow-up and landing before encoding the first frame.
        const initial = tape.hitHistory;
        assert.ok(tape.get(length));
        assert.equal(tape.hitHistory, initial);
        const spans = tapeFor(state, replay, data, side, true, options);
        for (let i = 0; i < length; i++) {
          const current = tape.get(0)!.state;
          assert.equal(current.inputIndex, start + i);
          if (spans.get(0)!.state.inputIndex === current.inputIndex) {
            const masks = extractYoumuMacroMasks(current, side, options);
            const label = hasYoumuMacroDecision(current, side, masks)
              ? inverse(spans, side, data, masks, true)
              : forcedSpan(spans, side, (s, id) =>
                  hasYoumuMacroDecision(s, id, extractYoumuMacroMasks(s, id, options)),
                );
            assert.deepEqual(spans.hitHistory, tape.hitHistory);
            spans.consume(label.dt);
          }
          const obs = writer.write({ state: current, data, side, hitHistory: tape.hitHistory });
          assert.deepEqual(obs.dense, live[side][i], 'side ' + side + ', tick ' + i);
          assert.ok(obs.dense.every((value) => Number.isFinite(value) && Math.abs(value) <= 1));
          tape.consume(1);
        }
        assert.deepEqual(spans.hitHistory, tape.hitHistory);
      }
      assert.equal(writer.rawNonfiniteBeforeSanitization, 0);
    },
  );
}

test('borrowed worker frames carry the counter through forced frames and truncation, then reset', () => {
  const initial = startMatch(data);
  initial.players[0].positionX = 1185;
  initial.players[1].positionX = 1225;
  const episode = new Episode({
    data,
    retainFrames: false,
    opponent: {
      id: 'counter-fixture',
      reset() {},
      step: (view) => (view.inputIndex === initial.inputIndex ? B : 0),
    },
    horizon: 53,
  });
  episode.reset({ kind: 'drill', initial, seed: 7 });
  const controller = new MacroController({ data, charId: 5, side: 0, seed: 7 }, { layout });
  for (let i = 0; i < 52; i++) {
    episode.step(i === 0 ? RIGHT | A : i === 16 ? RIGHT | C : 0);
    if (i === 15)
      assert.deepEqual([...controller.observation(episode.view).dense.slice(-18, -16)], [1, 1]);
  }
  const result = episode.step(0);
  assert.ok(result.truncated && result.finalObservation);
  assert.deepEqual(
    [...controller.finalObservation(result.finalObservation).dense.slice(-18, -16)],
    [0, 1],
  );
  assert.deepEqual([...controller.observation(result.observation).dense.slice(-18, -16)], [0, 0]);
});

test('D31 converts local opponent speed to observer coordinates only in recipe features', () => {
  const state = startMatch(data);
  const [self, opp] = state.players;
  const writer = new FeatureWriter(createLayout(['self', 'environment']));
  opp.speedX = -7;
  for (const direction of [-1, 1] as const)
    for (const facing of [-1, 1] as const) {
      self.direction = direction;
      opp.direction = facing;
      const { dense } = writer.write({ state, side: 0, data });
      assert.equal(dense[31], Math.fround((opp.speedX * facing * direction) / 20));
      assert.equal(
        extractEnvFeaturesV2(state, 0, data)[2],
        Math.fround((opp.speedX * direction) / 20),
      );
    }
});

test('BC inverse labels spend four active WAIT ticks after hitstop', () => {
  const state = startMatch(data);
  state.players[0].hitstop = 3;
  const frameCount = state.inputIndex + 14;
  const player = { inputWords: new Uint16Array(frameCount) };
  const options = {
    data,
    v5: true,
    basicHoldCadence: 4,
    executor: createYoumuMacroExecutor,
    labelEvent: (a: PlayerState, b: PlayerState) => realizedEvent(a, b, true, true),
  };
  const tape = tapeFor(
    state,
    { frameCount, player1: player, player2: player },
    data,
    0,
    true,
    options,
  );
  for (const dt of [7, 4]) {
    const masks = extractYoumuMacroMasks(tape.get(0)!.state, 0, options);
    const label = inverse(tape, 0, data, masks, true);
    assert.deepEqual([label.macro, label.reason, label.dt], [0, null, dt]);
    tape.consume(dt);
  }
});
