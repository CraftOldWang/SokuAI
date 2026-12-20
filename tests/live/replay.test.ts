import { migratedActor } from '../helpers/migrated-actor.ts';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { MacroAction } from '../../agents/neural/macro-controller.ts';
import type { HitHistorySnapshot } from '../../battle/queries/index.ts';
import { installSimulatorSpy } from '../../tools/static-mask-spy.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';

const model = fileURLToPath(
  new URL('../../output/route2/runs/youmu_ppo_r2v2_p2/youmu_ppo_r2v2_u400.json', import.meta.url),
);
const replays = [
  '59_ppo_macro_v5_3_vs_youmu_v5_1_u420_bo3_deck20.rep',
  '54_ppo_macro_v5_3_vs_reimu_macro_v3_4_normal_bo3_deck20.rep',
];

test('Wire v4 replay parity with static Route 2, from packet bytes to Input bytes', async (t) => {
  // Hook before importing the battle facade or any of its consumers.
  const spy = installSimulatorSpy();
  t.after(() => spy.dispose());
  const { loadMatchData, initializeReplay } = await import('../../battle/engine.ts');
  const { LocalSimulatorRuntime } = await import('../../battle/runtime.ts');
  const { hitHistory } = await import('../../battle/queries/index.ts');
  const { parseReplayBinary } = await import('../../ml/datasets/replay-io.ts');
  const { replayTick } = await import('./replay.ts');
  const { encodeTick, decodeTick, encodeInput } = await import('../../battle/live/wire.ts');
  const { createAgent, loadModel, decodeModel } = await import('../../agents/neural/policy.ts');
  const { LiveRunner } = await import('../../agents/neural/live.ts');
  const { FeatureWriter, createLayout, route2BlockIds } = await import('../../features/index.ts');
  const {
    createCancelClock,
    extractBattleFacts,
    planYoumuStaticFromState,
    planYoumuStatic,
    DELAY_BUCKETS,
  } = await import('../../macro/index.ts');
  const { modelFingerprints } = await import('../../contracts/index.ts');
  const layout = createLayout(route2BlockIds);
  assert.deepEqual([layout.denseDim, layout.tokenDim, layout.entityCapacity], [471, 32, 16]);
  // Local training artifacts are optional. A shared 1D embedding still exercises
  // every token, validity flag and dense feature on machines without U400.
  async function syntheticActor(basicHoldCadence?: number) {
    const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
    return decodeModel({
      arch: 'gru_macro',
      weights: {
        ...fixture.weights,
        'enc.0.weight': matrix(7, layout.denseDim + layout.tokenDim + layout.entityCapacity),
        shared: Array.from({ length: 40961 }, (_, i) => (i % 11) / 11),
      },
      hiddenDim: fixture.hiddenDim,
      fingerprints: modelFingerprints(),
      recipe: {
        basicHoldCadence,
        blockIds: layout.blockIds,
        layoutFingerprint: layout.fingerprint,
        macroMode: 'youmu',
        embeddings: Array.from({ length: layout.tokenDim }, () => ({ table: 'shared' })),
        recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
      },
    });
  }
  const actual = existsSync(model);
  const policy = actual ? await loadModel(migratedActor(model)) : await syntheticActor();
  const times: number[] = [];
  const overBudget: { replay: string; frame: number; ms: number }[] = [];
  let maxDiff = 0,
    decisions = 0,
    hits = 0,
    counters = 0,
    ambiguous = 0;
  const matches = { dense: 0, tokens: 0, validity: 0, macro: 0, delay: 0, action: 0, input: 0 };
  const indices = new Set<number>();
  const settings = { v3: true, v4: true, v5: true, actionable: true };
  for (const file of replays) {
    const replay = parseReplayBinary(
      await readFile(new URL('../../showcases/' + file, import.meta.url)),
    );
    const data = await loadMatchData(replay.player1.character.id, replay.player2.character.id);
    const state = initializeReplay(replay, data, {});
    const runtime = new LocalSimulatorRuntime(state, data);
    const side = 0;
    function pair(actor: typeof policy, version: string) {
      const runner = spy.watch(() => new LiveRunner(actor, data, side));
      // Same pre-connection warm-up as the CLI. Still time every real packet,
      // including the first decision after clearing the recurrent state.
      spy.watch(() => runner.warmUp());
      const actions: MacroAction[] = [];
      const agent = createAgent(actor, {
        data,
        side,
        temp: 0,
        rng: Math.random,
        youmuPlannerMode: 'static',
        onMacro(_side, _state, macroId, delay) {
          actions.push({ macroId, delayBucket: DELAY_BUCKETS.indexOf(delay) });
        },
      });
      return { version, runner, actions, agent };
    }
    const { runner: live, agent: direct, actions } = pair(policy, actual ? 'R2v2 U400' : 'fixture');
    // Exercise both production legacy extractors and the fallback actor on
    // the same bytes, outside of the U400 timings.
    const extra: ReturnType<typeof pair>[] = [];
    if (file === replays[0]) {
      extra.push(pair(await syntheticActor(4), 'cadence 4'));
      for (const version of ['v4_3', 'v5_3', 'fixture']) {
        const path = fileURLToPath(
          new URL('../../models/youmu_ppo_macro_' + version + '_final.json', import.meta.url),
        );
        if (version === 'fixture' ? !actual : !existsSync(path)) continue;
        const actor =
          version === 'fixture' ? await syntheticActor() : await loadModel(migratedActor(path));
        extra.push(pair(actor, version));
      }
    }
    const reference = new FeatureWriter(layout),
      observed = new FeatureWriter(layout);
    const referenceClock = createCancelClock(),
      observedClock = createCancelClock();
    let history: HitHistorySnapshot | undefined;
    let frame = 0;
    while (frame < 720) {
      const i = state.inputIndex;
      assert.ok(
        state.frame < 2000 && i < replay.frameCount,
        'replay ended before 720 combat frames',
      );
      const { events } = runtime.step(replay.player1.inputWords[i], replay.player2.inputWords[i]);
      if (state.matchState !== 2) continue;
      history = hitHistory(state, history, events);
      const bytes = encodeTick(replayTick(state, data, frame));
      const { result, packet } = spy.watch(() => {
        const start = performance.now();
        const result = live.step(decodeTick(bytes));
        const packet = encodeInput(frame, result.input);
        const ms = performance.now() - start;
        times.push(ms);
        if (ms >= 16.6) overBudget.push({ replay: file, frame, ms });
        return { result, packet };
      });
      const { view } = result;
      assert.ok(view);
      for (const { version, runner, actions, agent } of extra) {
        const check = spy.watch(() => runner.step(decodeTick(bytes)));
        assert.equal(
          check.word,
          agent.word(state, state.frame, history),
          version + ' word at ' + frame,
        );
        assert.deepEqual(check.action, actions.pop(), version + ' action at ' + frame);
      }
      for (const event of events) {
        if (event.kind !== 'hit_landed') continue;
        hits++;
        counters += +event.isCounter;
        ambiguous += +(view.lastHitCounter[event.attacker] === null);
      }
      const word = direct.word(state, state.frame, history);
      const action = actions.pop();
      if (action) decisions++;
      matches.action += +(
        action?.macroId === result.action?.macroId &&
        action?.delayBucket === result.action?.delayBucket
      );
      const x = packet.readInt8(16),
        y = packet.readInt8(17);
      const fromPacket =
        (x < 0 ? 4 : x > 0 ? 8 : 0) | (y < 0 ? 1 : y > 0 ? 2 : 0) | (packet[18] << 4);
      matches.input += +(word === result.word && word === fromPacket);
      const a = reference.write({
        state,
        side,
        data,
        hitHistory: history,
        youmuPlannerMode: 'static',
        cancelContactAge: referenceClock(state, side),
      });
      const b = spy.watch(() =>
        observed.write(view.observationInput(side, observedClock(view.state, side))),
      );
      let exact = true;
      for (let j = 0; j < a.dense.length; j++) {
        const diff = Math.abs(a.dense[j] - b.dense[j]);
        if (diff !== 0) {
          indices.add(j);
          exact = false;
        }
        maxDiff = Math.max(maxDiff, diff);
      }
      matches.dense += +exact;
      matches.tokens += +a.tokens.every((v, i) => v === b.tokens[i]);
      matches.validity += +a.validityMask.every((v, i) => v === b.validityMask[i]);
      const expected = planYoumuStaticFromState(state, side, data, settings);
      const facts = spy.watch(() => view.plannerFacts(side));
      assert.deepEqual(
        facts,
        extractBattleFacts(state, side, data),
        file + ' planner facts at ' + frame,
      );
      const masks = spy.watch(() => planYoumuStatic(facts, data, settings));
      assert.equal(masks.macroMask.length, 55);
      assert.ok(masks.delayMask instanceof Uint16Array);
      assert.equal(masks.delayMask.length, 55);
      matches.macro += +expected.macroMask.every((v, i) => v === masks.macroMask[i]);
      matches.delay += +expected.delayMask.every((v, i) => v === masks.delayMask[i]);
      frame++;
    }
    for (const { version } of extra)
      t.diagnostic(version + ' action/word parity ' + frame + '/' + frame);
  }
  times.sort((a, b) => a - b);
  const latency = [50, 95, 99].map((p) =>
    Number(times[Math.ceil((times.length * p) / 100) - 1].toFixed(3)),
  );
  t.diagnostic(
    JSON.stringify({
      actor: actual ? 'R2v2 U400' : 'fixture',
      frames: times.length,
      matches,
      maxDiff,
      indices: [...indices],
      decisions,
      hits,
      counters,
      ambiguous,
      latency,
      overBudget,
      simulatorCalls: Object.values(spy.counts).reduce((total, n) => total + n, 0),
    }),
  );
  assert.deepEqual(
    Object.entries(spy.counts).filter(([, n]) => n),
    [],
  );
  assert.ok(decisions > 0 && hits > 0 && counters > 0 && ambiguous > 0);
  for (const [name, count] of Object.entries(matches)) assert.equal(count, times.length, name);
  assert.equal(maxDiff, 0);
  assert.ok(latency[2] < 16.6, 'decode through input encode p99 exceeds 60 Hz budget');
});
