import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { installSimulatorSpy } from '../../tools/static-mask-spy.ts';

test('recipe learner and frozen Youmu both observe, decide and execute without simulation', async (t) => {
  const spy = installSimulatorSpy();
  t.after(() => spy.dispose());
  const { loadMatchData, startMatch } = await import('../../battle/engine.ts');
  const { LocalSimulatorRuntime } = await import('../../battle/runtime.ts');
  const { createAgent, decodeModel } = await import('../../agents/neural/policy.ts');
  const { MacroController } = await import('../../agents/neural/macro-controller.ts');
  const { modelFingerprints } = await import('../../contracts/index.ts');
  const { createLayout, route2BlockIds } = await import('../../features/index.ts');
  const { buildOpponent } = await import('../../env/opponents.ts');
  const { persistentMyon } = await import('../../macro/mechanics/myon.ts');
  const dir = await mkdtemp(join(tmpdir(), 'youmu-static-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const legacy = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const weights: Record<string, number[]> = legacy.weights;
  weights['macro_head.bias'][39] = 100; // 6C produces the travelling Myon.
  const layout = createLayout(['self', 'myon']);
  const source = {
    arch: 'gru_macro',
    weights: { ...legacy.weights, 'enc.0.weight': matrix(7, layout.denseDim) },
    hiddenDim: legacy.hiddenDim,
    fingerprints: modelFingerprints(),
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: true },
      embeddings: [],
    },
  };
  const data = await loadMatchData();
  const policy = await decodeModel(source);
  const context = { data, side: 0 as const, charId: 5, seed: 7 };
  const baseline = new MacroController(context, { layout });
  const first = startMatch(data);
  const initial = new LocalSimulatorRuntime(first, data);
  const decision = baseline.inspect({ ...initial.getView(), state: first });
  assert.ok(decision);
  assert.equal(decision.masks.plans, undefined);

  for (const [name, rival] of [
    ['v4', legacy],
    ['selfplay', source],
  ] as const) {
    const modelPath = join(dir, name + '.json');
    await writeFile(modelPath, JSON.stringify(rival));
    const match = new LocalSimulatorRuntime(startMatch(data), data);
    let committed = 0;
    const learner = createAgent(policy, {
      data,
      side: 0,
      rng: Math.random,
      temp: 0,
      youmuPlannerMode: 'static',
      onMacro(_side, _state, macro, _delay, masks) {
        assert.ok(masks?.plans?.[macro]);
      },
      onMacroOutcome(_side, _state, outcome) {
        if (outcome.committed) committed++;
      },
    });
    const opponent = await buildOpponent({ type: 'neural', modelPath, youmuPlannerMode: 'static' });
    opponent.reset({ ...context, side: 1 });
    let busy = false;
    for (let frame = 0; frame < 70; frame++) {
      const state = match.borrowFrameState();
      const view = { ...match.getView(), state };
      busy ||= persistentMyon(state, 0)?.sequenceId === 3;
      const a = spy.watch(() => learner.word(state));
      const b = spy.watch(() => opponent.step(view));
      if (!frame) assert.deepEqual([a, b], [72, 68]);
      match.step(a, b);
    }
    assert.ok(busy);
    assert.ok(learner.macroDecisions > 1);
    assert.ok(committed > 0);
  }
  // Exercise the production layout on states that previously entered the
  // Generic guard/card timeline or walked a cloned spell to completion.
  const { setForecastAction } = await import('../../battle/forecast/index.ts');
  const { replayStepper } = await import('../../battle/engine.ts');
  for (const action of [151, 158, 602, 605, 330, 0]) {
    const state = startMatch(data);
    const p = state.players[0];
    if (action === 158) p.positionY = 240;
    setForecastAction(state, data, 0, action);
    if (action === 330) p.collisionType = 1;
    const step = replayStepper(state, data);
    if (action === 602 || action === 605) step(0, 0);
    p.hand.cards = [
      { id: 101, cost: 1 },
      { id: 202, cost: 2 },
    ];
    const runtime = new LocalSimulatorRuntime(state, data);
    const controller = new MacroController(context, {
      layout: createLayout(route2BlockIds),
      youmuPlannerMode: 'static',
    });
    const view = { ...runtime.getView(), state };
    spy.watch(() => {
      const d = controller.inspect(view);
      controller.finalObservation(view);
      if (!d) return;
      const macroId = action === 151 || action === 158 ? 23 : action === 0 ? 54 : 0;
      assert.ok(d.masks.plans?.[macroId]?.[0]);
      controller.word({ macroId, delayBucket: 0 });
    });
  }
  assert.deepEqual(
    Object.entries(spy.counts).filter(([, count]) => count),
    [],
  );
  // Positive control for the hidden observation forecast on a real 6C.
  initial.step(72, 0);
  for (let i = 0; i < 40 && persistentMyon(first, 0)?.sequenceId !== 3; i++) initial.step(0, 0);
  assert.equal(persistentMyon(first, 0)?.sequenceId, 3);
  spy.watch(() => baseline.observation({ ...initial.getView(), state: first }));
  assert.ok(spy.counts['state.ts:cloneBattleState'] > 0);
  assert.ok(spy.counts['forecast/index.ts:replayStepper'] > 0);
});
