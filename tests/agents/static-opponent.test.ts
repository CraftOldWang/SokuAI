import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { installSimulatorSpy } from '../../tools/static-mask-spy.ts';

test('the frozen v3 rival factory opts into a zero-simulation decision path', async (t) => {
  const spy = installSimulatorSpy();
  t.after(() => spy.dispose());
  const { loadMatchData, startMatch } = await import('../../battle/engine.ts');
  const { createBattleView } = await import('../../battle/view.ts');
  const { LocalSimulatorRuntime } = await import('../../battle/runtime.ts');
  const { buildOpponent } = await import('../../env/opponents.ts');
  const { CARD_ONLY_CADENCE } = await import('../../macro/vocabulary.ts');
  const dir = await mkdtemp(join(tmpdir(), 'static-rival-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const modelPath = join(dir, 'reimu.json');
  const model = recurrentFixture({ cards: true, charId: 0 });
  const weights: Record<string, number[]> = model.weights;
  weights['macro_head.bias'][28] = 100;
  await writeFile(modelPath, JSON.stringify({ ...model, skipForcedObservation: true }));
  const data = await loadMatchData(5, 0);
  const context = { data, side: 1 as const, charId: 0, seed: 7 };
  const options = { type: 'neural' as const, modelPath, opponentTemperature: 0 };
  const profiler = { p2MaskMs: 0, p2NnMs: 0 };
  const rival = await buildOpponent({
    ...options,
    opponentPlannerMode: 'static',
    options: { profiler },
  });
  const match = new LocalSimulatorRuntime(startMatch(data, 5, 7, 14, 0), data);
  const step = () => {
    const state = match.borrowFrameState();
    const view = { ...createBattleView(state), state };
    return spy.watch(() => rival.step(view));
  };
  rival.reset(context);
  for (let frame = 0; frame < 20; frame++) {
    const word = step();
    if (frame === 0) assert.equal(word, 16);
    match.step(0, word);
  }
  const fighter = match.borrowFrameState().players[1];
  fighter.actionId = 300;
  fighter.currentFrame = CARD_ONLY_CADENCE;
  fighter.poseCancellable = false;
  fighter.poseHighJumpCancellable = false;
  fighter.collisionType = 0;
  fighter.hand.cards = [
    { id: 0, cost: 1 },
    { id: 1, cost: 1 },
  ];
  rival.reset(context);
  step();
  assert.ok(profiler.p2MaskMs > 0);
  assert.ok(profiler.p2NnMs > 0);
  assert.deepEqual(
    Object.entries(spy.counts).filter(([, calls]) => calls > 0),
    [],
  );

  const forecast = await buildOpponent(options);
  const fresh = startMatch(data, 5, 7, 14, 0);
  const view = { ...createBattleView(fresh), state: fresh };
  forecast.reset(context);
  assert.equal(
    spy.watch(() => forecast.step(view)),
    16,
  );
  assert.ok(spy.counts['forecast/index.ts:advance'] > 0);
});

test('changing only the Generic opponent planner leaves frozen Youmu on forecast', async (t) => {
  const { loadMatchData, startMatch } = await import('../../battle/engine.ts');
  const { LocalSimulatorRuntime } = await import('../../battle/runtime.ts');
  const { buildFrozenOpponent } = await import('../../env/opponents.ts');
  const dir = await mkdtemp(join(tmpdir(), 'youmu-planner-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const modelPath = join(dir, 'youmu.json');
  await writeFile(
    modelPath,
    JSON.stringify(recurrentFixture({ kind: 'youmu', cards: true, charId: 5 })),
  );
  const { opponent: forecast } = await buildFrozenOpponent(modelPath, { temperature: 0.55 });
  const { opponent: requestedStatic } = await buildFrozenOpponent(modelPath, {
    temperature: 0.55,
    opponentPlannerMode: 'static',
  });
  const data = await loadMatchData();
  const context = { data, side: 0 as const, charId: 5, seed: 7 };
  const match = new LocalSimulatorRuntime(startMatch(data), data);
  forecast.reset(context);
  requestedStatic.reset(context);
  for (let frame = 0; frame < 40; frame++) {
    const view = { ...match.getView(), state: match.borrowFrameState() };
    const word = forecast.step(view);
    assert.equal(requestedStatic.step(view), word);
    match.step(word, 0);
  }
});
