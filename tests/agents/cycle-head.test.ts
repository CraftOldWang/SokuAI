import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, startMatch, loadMatchData } from '../../battle/engine.ts';
import { context, drawCard } from '../../battle/queries/replay.ts';
import { createBattleView } from '../../battle/view.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { INPUT_BITS } from '../../battle/constants/common.ts';
import { MacroController } from '../../agents/neural/macro-controller.ts';
import { NeuralFrameAgent } from '../../agents/neural/neural-agent.ts';
import { CYCLE_HAND, MACRO_COUNT, DELAY_COUNT } from '../../macro/vocabulary.ts';
import { encodePacket, decodePacket } from '../../env/workers/protocol.ts';
import { realizedEvent } from '../../ml/datasets/export-macro-dataset.ts';

const data = await loadMatchData();
const ctx = { data, side: 0 as const, charId: 5, seed: 12 };
function match() {
  const s = startMatch(data);
  s.players[0].hand.cards = [
    { id: 101, cost: 1 },
    { id: 202, cost: 2 },
    { id: 203, cost: 2 },
  ];
  const runtime = new LocalSimulatorRuntime(s, data);
  return { runtime, view: () => ({ ...runtime.getView(), state: runtime.borrowFrameState() }) };
}

for (const planner of ['static', 'forecast'] as const) {
  test('cycle and move on one tick, release on the next — ' + planner, () => {
    const { runtime, view } = match();
    const c = new MacroController(ctx, {
      youmuPlannerMode: planner,
      cycleHead: true,
      basicHoldCadence: 4,
    });
    const d = c.inspect(view())!;
    assert.ok(d.masks.macroMask[CYCLE_HAND]);
    for (const macroId of [11, 28, 51, 52, 54]) {
      assert.throws(() => c.word({ macroId, delayBucket: 0, cycle: true }), /conditional cycle/);
    }
    const word = c.word({ macroId: 1, delayBucket: 0, cycle: true });
    assert.equal(word, INPUT_BITS.FORWARD | INPUT_BITS.CHANGE_CARD);
    runtime.step(word, 0);
    assert.deepEqual(
      view().state.players[0].hand.cards.map((x) => x.id),
      [202, 203, 101],
    );
    assert.equal(c.inspect(view()), undefined);
    assert.equal(c.word(), INPUT_BITS.FORWARD);
  });
}

test('conditional policy suppresses primary 52, and keys the binary score by the chosen macro', () => {
  for (const cycle of [false, true]) {
    const { view } = match();
    const macroLogits = new Float32Array(MACRO_COUNT),
      cycleLogits = new Float32Array(MACRO_COUNT).fill(10);
    macroLogits[52] = 100;
    macroLogits[1] = 20;
    cycleLogits[1] = cycle ? 1 : -1;
    const agent = new NeuralFrameAgent(
      {
        reset() {},
        infer: () => ({ macroLogits, cycleLogits, delayLogits: new Float32Array(DELAY_COUNT) }),
      },
      { temperature: 0, cycleHead: true, youmuPlannerMode: 'static' },
    );
    agent.reset(ctx);
    assert.equal(agent.step(view()), INPUT_BITS.FORWARD | (cycle ? INPUT_BITS.CHANGE_CARD : 0));
  }
});

test('primary-choice ablation emits a real key for an unavailable move without suppressing its attempt', () => {
  const { view } = match();
  const opt = { cycleHead: true, youmuPlannerMode: 'static' as const };
  const original = new MacroController(ctx, opt);
  const experiment = new MacroController(ctx, { ...opt, unmaskPrimary: true });
  const frame = view();
  const old = original.inspect(frame)!;
  const d = experiment.inspect(frame)!;
  assert.equal(old.masks.macroMask[33], 0); // ground j.8A
  assert.deepEqual(d.plannedMask, old.masks.macroMask);
  assert.equal(d.masks.macroMask[33], 1);
  assert.equal(d.masks.delayMask[33], 1);
  assert.equal(d.masks.macroMask[52], old.masks.macroMask[52]);
  assert.throws(() => original.word({ macroId: 33, delayBucket: 0 }), /Illegal macro/);
  assert.equal(experiment.word({ macroId: 33, delayBucket: 0 }), INPUT_BITS.A | INPUT_BITS.UP);
  assert.throws(() => new MacroController(ctx, { unmaskPrimary: true }), /static conditional/);
});

test('unavailable 623C still sends the direction prefix and C on separate frames', () => {
  const { runtime, view } = match();
  const frame = view();
  frame.state.players[0].spirit = 0;
  const c = new MacroController(ctx, {
    cycleHead: true,
    youmuPlannerMode: 'static',
    unmaskPrimary: true,
  });
  const d = c.inspect(frame)!;
  assert.equal(d.plannedMask![46], 0);
  const words = [c.word({ macroId: 46, delayBucket: 0, cycle: true })];
  for (let i = 0; i < 2; i++) {
    runtime.step(words.at(-1)!, 0);
    assert.equal(c.inspect(view()), undefined);
    words.push(c.word());
  }
  assert.deepEqual(words, [264, 2, 74]);
});

test('an A press consumed by cycling is never labelled as a successful attack', () => {
  const { view, runtime } = match();
  const old = structuredClone(view().state.players[0]);
  runtime.step(INPUT_BITS.A | INPUT_BITS.CHANGE_CARD, 0);
  const after = view().state.players[0];
  assert.equal(realizedEvent(old, after, true, true)?.macro, 52);
  assert.equal(realizedEvent(old, after, true, true, true), null);
  const c = new MacroController(ctx, { cycleHead: true, youmuPlannerMode: 'static' });
  const next = c.inspect(view());
  assert.ok(!next?.masks.macroMask[CYCLE_HAND]);
});

for (const planner of ['static', 'forecast'] as const) {
  test('623C commits through a simultaneous cycle on its direction prefix — ' + planner, () => {
    const { view, runtime } = match();
    const c = new MacroController(ctx, {
      cycleHead: true,
      youmuPlannerMode: planner,
      basicHoldCadence: 4,
    });
    const words = [];
    for (let tick = 0; tick < 3; tick++) {
      const d = c.inspect(view());
      if (tick === 0) assert.ok(d?.masks.macroMask[46] && d.masks.macroMask[52]);
      const word = c.word(tick === 0 ? { macroId: 46, delayBucket: 0, cycle: true } : undefined);
      words.push(word);
      runtime.step(word, 0);
    }
    assert.deepEqual(words, [264, 2, 74]);
    assert.equal(view().state.players[0].actionId, 521);
    assert.equal(view().state.players[0].hand.cards[0].id, 202);
  });
}

for (const planner of ['static', 'forecast'] as const) {
  test('cycle twice during 623C, then cancel into the third card — ' + planner, () => {
    let state = startMatch(data);
    const p = state.players[0];
    p.positionX = 600;
    state.players[1].positionX = 648;
    p.deck = [101, 108, 202, 12, 12];
    for (let i = 0; i < 5; i++) assert.ok(drawCard(context(state, data, {}), p));
    const controller = new MacroController(ctx, {
      cycleHead: true,
      youmuPlannerMode: planner,
      basicHoldCadence: 4,
    });
    const presses: number[] = [];
    for (let frame = 0; frame < 60; frame++) {
      const d = controller.inspect({ ...createBattleView(state), state });
      const top = state.players[0].hand.cards[0]?.id;
      const macroId = frame === 0 ? 46 : top === 202 && d?.masks.macroMask[51] ? 51 : 0;
      const cycle = !!(d?.masks.macroMask[52] && top !== 202 && macroId === 0);
      const bits = d?.masks.delayMask[macroId] ?? 1;
      const word = controller.word(
        d ? { macroId, cycle, delayBucket: Math.log2(bits & -bits) } : undefined,
      );
      if (word & INPUT_BITS.CHANGE_CARD) {
        assert.equal(state.players[0].actionId, 521);
        presses.push(frame);
      }
      state = advance(state, word, 0, data);
      if (state.players[0].actionId === 602) break;
    }
    assert.deepEqual(presses, [3, 5]);
    assert.equal(state.players[0].actionId, 602);
  });
}

test('wire preserves regular buckets and the cycle flag', () => {
  const packet = {
    type: 'step' as const,
    workerId: 1,
    requestId: 2,
    actions: [
      { envId: 0, macroId: 46, delayBucket: 5, cycle: true },
      { envId: 1, macroId: 51, delayBucket: 0 },
    ],
  };
  assert.deepEqual(decodePacket(encodePacket(packet)), packet);
});
