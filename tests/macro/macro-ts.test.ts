import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch, advance } from '../../battle/engine.ts';
import { setForecastAction } from '../../battle/forecast/index.ts';
import { loadActionContract } from '../../contracts/index.ts';
import {
  MACRO_NAMES,
  MACRO_COUNT,
  MACRO_OUTCOME,
  DELAY_BUCKETS,
  DEFAULT_HOLD_CADENCE,
  CARD_ONLY_CADENCE,
  createGenericMacroExecutor,
  createYoumuMacroExecutor,
  createYoumuDecisionPlans,
  extractYoumuMacroMasks,
  labelGenericDecision,
  forcedSpan,
  tapeFor,
  type MacroExecutor,
} from '../../macro/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
const data = await loadMatchData(5, 5);
test('action contract fixes names, outcome codes, cadences and delays', () => {
  const c = loadActionContract();
  assert.equal(MACRO_COUNT, 55);
  assert.deepEqual(MACRO_NAMES, c.macroNames);
  assert.deepEqual(MACRO_OUTCOME, c.outcomeCodes);
  assert.deepEqual(DELAY_BUCKETS, c.delayBuckets);
  assert.deepEqual(DELAY_BUCKETS, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
  assert.equal(DEFAULT_HOLD_CADENCE, c.defaultHoldCadence);
  assert.equal(CARD_ONLY_CADENCE, c.cardOnlyCadence);
});
test('both executors agree on hold cadence, normal input and receipt for both seats', () => {
  for (const side of [0, 1] as const)
    for (const macro of [0, 28]) {
      let state = startMatch(data);
      const executors: MacroExecutor[] = [
        createGenericMacroExecutor({ data, side }),
        createYoumuMacroExecutor({ data, side }),
      ];
      for (const e of executors) e.startMacro(state, macro);
      const ticks = macro === 0 ? loadActionContract().basicHoldCadence : 1;
      for (let i = 0; i < ticks; i++) {
        for (const e of executors) {
          assert.equal(e.needsDecision(state), false);
          assert.equal(e.nextWord(state), macro ? 16 : 0);
        }
        const word = executors[0].nextWord(state);
        state = advance(state, side ? 0 : word, side ? word : 0, data);
      }
      for (const e of executors) {
        assert.equal(e.needsDecision(state), true);
        assert.equal(e.outcomeCode(), MACRO_OUTCOME.completed);
        assert.equal(e.lastOutcome().elapsedFrames, ticks);
      }
    }
});
test('妖梦执行器只消费本帧本席位的计划，跨帧重新校验', () => {
  const state = startMatch(data);
  let reads = 0;
  const counted = {
    ...data,
    /** 统计规划阶段和启动阶段实际查询的动作表次数。 */
    actionSequences(...args: Parameters<typeof data.actionSequences>) {
      reads++;
      return data.actionSequences(...args);
    },
  };
  const options = {
    side: 0 as const,
    data: counted,
    v5: true,
    decisionPlans: createYoumuDecisionPlans(),
  };
  const masks = extractYoumuMacroMasks(state, 0, options);
  assert.ok(masks.delayMask[28] & 1);
  assert.ok(reads > 0);
  // 另一场对局会覆盖共享临时区，不应影响已交给控制器的计划。
  extractYoumuMacroMasks(state, 1, { data, v5: true });
  reads = 0;
  const executor = createYoumuMacroExecutor(options);
  executor.startMacro(state, 28, 0);
  assert.equal(reads, 0);
  assert.equal(executor.nextWord(state), 16);
  extractYoumuMacroMasks(state, 0, options);
  state.frame++;
  state.players[0].hp = 0;
  assert.throws(() => createYoumuMacroExecutor(options).startMacro(state, 28), /Illegal/);
});

test('妖梦取消窗口内每个合法延迟桶与单独规划的执行结果一致', () => {
  const state = startMatch(data);
  setForecastAction(state, data, 0, 330);
  state.players[0].collisionType = 2;
  const options = { data, side: 0 as const, v5: true };
  const decisionPlans = createYoumuDecisionPlans();
  const expected = extractYoumuMacroMasks(state, 0, options);
  let delayed = 0;
  for (const [macro, bits] of expected.delayMask.entries()) {
    for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
      if (!(bits & (1 << bucket))) continue;
      const cached = { ...options, decisionPlans };
      assert.deepEqual(extractYoumuMacroMasks(state, 0, cached), expected);
      const direct = createYoumuMacroExecutor(options);
      const reused = createYoumuMacroExecutor(cached);
      direct.startMacro(state, macro, delay);
      reused.startMacro(state, macro, delay);
      assert.equal(reused.nextWord(state), direct.nextWord(state));
      assert.deepEqual(reused.status(), direct.status());
      delayed += Number(bucket > 0);
    }
  }
  assert.ok(delayed > 0);
});

test('decision and forced span coordinates refer to the first engine frame', () => {
  const state = startMatch(data);
  state.currentRound = 1;
  const stream = { inputWords: new Uint16Array(state.inputIndex + 8) };
  const replay = { player1: stream, player2: stream, frameCount: stream.inputWords.length };
  const label = labelGenericDecision(state, replay, 0, data);
  assert.ok(label);
  assert.equal(label.reason, null);
  const tape = tapeFor(state, replay, data, 0, true, {
    executor: createGenericMacroExecutor,
    labelEvent: () => null,
  });
  for (const row of [label, forcedSpan(tape, 0, () => true)]) {
    assert.equal(row.roundIndex, 1);
    assert.equal(row.frameIndex, state.frame);
  }
});
test('macro imports only lower layers', () =>
  checkImports('macro', ['battle', 'contracts', 'metrics']));

test('synthetic forecasts isolate both players and lazy masks match every eager delay', async () => {
  const { cloneYoumuTrainingFrame } = await import('../../battle/engine.ts');
  const { createLazyPlanSession, extractMacroMasks } =
    await import('../../macro/planner/generic.ts');
  const { cloneForecastFrame } = await import('../../battle/forecast/index.ts');
  const state = startMatch(data, 5, 7, 14, 5);
  const original = structuredClone(state);
  for (const side of [0, 1] as const) {
    const options = { data, side, charId: 5 };
    const masks = extractMacroMasks(state, side, options);
    const lazy = createLazyPlanSession(state, side, options);
    for (let i = 0; i < MACRO_COUNT; i++) {
      assert.equal(Boolean(lazy.planSingleMacro(i)), Boolean(masks.macroMask[i]));
      if (masks.macroMask[i]) assert.equal(lazy.completeMacro(i).bits, masks.delayMask[i]);
    }
    for (const clone of [cloneYoumuTrainingFrame, cloneForecastFrame]) {
      const isolated = clone(state);
      isolated.players[side].mem[0] ^= 1;
      isolated.players[side].inputData.keyInput.a++;
      assert.deepEqual(state, original);
    }
  }
});
