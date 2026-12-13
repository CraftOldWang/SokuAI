/** 在真实引擎对局中记录通用宏的掩码、决策和输入，与优化前基准逐项对照。 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as oracle from '../helpers/generic-macros-oracle.mjs';
import { DELAY_BUCKETS } from '../../macro/vocabulary.ts';
import { CHARACTER_ID, MATCH_PHASE } from '../../battle/constants/common.ts';
import { loadMatchData, replayStepper, startMatch } from '../../battle/engine.ts';
import type { BattleState, Side } from '../../battle/types.ts';
import {
  createLazyPlanSession,
  extractMacroMasks,
  framePlans,
  hasMacroDecision,
  isKnownForcedTick,
  plansFor,
} from '../../macro/planner/generic.ts';

const { IKU, REIMU, REMILIA, SAKUYA, YUYUKO, YOUMU } = CHARACTER_ID;
// 指令按角色选取，覆盖动作 560 的不同序列和恢复窗口。
const cases = [
  [IKU, [2, 6, 36]],
  [REIMU, [8, 2, 42]],
  [REMILIA, [2, 0, 34]],
  [SAKUYA, [2, 0, 34]],
  [YUYUKO, [8, 2, 42]],
] as const;

function faceInput(word: number, direction: number) {
  return direction > 0 ? word : (word & ~12) | ((word & 4) << 1) | ((word & 8) >> 1);
}

/** 各局包含挥空、近距离接触、受击以及短长指令，输入随真实朝向翻转。 */
function inputs(state: BattleState, seat: Side, frame: number, skill: readonly number[]) {
  const own = state.players[seat],
    rival = state.players[1 - seat];
  const phase = frame % 120;
  const pattern = Math.floor(frame / 120) % 4;
  const commands =
    pattern === 0
      ? skill
      : pattern === 1
        ? [16, 0, 16, 0, 32]
        : pattern === 2
          ? [128 | 8, 8, 16]
          : [2, 10, 72];
  const toward = rival.positionX < own.positionX ? 4 : 8;
  const word =
    phase >= 16 && phase < 16 + commands.length
      ? commands[phase - 16]
      : phase === 65
        ? 256
        : phase === 72
          ? 512
          : 0;
  const ownWord = phase < 15 && pattern !== 0 ? toward : faceInput(word, own.direction);
  const rivalWord =
    pattern === 0
      ? 0
      : phase < 14
        ? toward === 8
          ? 4
          : 8
        : phase % 17 === 0
          ? 16
          : phase % 19 === 0
            ? 32
            : 0;
  return seat ? ([rivalWord, ownWord] as const) : ([ownWord, rivalWord] as const);
}

for (const [charId, skill] of cases) {
  test(`通用宏角色 ${charId} 的实战掩码、决策与输入和原版一致`, async (t) => {
    const data = await loadMatchData(charId, YOUMU);
    let frames = 0,
      action560 = 0,
      decisions = 0,
      inputsCompared = 0;
    for (const side of [0, 1] as const) {
      const state = startMatch(data, side ? YOUMU : charId, 7 + side, 14, side ? charId : YOUMU);
      const tick = replayStepper(state, data);
      const options = { data, charId };
      for (let frame = 0; frame < 480; frame++) {
        if (state.matchState === MATCH_PHASE.FIGHTING) {
          const label = `角色 ${charId} 席位 ${side} 第 ${frame} 帧`;
          const lazy = createLazyPlanSession(state, side, options);
          const forced = isKnownForcedTick(state, side, charId, data);
          const decision = !forced && lazy.hasDecision();
          const masks = extractMacroMasks(state, side, options);
          const plans = plansFor(state, side, options);
          assert.equal(decision, hasMacroDecision(state, side, masks), label);
          const expected = oracle.extractMacroMasks(state, side, options);
          assert.deepEqual(masks, expected, label);
          assert.equal(decision, oracle.hasMacroDecision(state, side, expected), label);
          const reference = oracle.plansFor(state, side, options);
          for (const [macro, mask] of masks.macroMask.entries()) {
            assert.equal(lazy.planSingleMacro(macro), Boolean(mask), label);
            if (!mask) continue;
            const completed = lazy.completeMacro(macro);
            assert.equal(completed.bits, masks.delayMask[macro], label);
            assert.deepEqual(completed.row, plans.rows[macro], label);
            for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
              const actual = completed.row[bucket];
              const command = reference[macro].get(delay);
              assert.deepEqual(
                actual && { ids: undefined, ...actual },
                command && { ids: undefined, ...command },
                label + ' 宏 ' + macro + ' 延迟 ' + delay,
              );
              if (actual) inputsCompared++;
            }
          }
          frames++;
          decisions += Number(decision);
          action560 += Number(state.players[side].actionId === 560);
        }
        const [left, right] = inputs(state, side, frame, skill);
        tick(left, right);
      }
    }
    t.diagnostic(
      `${frames} 帧 · 动作 560 ${action560} 帧 · ${decisions} 次决策 · ${inputsCompared} 条输入计划`,
    );
    assert.equal(frames, 960);
    assert.ok(action560 > 0);
  });
}

test('同一战局的接触、停顿和回合变化使旧计划失效', async () => {
  const data = await loadMatchData(YUYUKO, YOUMU);
  const state = startMatch(data, YUYUKO, 7, 14, YOUMU);
  const original = framePlans(state, data);
  assert.equal(framePlans(state, data), original);
  state.players[0].collisionType = 1;
  const contact = framePlans(state, data);
  assert.notEqual(contact, original);
  state.players[1].hitstop++;
  const frozen = framePlans(state, data);
  assert.notEqual(frozen, contact);
  state.currentRound++;
  assert.notEqual(framePlans(state, data), frozen);
});
