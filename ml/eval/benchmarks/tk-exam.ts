import { advanceWithEvents } from '../../../battle/events.ts';
import { hitHistory } from '../../../battle/queries/index.ts';
import type { BattleState, BattleData } from '../../../battle/types.ts';
// 链路六 · 从指定快照或固定开局试跑低空 j.6A，返回起跳帧、攻击高度和被防后的帧差。
import { advance, startMatch } from '../../../battle/engine.ts';
import { createMacroExecutor, extractMacroMasks } from '../../../features/youmu.ts';

// Frames are one-based input frames. Advantage is the difference between
// the first neutral defender and attacker frames after the blocked j.6A.
export function tkTrial(
  data: BattleData,
  {
    distance = 60,
    low = false,
    normal = 0,
    policyWord,
    snapshot,
    side = 0,
    horizon = 100,
  }: {
    distance?: number;
    low?: boolean;
    normal?: number;
    policyWord?: (
      state: BattleState,
      frame: number,
      history?: ReturnType<typeof hitHistory>,
    ) => number;
    snapshot?: BattleState;
    side?: 0 | 1;
    horizon?: number;
  } = {},
) {
  let state = snapshot ?? startMatch(data, 5, 7, 14, 0);
  if (!snapshot) {
    state.players[0].positionX = 500;
    state.players[1].positionX = 500 + distance;
  }
  const options = { side, data, actionable: true, v3: true };
  const executor = createMacroExecutor(options);
  let hits = hitHistory(state);
  let jump = null,
    attack = null,
    height = null,
    guard = null,
    attackerFree = null,
    defenderFree = null;
  for (let f = 1; f <= horizon; f++) {
    let word;
    if (policyWord) word = policyWord(state, f - 1, hits);
    else {
      if (executor.needsDecision(state)) {
        const { macroMask } = extractMacroMasks(state, side, options);
        const macro =
          normal && f === 1
            ? normal
            : !jump && macroMask[9]
              ? 9
              : jump && !attack && macroMask[32]
                ? 32
                : 0;
        executor.startMacro(state, macro);
      }
      word = executor.nextWord(state);
    }
    const away =
      !snapshot || state.players[1 - side].positionX >= state.players[side].positionX ? 8 : 4;
    const guardWord = away | (low ? 2 : 0);
    const tick = advanceWithEvents(
      advance,
      state,
      side ? guardWord : word,
      side ? word : guardWord,
      data,
    );
    state = tick.state;
    hits = hitHistory(state, hits, tick.events);
    const p = state.players[side],
      q = state.players[1 - side];
    if (!jump && p.actionId === 209) jump = f;
    if (!attack && jump && p.actionId === 307) {
      attack = f;
      height = p.positionY;
    }
    if (attack && q.actionId >= 150 && q.actionId <= 166) guard = q.actionId;
    if (guard && !attackerFree && p.actionId <= 5) attackerFree = f;
    if (guard && !defenderFree && !(q.actionId >= 150 && q.actionId <= 166)) defenderFree = f;
    if (attackerFree && defenderFree) break;
  }
  return {
    jump,
    attack,
    height,
    guard,
    advantage: attackerFree && defenderFree ? defenderFree - attackerFree : null,
    // 快速样本同时要求起跳后第六帧出招且高度为 17.5。
    fast: jump !== null && attack === jump + 6 && height === 17.5,
  };
}
