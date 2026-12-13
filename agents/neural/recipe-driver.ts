/**
 * 【agents/neural/ 神经策略层】将带配方的神经玩家适配到采样驱动接口。
 * 用模型加载器创建玩家，向采样端回报宏选择和决策统计。
 */

import { createBattleView } from '../../battle/view.ts';
import type { HitHistorySnapshot } from '../../battle/queries/index.ts';
import type { BattleData, BattleState, Side } from '../../battle/types.ts';
import { MACRO_COUNT, DELAY_COUNT, DELAY_BUCKETS } from '../../macro/vocabulary.ts';
import type { DelayBucket } from '../../contracts/index.ts';
import { decodeMacroModel, type ModelSource } from './loader.ts';
import { NeuralFrameAgent } from './neural-agent.ts';
import { encodeEgoAction } from '../../features/frame.ts';

/** 为一次采样单独初始化决策计数，避免跨局累计。 */
export function decisionCounters() {
  return {
    macroDecisions: 0,
    macroCounts: new Uint32Array(MACRO_COUNT),
    attackCardChoices: 0,
    cancelDelayCounts: new Uint32Array(DELAY_COUNT),
    multiCancelDelayCounts: new Uint32Array(DELAY_COUNT),
  };
}
interface Options {
  side: Side;
  data: BattleData;
  charId: number;
  rng: () => number;
  temp?: number;
  delayTemp?: number;
  onMacro?: (side: Side, state: BattleState, macro: number, delay: DelayBucket) => void;
}

/** 按模型配方建立玩家并绑定本方，逐帧调用时同步记录决策。 */
export function recipeDriver(source: ModelSource, options: Options) {
  const { side, data, charId, rng, temp, delayTemp, onMacro } = options;
  let current: BattleState | undefined;
  /** 把当前状态交给神经玩家，保留本步决策统计并返回按键。 */
  let word = 0;
  const counters = decisionCounters();
  const driver = {
    ...counters,
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    /** 把当前状态交给神经玩家，保留本步决策统计并返回按键。 */
    word(state: BattleState, _frame?: number, hitHistory?: HitHistorySnapshot) {
      if (state === current) return word;
      current = state;
      const p = state.players[side];
      driver.selfAction = p.actionId;
      word = agent.step({ ...createBattleView(state), state, hitHistory });
      Object.assign(driver, encodeEgoAction(word, p.direction));
      return word;
    },
  };
  const agent = new NeuralFrameAgent(decodeMacroModel(source), {
    rng,
    temperature: temp,
    delayTemperature: delayTemp,
    onDecision({ masks }, { macroId, delayBucket }) {
      driver.macroCounts[macroId]++;
      driver.macroDecisions++;
      if (macroId === 51 && current!.players[side].hand.cards[0]?.id >= 100)
        driver.attackCardChoices++;
      if (masks.isCancelContext) {
        driver.cancelDelayCounts[delayBucket]++;
        const bits = masks.delayMask[macroId];
        if (bits & (bits - 1)) driver.multiCancelDelayCounts[delayBucket]++;
      }
      onMacro?.(side, current!, macroId, DELAY_BUCKETS[delayBucket]);
    },
  });
  agent.reset({ data, side, charId, seed: 0 });
  return driver;
}
