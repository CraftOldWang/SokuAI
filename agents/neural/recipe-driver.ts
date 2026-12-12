import { createBattleView } from '../../battle/view.ts';
import type { BattleData, BattleState, Side } from '../../battle/types.ts';
import { MACRO_COUNT, DELAY_COUNT } from '../../macro/vocabulary.ts';
import { decodeMacroModel, type ModelSource } from './loader.ts';
import { NeuralFrameAgent } from './neural-agent.ts';
import { encodeEgoAction } from '../../features/frame.ts';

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
  onMacro?: (side: Side, state: BattleState, macro: number) => void;
}

export function recipeDriver(source: ModelSource, options: Options) {
  const { side, data, charId, rng, temp, delayTemp, onMacro } = options;
  let current: BattleState | undefined;
  let word = 0;
  const counters = decisionCounters();
  const driver = {
    ...counters,
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    word(state: BattleState) {
      if (state === current) return word;
      current = state;
      const p = state.players[side];
      driver.selfAction = p.actionId;
      word = agent.step({ ...createBattleView(state), state });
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
      onMacro?.(side, current!, macroId);
    },
  });
  agent.reset({ data, side, charId, seed: 0 });
  return driver;
}
