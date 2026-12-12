import type { BattleData } from '../../../battle/types.ts';
import { advance } from '../../../battle/engine.ts';
import { fighting } from '../../../battle/queries/replay.ts';
import {
  remilia22bOpponent,
  remiliaCategories as categories,
  specialistDrill,
} from '../../../scenarios/drills/specialist-drill.ts';

type Witness = { route: string; words: number[]; followup?: Witness };
export function drillWitness(
  initial: import('../../../battle/types.ts').BattleState,
  category: string,
  data: BattleData,
  punishRoutes = ['6C', '236B', '66A', 'dash_jump_A'],
): Witness | null {
  const defense = category === categories[0];
  const routes = defense ? ['guard'] : punishRoutes;
  for (const route of routes) {
    const drill = specialistDrill(initial, 0, category, { punishBonus: 1 });
    let state = initial,
      contact = false,
      damaged = false,
      started = -1,
      forward = 0;
    const words = [];
    const opts = {
      stats: {
        event(e: import('../../../battle/types.ts').EngineEvent) {
          drill.event(e);
          contact ||= e.kind === 'blockedContact' && e.side === 0 && e.actionId === 560;
          damaged ||= e.kind === 'comboHit' && e.side === 1 && e.amount > 0;
        },
      },
    };
    for (let tick = 0; tick < 75; tick++) {
      const [p, q] = state.players;
      const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX)
        ? 8
        : 4;
      if (!defense && started < 0 && !p.hitstop && p.actionId < 50) {
        started = tick;
        forward = back ^ 12;
      }
      const age = tick - started;
      let word = back;
      if (started >= 0) {
        if (route === '6C') word = forward | (p.prevWord & 64 ? 0 : 64);
        if (route === '236B') word = [2, 2 | forward, forward | 32][age % 3];
        if (route === '66A') word = forward | (age < 4 ? 128 : p.prevWord & 16 ? 0 : 16);
        if (route === 'dash_jump_A')
          word = age < 3 ? forward | 128 : age < 7 ? forward | 129 : p.prevWord & 16 ? 0 : 16;
      }
      words.push(word);
      const next = advance(state, word, remilia22bOpponent(state, 1), data, opts);
      const reward = drill.tick(state, next);
      state = next;
      if (damaged || state.matchState !== fighting) break;
      // 反击分支以获得练习奖励为成功；防守分支还需从防住后的反弹局面验证后续反击。
      if (!defense && reward) return { route, words };
      if (defense && contact && state.players[1].actionId === 564) {
        const followup = drillWitness(state, categories[1], data, punishRoutes);
        return followup ? { route, words, followup } : null;
      }
      if (state.players[1].actionId !== (defense ? 560 : 564)) break;
    }
  }
  return null;
}
