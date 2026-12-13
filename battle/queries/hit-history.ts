/**
 * 【battle/ 仿真防腐层】逐帧记录康起手、最近一次命中和空中跨身。
 * 更新器只读取当前实走帧和该帧的事件，可保留旧快照供决策使用。
 */

import { ACTION_RANGE, MATCH_PHASE } from '../constants/common.ts';
import { Ca as grounded, y as readI16 } from '../core/game-rules.mjs';
import type { BattleEvent } from '../events.ts';
import type { BattleState, PlayerState, Side } from '../types.ts';

const COUNTER_PRORATION_FLAG = 0x20;
const ARMOR_COMBO_TIMER = 0x4c0;

interface SideHistory {
  readonly lastHitWasCounter: boolean;
  readonly comboStartedOnCounter: boolean;
  readonly crossedDuringAirMove: boolean;
  readonly comboOpen: boolean;
  readonly opponentSide: number;
  readonly round: number;
}

/** Counter flags belong to the attacker. The crossing flag belongs to the mover. */
export type HitHistorySnapshot = readonly [SideHistory, SideHistory];

/** The 0x4AD modifier records any counter in the combo. Per-hit identity comes from events. */
export function hasCounterProration(player: PlayerState): boolean {
  return (Math.trunc(player.bonusProration) & COUNTER_PRORATION_FLAG) !== 0;
}

function isComboReaction(player: PlayerState): boolean {
  const [first, last] = ACTION_RANGE.HIT_REACTION;
  return (
    (player.actionId >= first && player.actionId <= last) ||
    readI16(player, ARMOR_COMBO_TIMER) !== 0
  );
}

const NO_EVENTS: readonly BattleEvent[] = [];

/** Fold one observed frame. An initial snapshot leaves unobserved hit and crossing flags clear. */
export function hitHistory(
  state: BattleState,
  previous?: HitHistorySnapshot,
  events: readonly BattleEvent[] = NO_EVENTS,
): HitHistorySnapshot {
  const fighting = state.matchState === MATCH_PHASE.FIGHTING;
  const context = { state };
  function sideHistory(side: Side) {
    const self = state.players[side];
    const opponent = state.players[1 - side];
    const prior = previous?.[side].round === state.currentRound ? previous[side] : undefined;
    const reaction = fighting && isComboReaction(opponent);
    const airborne = fighting && grounded(context, self) === 0;
    // Retain the last nonzero side through overlap. Facing can change without a crossup.
    const opponentSide = Math.sign(opponent.positionX - self.positionX) || prior?.opponentSide || 0;
    const crossedDuringAirMove =
      airborne &&
      (prior?.crossedDuringAirMove === true ||
        (prior !== undefined && opponentSide * prior.opponentSide < 0));
    return {
      lastHitWasCounter: reaction && prior?.lastHitWasCounter === true,
      comboStartedOnCounter: reaction && prior?.comboStartedOnCounter === true,
      comboOpen: reaction && (prior?.comboOpen ?? self.comboCount > 0),
      crossedDuringAirMove,
      opponentSide,
      round: state.currentRound,
    };
  }

  const next = [sideHistory(0), sideHistory(1)] as const;
  for (const event of events) {
    if (event.kind === 'combo_reset') {
      const attacker = next[event.attacker];
      attacker.comboOpen = false;
      attacker.comboStartedOnCounter = false;
      attacker.lastHitWasCounter = false;
    } else if (event.kind === 'hit_landed') {
      const attacker = next[event.attacker];
      if (!attacker.comboOpen) attacker.comboStartedOnCounter = event.isCounter;
      attacker.comboOpen = true;
      attacker.lastHitWasCounter = event.isCounter;
    }
  }
  return Object.freeze([Object.freeze(next[0]), Object.freeze(next[1])] as const);
}
