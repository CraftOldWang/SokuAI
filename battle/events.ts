/**
 * 【battle/ 仿真防腐层】把引擎记录和前后帧差异整理成战斗事件。
 * 运行时每步调用，奖励项和观察器据此识别命中、破防与回合结束。
 */

import type {
  BattleEvent as EngineEvent,
  BattleData,
  BattleStats,
  BattleState,
  PlayerState,
  Side,
} from '../types/soku.d.ts';
import type { advanceFrame } from './core/advance-frame.mjs';
import { MATCH_PHASE } from './constants/common.ts';
import { getTechDirection } from './queries/index.ts';

type TechDirection = 'forward' | 'back' | 'neutral';
type RoundOutcome = 'p1_win' | 'p2_win' | 'double_ko' | 'aborted';

/** 上层可按 kind 区分的战斗结果，包含事件涉及的席位。 */
export type BattleEvent =
  | {
      kind: 'action_changed';
      side: Side;
      prevActionId: number;
      nextActionId: number;
      prevSequenceId: number;
      nextSequenceId: number;
    }
  | {
      kind: 'sequence_changed';
      side: Side;
      actionId: number;
      prevSequenceId: number;
      nextSequenceId: number;
    }
  | { kind: 'hit_landed'; attacker: Side; damage: number; isCounter: boolean }
  | { kind: 'combo_reset'; attacker: Side }
  | { kind: 'guard_occurred'; defender: Side; isWrongBlock: boolean; spiritCost: number }
  | { kind: 'guard_crushed'; defender: Side }
  | { kind: 'tech_started'; side: Side; direction: TechDirection }
  | { kind: 'round_ended'; outcome: RoundOutcome; p1Rounds: number; p2Rounds: number };

/** 提取事件所需的最小引擎记录，只保留种类、席位和数值。 */
export type RawBattleEvent = Pick<EngineEvent, 'kind' | 'side' | 'amount'>;
type HitLanded = Extract<BattleEvent, { kind: 'hit_landed' }>;
type PreviousPlayer = Pick<PlayerState, 'actionId' | 'sequenceId' | 'score'>;
type CurrentPlayer = PreviousPlayer & Pick<PlayerState, 'roundLost' | 'hp'>;

/** 原地推进前需保留的阶段和双方字段，用于识别本帧变化。 */
export interface BattleEventState {
  matchState: BattleState['matchState'];
  players: readonly [PreviousPlayer, PreviousPlayer];
}

interface CurrentEventState extends BattleEventState {
  players: readonly [CurrentPlayer, CurrentPlayer];
}

const NO_EVENTS: readonly BattleEvent[] = Object.freeze([]);
const SIDES = [0, 1] as const;

/** 记录一次保留前帧的推进。普通引擎和带分析观察点的引擎共用事件配对逻辑。 */
export function advanceWithEvents(
  advance: typeof advanceFrame,
  previous: BattleState,
  p1: number,
  p2: number,
  data: BattleData,
  stats?: BattleStats,
) {
  const raw: RawBattleEvent[] = [];
  const state = advance(previous, p1, p2, data, {
    stats: {
      event(e) {
        raw.push(e);
        stats?.event(e);
      },
    },
  });
  return { state, events: extractBattleEvents(previous, state, raw) };
}

/** Pair native counter markers with the next hit for that side in the same frame. */
export class HitLandedEvents {
  #counter = 0;

  startFrame(): void {
    this.#counter = 0;
  }

  observe({ kind, side, amount }: RawBattleEvent): HitLanded | undefined {
    const bit = 1 << side;
    if (kind === 'counterHit') this.#counter |= bit;
    if (kind !== 'comboHit') return undefined;
    const isCounter = (this.#counter & bit) !== 0;
    this.#counter &= ~bit;
    return { kind: 'hit_landed', attacker: side, damage: amount, isCounter };
  }
}

/** Capture the fields needed before an in-place engine step. Pass a buffer to reuse it. */
/** 推进前复制比较所需的字段，传入旧缓冲区可避免每帧分配。 */
export function captureBattleEventState(
  state: BattleEventState,
  buffer?: BattleEventState,
): BattleEventState {
  const [p1, p2] = state.players;
  if (buffer === undefined) {
    return {
      matchState: state.matchState,
      players: [
        { actionId: p1.actionId, sequenceId: p1.sequenceId, score: p1.score },
        { actionId: p2.actionId, sequenceId: p2.sequenceId, score: p2.score },
      ],
    };
  }
  buffer.matchState = state.matchState;
  const [before1, before2] = buffer.players;
  before1.actionId = p1.actionId;
  before1.sequenceId = p1.sequenceId;
  before1.score = p1.score;
  before2.actionId = p2.actionId;
  before2.sequenceId = p2.sequenceId;
  before2.score = p2.score;
  return buffer;
}

function getRoundOutcome(previous: BattleEventState, current: CurrentEventState): RoundOutcome {
  if (
    current.matchState !== MATCH_PHASE.ROUND_END &&
    current.matchState !== MATCH_PHASE.MATCH_END
  ) {
    return 'aborted';
  }
  const [p1, p2] = current.players;
  const p1Lost = p1.roundLost !== 0 || p1.hp <= 0;
  const p2Lost = p2.roundLost !== 0 || p2.hp <= 0;
  if (p1Lost && p2Lost) return 'double_ko';
  if (p2Lost) return 'p1_win';
  if (p1Lost) return 'p2_win';

  const p1WonRound = p1.score > previous.players[0].score;
  const p2WonRound = p2.score > previous.players[1].score;
  if (p1WonRound && p2WonRound) return 'double_ko';
  if (p1WonRound) return 'p1_win';
  if (p2WonRound) return 'p2_win';
  return 'aborted';
}

/** Translate one frame of native telemetry and observable state transitions. */
/** 配对引擎标记与接触记录，再结合前后状态补出破防和回合结果。 */
export function extractBattleEvents(
  previous: BattleEventState,
  current: CurrentEventState,
  rawEvents: readonly RawBattleEvent[],
): readonly BattleEvent[] {
  let events: BattleEvent[] | undefined;
  for (const side of SIDES) {
    const before = previous.players[side];
    const after = current.players[side];
    if (before.actionId !== after.actionId) {
      (events ??= []).push({
        kind: 'action_changed',
        side,
        prevActionId: before.actionId,
        nextActionId: after.actionId,
        prevSequenceId: before.sequenceId,
        nextSequenceId: after.sequenceId,
      });
      const direction = getTechDirection(after.actionId);
      if (direction !== null && getTechDirection(before.actionId) === null) {
        events.push({ kind: 'tech_started', side, direction });
      }
    } else if (before.sequenceId !== after.sequenceId) {
      (events ??= []).push({
        kind: 'sequence_changed',
        side,
        actionId: after.actionId,
        prevSequenceId: before.sequenceId,
        nextSequenceId: after.sequenceId,
      });
    }
  }

  let hitEvents: HitLandedEvents | undefined;
  let wrongBlock = 0;
  let crushed = 0;
  let p1SpiritCost = 0;
  let p2SpiritCost = 0;
  // The engine emits markers before the matching damage or blocked contact receipt.
  for (const raw of rawEvents) {
    const { kind, side, amount } = raw;
    const bit = 1 << side;
    switch (kind) {
      case 'comboReset':
        (events ??= []).push({ kind: 'combo_reset', attacker: side });
        break;
      case 'counterHit':
      case 'comboHit': {
        const hit = (hitEvents ??= new HitLandedEvents()).observe(raw);
        if (hit) (events ??= []).push(hit);
        break;
      }
      case 'wrongblock':
        wrongBlock |= bit;
        break;
      case 'spiritBlocked':
        if (side === 0) p1SpiritCost += amount;
        else p2SpiritCost += amount;
        break;
      case 'guardCrush':
        crushed |= bit;
        break;
      case 'blockedContact':
        (events ??= []).push({
          kind: 'guard_occurred',
          defender: side,
          isWrongBlock: (wrongBlock & bit) !== 0,
          spiritCost: side === 0 ? p1SpiritCost : p2SpiritCost,
        });
        if (crushed & bit) events.push({ kind: 'guard_crushed', defender: side });
        wrongBlock &= ~bit;
        crushed &= ~bit;
        if (side === 0) p1SpiritCost = 0;
        else p2SpiritCost = 0;
        break;
    }
  }
  if (crushed & 1) (events ??= []).push({ kind: 'guard_crushed', defender: 0 });
  if (crushed & 2) (events ??= []).push({ kind: 'guard_crushed', defender: 1 });

  if (previous.matchState === MATCH_PHASE.FIGHTING && current.matchState !== MATCH_PHASE.FIGHTING) {
    (events ??= []).push({
      kind: 'round_ended',
      outcome: getRoundOutcome(previous, current),
      p1Rounds: current.players[0].score,
      p2Rounds: current.players[1].score,
    });
  }
  return events ?? NO_EVENTS;
}
