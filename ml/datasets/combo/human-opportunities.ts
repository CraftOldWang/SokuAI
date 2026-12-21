import { ACTION_RANGE, CHARACTER_ID, MATCH_PHASE } from '../../../battle/constants/common.ts';
import { HitLandedEvents, type BattleEvent } from '../../../battle/events.ts';
import { getInstrumentedEngine } from '../../../battle/instrumentation.ts';
import {
  attributedStarterAction,
  ComboObserver,
  isForcedKnockdown,
  type ComboOpportunity,
} from '../../../battle/queries/combo-opportunities.ts';
import { hitHistory, type HitHistorySnapshot } from '../../../battle/queries/hit-history.ts';
import { isOpponentBehind } from '../../../battle/queries/hit-and-facing.ts';
import { isHitOrKnockdownAction, isOnGround } from '../../../battle/queries/index.ts';
import { isAirTechAvailable } from '../../../battle/queries/tech.ts';
import type { BattleData, BattleState, PlayerState, Side } from '../../../battle/types.ts';
import { parseReplayBinary } from '../replay-io.ts';

export const DEMO_POOLS = [
  'limit100',
  'forced_kd',
  'high_damage',
  'ch_conversion',
  'crossup_recovery',
] as const;
export type DemoPool = (typeof DEMO_POOLS)[number];

export interface HumanWindow {
  roundIndex: number;
  /** Inclusive decision coordinates, measured before the corresponding input is applied. */
  startFrame: number;
  endFrame: number;
  pools: DemoPool[];
  stats?: Omit<ComboOpportunity, 'startFrame'> & { isCounter: boolean };
}

export function humanDemoPools(combo: ComboOpportunity, crossupRecovery: boolean): DemoPool[] {
  if (combo.damage <= 0) return [];
  const forced = !combo.censored && isForcedKnockdown(combo);
  const pools: DemoPool[] = [];
  if (combo.maxLimit >= 100) pools.push('limit100');
  if (forced) pools.push('forced_kd');
  if (combo.damage >= 2000) pools.push('high_damage');
  if (combo.bucket.endsWith('|ch') && (combo.hits > 1 || forced)) pools.push('ch_conversion');
  if (crossupRecovery) pools.push('crossup_recovery');
  return pools;
}

interface FacingSample {
  frame: number;
  airborne: boolean;
  crossedDuringAirMove: boolean;
  behind: boolean;
  facing: number;
  opponentSide: number;
}

// Allow a landing and attack startup after the cross. Expire before unrelated neutral play.
const CROSSUP_MAX_FRAMES = 45;

export class CrossupRecovery {
  #previous: FacingSample | undefined;
  #pending: { startFrame: number; facingBefore: number; turnFrame?: number } | undefined;

  frame(sample: FacingSample): void {
    const { frame, airborne, crossedDuringAirMove, behind, facing, opponentSide } = sample;
    const previous = this.#previous;
    this.#previous = sample;
    if (this.#pending && frame - this.#pending.startFrame > CROSSUP_MAX_FRAMES)
      this.#pending = undefined;

    const switchedSides =
      crossedDuringAirMove && previous !== undefined && opponentSide * previous.opponentSide < 0;
    const foundBehind = behind && (!previous?.behind || !previous.airborne);
    if (airborne && (switchedSides || foundBehind)) {
      this.#pending = {
        startFrame: frame,
        facingBefore: switchedSides ? previous.facing : facing,
      };
    }

    if (
      this.#pending &&
      !behind &&
      opponentSide * facing > 0 &&
      facing !== this.#pending.facingBefore
    )
      this.#pending.turnFrame ??= frame;
  }

  landedHit(projectileSpawnFrame?: number): number | undefined {
    const pending = this.#pending;
    const sample = this.#previous;
    if (
      pending?.turnFrame === undefined ||
      !sample ||
      sample.behind ||
      sample.opponentSide * sample.facing <= 0 ||
      sample.facing === pending.facingBefore ||
      (projectileSpawnFrame !== undefined && projectileSpawnFrame < pending.turnFrame)
    )
      return undefined;
    this.#pending = undefined;
    return pending.startFrame;
  }

  interrupted(): void {
    this.#pending = undefined;
  }

  reset(): void {
    this.interrupted();
    this.#previous = undefined;
  }
}

interface MoveOrigin {
  actionId: number;
  frame: number;
}

interface ComboWindow {
  roundIndex: number;
  startFrame: number;
  endFrame: number;
  crossupFrame?: number;
}

const isAttack = (actionId: number) =>
  actionId >= ACTION_RANGE.MELEE[0] && actionId <= ACTION_RANGE.SPELL[1];
const signed16 = (value: number) => (value << 16) >> 16;

let roster: Promise<BattleData> | undefined;

/** Re-simulate supplied bytes. Selection and verification of replay provenance happen before this call. */
export async function simulateHumanReplay(
  bytes: Buffer,
  sides: readonly Side[],
  onFrame?: (state: BattleState, data: BattleData, hits: HitHistorySnapshot) => void,
): Promise<Map<number, HumanWindow[]>> {
  const replay = parseReplayBinary(bytes);
  const players = [replay.player1, replay.player2] as const;
  const selected = [...new Set(sides)];
  if (selected.some((side) => players[side]?.character.id !== CHARACTER_ID.YOUMU))
    throw new Error('Expected Youmu on each selected replay side');
  const result = new Map<number, HumanWindow[]>(selected.map((side) => [side, []]));
  if (!selected.length) return result;
  const engine = await getInstrumentedEngine();
  const data = await (roster ??= engine.loadMatchData(
    Array.from({ length: CHARACTER_ID.RANDOM_SELECT }, (_, id) => id),
  ));
  const beforeTap = globalThis.pressureTap;
  globalThis.pressureTap = null;
  try {
    const state = engine.initialize(replay, data, {});
    const observers = [new ComboObserver(), new ComboObserver()] as const;
    const activeSides = new Set<Side>(selected);
    const timelines = new Map<ComboOpportunity, ComboWindow>();
    const crossups = [new CrossupRecovery(), new CrossupRecovery()] as const;
    const attack: (MoveOrigin | undefined)[] = [];
    const trades: (MoveOrigin | undefined)[] = [];
    const receipts: ({ x: number; y: number } | undefined)[] = [];
    const projectileOrigins = [
      new Map<number, MoveOrigin>(),
      new Map<number, MoveOrigin>(),
    ] as const;
    const hitEvents = new HitLandedEvents();
    const events: BattleEvent[] = [];
    let active = false;
    let frame = state.frame;
    let round = state.currentRound;
    let history: HitHistorySnapshot | undefined;

    function observeFacing(side: Side, next: HitHistorySnapshot) {
      const player = state.players[side];
      crossups[side].frame({
        frame,
        airborne: !isOnGround({ state, data }, player),
        behind: isOpponentBehind(state, side),
        facing: player.direction,
        opponentSide: next[side].opponentSide,
        crossedDuringAirMove: next[side].crossedDuringAirMove,
      });
    }

    globalThis.pressureTap = {
      airTech(context: { state: BattleState; data: BattleData }, player: PlayerState) {
        const side = (1 - player.id) as Side;
        if (active && activeSides.has(side) && isAirTechAvailable(context, player))
          observers[side].airTechAvailable(frame);
      },
      action(_context: { state: BattleState }, player: PlayerState, actionId: number) {
        if (!active) return;
        const side = player.id;
        const old = player.actionId;
        observers[1 - side].action(old, actionId);
        if (isHitOrKnockdownAction(actionId)) {
          if (isAttack(old)) trades[side] = attack[side] ?? { actionId: old, frame };
          crossups[side].interrupted();
        }
        attack[side] = isAttack(actionId) ? { actionId, frame } : undefined;
      },
    };
    const step = engine.stepper(state, data, {
      event(event) {
        if (event.kind === 'spawn') {
          const { manager, handle } = event.object;
          const origin = event.spawner
            ? projectileOrigins[event.spawner.manager].get(event.spawner.handle)
            : { actionId: event.actionId, frame };
          if (origin) projectileOrigins[manager].set(handle, origin);
          else projectileOrigins[manager].delete(handle);
          return;
        }
        if (!active) return;
        const side = event.side;
        if (event.kind === 'comboReset') {
          observers[side].finish();
          events.push({ kind: 'combo_reset', attacker: side });
          return;
        }
        const defender = state.players[1 - side];
        if (event.kind === 'hit') {
          receipts[side] = { x: defender.positionX, y: defender.positionY };
          return;
        }
        const landed = hitEvents.observe(event);
        if (!landed) return;
        events.push(landed);
        if (!activeSides.has(side)) return;

        const object = event.object;
        const origin = object && projectileOrigins[object.manager].get(object.handle);
        const trade = trades[side];
        const starter = attributedStarterAction(
          event.actionId,
          object?.handle,
          origin?.actionId,
          trade?.actionId,
        );
        const receipt = receipts[side];
        const combo = observers[side].hit(landed, {
          starterActionId: starter,
          defenderX: receipt?.x ?? defender.positionX,
          defenderY: receipt?.y ?? defender.positionY,
          frame,
          hits: event.hits,
          limit: signed16(defender.realLimit),
        });
        let window = timelines.get(combo);
        if (!window) {
          const move = attack[side] ?? trade;
          const startFrame = !object && move?.actionId === starter ? move.frame : frame;
          window = { roundIndex: round, startFrame, endFrame: frame };
          timelines.set(combo, window);
        }
        window.endFrame = frame;
        if (landed.damage > 0) {
          // A projectile owner's later turn cannot turn a shot already in flight.
          observeFacing(side, hitHistory(state, history, events));
          const crossup = crossups[side].landedHit(
            object ? (origin?.frame ?? -Infinity) : undefined,
          );
          if (crossup !== undefined)
            window.crossupFrame = Math.min(window.crossupFrame ?? crossup, crossup);
        }
      },
    });

    while (state.inputIndex < replay.frameCount && state.matchState !== MATCH_PHASE.MATCH_END) {
      frame = state.frame;
      if (frame >= replay.frameCount + 10000) throw new Error('Demo replay stalled');
      round = state.currentRound;
      active = state.matchState === engine.fighting;
      if (active && onFrame) onFrame(state, data, (history ??= hitHistory(state)));
      hitEvents.startFrame();
      events.length = 0;
      trades.fill(undefined);
      receipts.fill(undefined);
      const index = state.inputIndex;
      step(replay.player1.inputWords[index], replay.player2.inputWords[index]);
      if (!active) continue;
      const ended = state.matchState !== engine.fighting || state.currentRound !== round;
      history = hitHistory(state, history, events);
      for (const side of selected) {
        const defender = state.players[1 - side];
        observers[side].frame(defender.actionId, signed16(defender.realLimit), defender.hp);
        if (ended) {
          observers[side].finish(true);
          crossups[side].reset();
        } else {
          observeFacing(side, history);
        }
      }
      if (ended) {
        history = undefined;
        attack.fill(undefined);
        for (const origins of projectileOrigins) origins.clear();
      }
    }

    for (const side of selected) {
      observers[side].finish(true);
      const windows = result.get(side)!;
      for (const combo of observers[side].opportunities) {
        const window = timelines.get(combo)!;
        const pools = humanDemoPools(combo, window.crossupFrame !== undefined);
        if (!pools.length) continue;
        const { startFrame: _contactFrame, ...outcome } = combo;
        windows.push({
          roundIndex: window.roundIndex,
          startFrame: Math.min(window.startFrame, window.crossupFrame ?? window.startFrame),
          endFrame: window.endFrame,
          pools,
          stats: { ...outcome, isCounter: combo.bucket.endsWith('|ch') },
        });
      }
      windows.sort((a, b) => a.roundIndex - b.roundIndex || a.startFrame - b.startFrame);
    }
    return result;
  } finally {
    globalThis.pressureTap = beforeTap;
  }
}
