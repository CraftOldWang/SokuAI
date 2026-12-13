import type { BattleEvent } from '../events.ts';
import { ACTION_ID, ACTION_RANGE } from '../constants/common.ts';

export const STARTER_FAMILIES = ['light', 'air', 'dash', 'dp623c', 'projectile_other'] as const;
export const DEFENDER_ZONES = ['corner', 'near_corner', 'midscreen'] as const;
export const DEFENDER_HEIGHTS = ['ground', 'air'] as const;
export const COUNTER_STATES = ['normal', 'ch'] as const;

type StarterFamily = (typeof STARTER_FAMILIES)[number];
type DefenderZone = (typeof DEFENDER_ZONES)[number];
type DefenderHeight = (typeof DEFENDER_HEIGHTS)[number];
type CounterState = (typeof COUNTER_STATES)[number];
export type ComboBucket = `${StarterFamily}|${DefenderZone}|${DefenderHeight}|${CounterState}`;
type HitLanded = Extract<BattleEvent, { kind: 'hit_landed' }>;

export const COMBO_BUCKETS = STARTER_FAMILIES.flatMap((starter) =>
  DEFENDER_ZONES.flatMap((zone) =>
    DEFENDER_HEIGHTS.flatMap((height) =>
      COUNTER_STATES.map((counter): ComboBucket => `${starter}|${zone}|${height}|${counter}`),
    ),
  ),
);

const LIGHT_STARTERS = new Set([330, 303, 300, 301, 311]);
const DASH_STARTERS = new Set([305, 408, 418]);

function starterFamily(id: number): StarterFamily {
  if (LIGHT_STARTERS.has(id)) return 'light';
  if (id >= 306 && id <= 309) return 'air';
  if (DASH_STARTERS.has(id)) return 'dash';
  if (id === 521) return 'dp623c';
  return 'projectile_other';
}

export function comboBucket(
  starterActionId: number,
  x: number,
  y: number,
  ch: boolean,
): ComboBucket {
  const wallDistance = Math.min(x - 40, 1240 - x);
  const zone = wallDistance <= 160 ? 'corner' : wallDistance <= 320 ? 'near_corner' : 'midscreen';
  return `${starterFamily(starterActionId)}|${zone}|${y > 0 ? 'air' : 'ground'}|${ch ? 'ch' : 'normal'}`;
}

export interface ComboOpportunity {
  bucket: ComboBucket;
  starterActionId: number;
  defenderY: number;
  startFrame: number;
  hits: number;
  damage: number;
  maxLimit: number;
  observedKnockdown: boolean;
  legalAirTechFrames: number;
  ko: boolean;
  censored: boolean;
}

interface ComboContact {
  starterActionId: number;
  defenderX: number;
  defenderY: number;
  frame: number;
  hits: number;
  limit: number;
}

function hitReaction(id: number): boolean {
  return id >= ACTION_RANGE.HIT_REACTION[0] && id <= ACTION_RANGE.HIT_REACTION[1];
}

function knockdown(id: number): boolean {
  return id === ACTION_ID.KNOCKDOWN_FALL || id === ACTION_ID.KNOCKDOWN_GROUND;
}

export function isForcedKnockdown(combo: ComboOpportunity): boolean {
  return combo.observedKnockdown && combo.legalAirTechFrames === 0;
}

/** Track one side's opportunities in the order the engine processes inputs and contacts. */
export class ComboObserver {
  #current: ComboOpportunity | undefined;
  #lastTechFrame: number | undefined;
  #followingHit = false;
  readonly opportunities: ComboOpportunity[] = [];

  hit(event: HitLanded, contact: ComboContact): ComboOpportunity {
    const { starterActionId, defenderX, defenderY, frame, hits, limit } = contact;
    this.#current ??= {
      bucket: comboBucket(starterActionId, defenderX, defenderY, event.isCounter),
      starterActionId,
      defenderY,
      startFrame: frame,
      hits: 0,
      damage: 0,
      maxLimit: 0,
      observedKnockdown: false,
      legalAirTechFrames: 0,
      ko: false,
      censored: false,
    };
    this.#current.hits += hits;
    this.#current.damage += event.damage;
    this.#current.maxLimit = Math.max(this.#current.maxLimit, limit);
    this.#followingHit = true;
    return this.#current;
  }

  airTechAvailable(frame: number): void {
    if (!this.#current || !this.#followingHit || this.#lastTechFrame === frame) return;
    this.#lastTechFrame = frame;
    this.#current.legalAirTechFrames++;
  }

  action(previous: number, next: number): void {
    if (!this.#current || !this.#followingHit) return;
    if (knockdown(next)) this.#current.observedKnockdown = true;
    if (next === ACTION_ID.KO) this.#current.ko = true;
    if (this.#current.ko) this.finish();
    else if (hitReaction(previous) && !hitReaction(next)) this.#followingHit = false;
  }

  frame(actionId: number, limit: number, hp: number): void {
    if (!this.#current || !this.#followingHit) return;
    this.#current.maxLimit = Math.max(this.#current.maxLimit, limit);
    if (knockdown(actionId)) this.#current.observedKnockdown = true;
    this.#current.ko = hp <= 0 || actionId === ACTION_ID.KO;
    if (this.#current.ko) this.finish();
    else this.#followingHit = hitReaction(actionId);
  }

  finish(interrupted = false): void {
    if (!this.#current) return;
    // A native combo can keep accumulating hits after the defender exits
    // hit reaction, e.g. armored contacts. Collect until comboReset while
    // limiting reaction observations to frames still following a scored hit.
    this.#current.censored = interrupted && this.#followingHit;
    this.opportunities.push(this.#current);
    this.#current = undefined;
    this.#lastTechFrame = undefined;
    this.#followingHit = false;
  }
}

/** Resolve delayed projectile or same-frame trade attribution to the actual attacking move. */
export function attributedStarterAction(
  attackAction: number | undefined,
  projectileHandle: number | undefined,
  projectileOrigin: number | undefined,
  tradeAction: number | undefined,
): number {
  if (projectileHandle !== undefined) return projectileOrigin ?? attackAction ?? -1;
  if (attackAction !== undefined && hitReaction(attackAction) && tradeAction !== undefined)
    return tradeAction;
  return attackAction ?? -1;
}
