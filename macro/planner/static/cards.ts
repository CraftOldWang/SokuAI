import { inRange } from '../../mechanics/generic.ts';
import type { PlannerFacts } from './facts.ts';
import type { MoveTable } from './move-table.ts';
import type { PoseTick } from './timeline.ts';

const neutralSystemCards = new Set([2, 4, 5, 6, 10, 14, 18, 19]);

/** Match the common system cards and the character's grounded or airborne card dispatch. */
export function cardTarget(f: PlannerFacts, t: MoveTable, tick: PoseTick, m: number): number {
  const { card } = f;
  if (
    f.cardLocked ||
    f.skillLock ||
    !f.handSize ||
    (f.weather !== 11 && f.handSize < Math.max(1, f.cost - Number(f.weather === 2)))
  )
    return 0;

  const stance = tick.grounded ? t.cards : t.airCards;
  const target = stance.get(card);
  if (target === undefined) return 0;
  const action = tick.released ? 0 : f.actionId;
  if (inRange(card, 100, 199)) {
    if (m === 54) return tick.grounded && tick.lock <= (t.locks[690] ?? -1) ? 690 : 0;
    return tick.lock <= 50 ? target : 0;
  }
  if (m === 54) return 0;
  if (card >= 200) return tick.lock <= 100 ? target : 0;
  if (card === 12) return inRange(action, 150, 158) && !f.pennyActive ? action : 0;
  if (card === 13)
    return inRange(action, 150, 157) && tick.lock <= (t.locks[target] ?? -1) ? target : 0;
  const lock = card === 0 ? (t.locks[target] ?? -1) : neutralSystemCards.has(card) ? 0 : 50;
  // Sakuya releases a forward dash before dispatching a neutral card input.
  const currentLock =
    f.characterId === 2 && f.actionId === 200 && tick.sequence === 1 && f.techChoice >= 5
      ? t.dashRecoveryLock
      : tick.lock;
  return currentLock <= lock ? target : 0;
}
