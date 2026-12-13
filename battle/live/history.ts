import type { BattleEvent } from '../events.ts';
import { hitHistory, type HitHistorySnapshot } from '../queries/hit-history.ts';
import type { BattleState, Side } from '../types.ts';
import type { WireTick } from './wire.ts';

export interface LiveHistory {
  hitHistory: HitHistorySnapshot;
  /** null when the most recent hit was not observed or its CH flag is ambiguous. */
  lastHitCounter: readonly [boolean | null, boolean | null];
}

function spentCharge(previous: WireTick, current: WireTick, side: Side) {
  const before = previous.ext2.players[side].forcedCounterHits;
  if (before > 0 && before === current.ext2.players[side].forcedCounterHits + 1) return true;
  // A projectile can consume its own charge. Only compare surviving, active objects
  // across adjacent ticks. A list index alone does not identify a surviving object.
  const start = side ? previous.ext2.sent[0] : 0;
  for (let i = start; i < start + previous.ext2.sent[side]; i++) {
    const old = previous.ext2.objects[i];
    if (!old.id || old.forcedCounterHits <= 0 || !previous.ext.objects[i].active) continue;
    const offset = side ? current.ext2.sent[0] : 0;
    for (let j = offset; j < offset + current.ext2.sent[side]; j++) {
      const obj = current.ext2.objects[j];
      if (
        obj.id === old.id &&
        current.ext.objects[j].active &&
        current.ext.objects[j].action === previous.ext.objects[i].action &&
        obj.forcedCounterHits + 1 === old.forcedCounterHits
      )
        return true;
    }
  }
  return false;
}

/** Fold adjacent post-tick observations through the same hit/cross-up logic as replay. */
export function observeHits(
  state: BattleState,
  tick: WireTick,
  prior?: LiveHistory & { tick: WireTick },
): LiveHistory {
  const events: BattleEvent[] = [];
  const labels: [boolean | null, boolean | null] = [null, null];
  for (const attacker of [0, 1] as const) {
    if (!prior) break;
    const old = prior.tick.frame.players[attacker];
    const now = tick.frame.players[attacker];
    // The UI can keep displaying the old combo after recovery, even into
    // the tick that replaces it with a new one-hit combo of higher damage.
    const changed = now.hits !== old.hits || now.damage !== old.damage;
    const reset =
      now.hits < old.hits ||
      now.damage < old.damage ||
      (changed && !prior.hitHistory[attacker].comboOpen);
    if (reset) events.push({ kind: 'combo_reset', attacker });
    if (!now.hits) continue;
    const count = now.hits - (reset ? 0 : old.hits);
    const damage = now.damage - (reset ? 0 : old.damage);
    if (!count && !damage) {
      labels[attacker] = prior.lastHitCounter[attacker];
      continue;
    }
    const opener = reset || !old.hits;
    const correction = !!(tick.ext.players[attacker].correction & 0x20);
    const sticky = !opener && !!(prior.tick.ext.players[attacker].correction & 0x20);
    // 0x20 persists. A single rising edge identifies a counter, but a subsequent
    // hit under an already set bit has no individual counter field in v4.
    const forced = opener && spentCharge(prior.tick, tick, attacker);
    labels[attacker] = count === 1 && !sticky ? correction || forced : null;
    events.push({ kind: 'hit_landed', attacker, damage, isCounter: labels[attacker] === true });
  }
  const history = hitHistory(state, prior?.hitHistory, events);
  for (const side of [0, 1] as const) if (!history[side].comboOpen) labels[side] = null;
  return { hitHistory: history, lastHitCounter: labels };
}
