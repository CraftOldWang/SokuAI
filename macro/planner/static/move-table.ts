import type { BattleData } from '../../../battle/types.ts';
import { skillSlots } from '../../../battle/queries/index.ts';
import type { PlannerFacts } from './facts.ts';
import { submerged, submergedMove, suwakoDashSkills, leagueMoves } from './league-moves.ts';

// PAT records describe animations, not which input dispatches each animation.
// Map 236 / 623 / 214 / 22 to the skill-card slot. -1 uses a motion outside
// this vocabulary. Holes in the PAT (including missing air versions) stay holes.
const slots: Record<number, readonly number[]> = {
  0: [0, 3, 1, -1],
  2: [2, 0, 1, 3],
  6: [0, 2, 1, 3],
  7: [1, 3, 0, -1],
  13: [0, 1, 3, 2],
};
// These characters can source PAT entries that their input handler never
// dispatches. The allowlists describe reachable airborne skill actions.
const airSkillActions: Record<number, readonly number[]> = {
  0: [502, 503, 507, 508, 512, 513, 522, 523, 527, 528, 572, 573],
  2: [502, 503, 542, 543, 547, 548, 552, 553, 562, 563, 567, 568],
  6: [527, 528, 560, 561, 565, 566],
  7: [502, 503, 507, 508, 512, 513, 522, 523],
  13: [527, 528, 562, 563, 567, 568, 572, 573],
};
// Airborne card dispatch also includes actions unavailable from motion input.
const airCardActions: Record<number, Readonly<Record<number, number>>> = {
  0: {
    100: 502,
    101: 522,
    102: 540,
    104: 507,
    105: 527,
    106: 545,
    108: 512,
    111: 572,
    200: 650,
    201: 651,
    207: 657,
    208: 658,
  },
  2: {
    100: 502,
    102: 542,
    103: 562,
    106: 547,
    107: 567,
    110: 552,
    203: 653,
    206: 656,
  },
  6: { 103: 560, 105: 527, 107: 565, 206: 606 },
  7: { 100: 502, 101: 522, 102: 542, 104: 507, 108: 512, 201: 651, 206: 656, 207: 657 },
  13: { 103: 562, 105: 527, 107: 567, 111: 572, 200: 650, 210: 660, 211: 661 },
};
const groundNormals = [300, 330, 303, 304, 302, 0, 400, 402, 401, 410, 412, 411, 305, 408, 418];
const airNormals = [306, 0, 308, 0, 307, 309, 404, 406, 0, 414, 416, 415];
const system = [
  695, 694, 691, 200, 691, 691, 691, 691, 697, 692, 691, 698, 0, 696, 691, 693, 691, 691, 691, 691,
  691,
];

export interface MoveTable {
  characterId: number;
  stride: number;
  slots: readonly number[];
  locks: readonly (number | undefined)[];
  ground: readonly number[];
  air: readonly number[];
  cards: ReadonlyMap<number, number>;
  airCards: ReadonlyMap<number, number>;
  farNormalDistance: number;
  dashRecoveryLock: number;
  ids: readonly (ReadonlySet<number> | undefined)[];
}
const cache = new WeakMap<BattleData, Map<number, MoveTable>>();
export function buildMoveTable(data: BattleData, characterId: number): MoveTable {
  let tables = cache.get(data);
  if (!tables) cache.set(data, (tables = new Map()));
  const cached = tables.get(characterId);
  if (cached) return cached;
  const locks: number[] = [],
    ids: Set<number>[] = [];
  for (let id = 0; id < 700; id++) {
    const group = data.actionSequences(characterId, id);
    if (group.kind !== 'ok' || group.origin !== 'sourced' || !group.sequences.length) continue;
    locks[id] = group.sequences[0].moveLock;
    if (id >= 300 && id < 600) ids[id] = new Set([id]);
  }
  const normals = (list: number[]) => list.map((id) => (locks[id] === undefined ? 0 : id));
  const probed = leagueMoves[characterId];
  const ground = normals(probed?.ground ?? groundNormals),
    air = normals(probed?.air ?? airNormals);
  // Directional C aliases the neutral input in these programs even with a PAT entry.
  if (characterId === 0 || characterId === 6) ground[11] = air[11] = 0;
  if (characterId === 7) ground[8] = 0;
  if (characterId === 6) ground.fill(0, 12);
  const cards = new Map<number, number>(),
    airCards = new Map<number, number>();
  const stride = skillSlots(characterId);
  for (const key of ['common', characterId] as const) {
    for (const card of data.cardTable?.(key)?.keys() ?? []) {
      const index = card - 100;
      const target =
        card < 100
          ? system[card]
          : probed
            ? probed.cards[card]
            : card >= 200
              ? card + 400
              : 500 + (index % stride) * 20 + Math.floor(index / stride) * 5;
      if (card === 12 || locks[target] !== undefined) cards.set(card, target);
      const airborne = (probed?.airCards ?? airCardActions[characterId])?.[card];
      if (airborne !== undefined && locks[airborne] !== undefined) airCards.set(card, airborne);
    }
  }
  const farNormalDistance =
    characterId === 7 ? 180 : characterId === 0 || characterId === 13 ? 120 : 90;
  const dashRecovery = data.actionSequences(characterId, 204);
  const dashRecoveryLock = dashRecovery.kind === 'ok' ? dashRecovery.sequences[0].actionLock : 50;
  const table = {
    characterId,
    stride,
    slots: probed?.slots ?? slots[characterId],
    locks,
    ground,
    air,
    cards,
    airCards,
    farNormalDistance: probed?.farNormalDistance ?? farNormalDistance,
    dashRecoveryLock,
    ids,
  };
  tables.set(characterId, table);
  return table;
}

export function skillTarget(f: PlannerFacts, t: MoveTable, m: number, ground: boolean) {
  const slot = t.slots[(m - 43) >> 1];
  if (slot < 0) return 0;
  const alt = (v: number) => {
    const level = f.skills[slot + t.stride * v];
    return level > 0 && level < 128;
  };
  const variant = alt(2) ? 2 : alt(1) ? 1 : 0;
  if (
    t.characterId === 19 &&
    ground &&
    (f.actionId === 200 || submerged(f.actionId, f.currentFrame + 2))
  ) {
    const move = f.actionId === 200 ? suwakoDashSkills[variant][m - 43] : submergedMove(m, variant);
    return t.ids[move] ? move : 0;
  }
  const probed = leagueMoves[t.characterId];
  if (probed) {
    const row = variant ? variant + 1 : Number(alt(0));
    const dispatched = probed.moveRows[row][m - 43 + (ground ? 0 : 8)];
    return t.locks[dispatched] === undefined ? 0 : dispatched;
  }
  let id = 500 + slot * 20 + variant * 5 + ((m - 43) & 1);
  // The C motion aliases the B action for these variants. B owns the action
  // in the generic vocabulary.
  if (
    (t.characterId === 13 && id === 541) ||
    (t.characterId === 2 && id === 511) ||
    (t.characterId === 7 && id === 526)
  )
    return 0;
  if (!ground) {
    const supported = airSkillActions[t.characterId];
    if (!supported?.includes(id)) id += 2;
    if (supported && !supported.includes(id)) return 0;
    if (t.characterId === 2 && (id === 562 || id === 563) && !f.skills[3]) return 0;
  }
  return t.locks[id] === undefined ? 0 : id;
}
