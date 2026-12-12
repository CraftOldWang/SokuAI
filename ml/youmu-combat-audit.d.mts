import type { BattleData, BattleEvent, BattleState, CharacterId, PlayerState, Side } from '../types/soku.d.ts';

export function guard(id: number): boolean;
export function crush(id: number): boolean;
export function hitstun(id: number): boolean;
export function spellAction(id: number): boolean;
export const cloneDuration: Readonly<{ 602: 240; 605: 600 }>;
/** 读取妖梦分身剩余帧数（mem 2262，小端 i16）。 */
export function cloneTimer(player: Pick<PlayerState, 'mem'>): number;
export function cloneSpell(id: number, characterId: CharacterId): id is 602 | 605;
export function cloneWindows(side: Side,
  report: (id: 602 | 605, metric: 'Casts' | 'ActiveFrames' | 'Damage' | 'GuardCrushes', amount: number) => void):
  (before: BattleState, after: BattleState, roundEnd: boolean, crushed: boolean) => void;

interface SpellCast {
  id: number;
  characterId: CharacterId;
  blocked: boolean;
  chip: boolean;
  effective: boolean;
  confirmed: boolean;
  trueHit: boolean;
  guardCrush: boolean;
  damageContact?: boolean;
}

/** 将施法动作及派生物的接触归回同一个施法窗口。 */
export function spellWindows(side: Side, accepts: (id: number, characterId: CharacterId) => boolean,
  onStart: (cast: SpellCast, old: PlayerState, player: PlayerState) => void,
  onEnd: (cast: SpellCast, unresolved: boolean) => void, data?: BattleData):
  { event(event: BattleEvent): void; frame(before: BattleState, after: BattleState, terminal?: boolean): void; finish(): void };
