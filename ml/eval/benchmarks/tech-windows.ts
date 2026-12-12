import type { BattleState, PlayerState } from '../../../battle/types.ts';
// 链路五 · 跟踪空中受身后的 45 帧窗口，为模型和人类基准提供一致的行为与结果统计。
import { guard, fighting } from './pressure-engine.ts';
import { hitstun, mean } from '../../datasets/combo/openings.ts';

export const windowFrames = 45;
export const isTech = (id: number) => id === 180 || id === 181;
export const behaviors = [
  'airMelee',
  'airBulletSkill',
  'airGuard',
  'airDashFlight',
  'passiveLanding',
  'interrupted',
  'unresolved',
];

function airAction(id: number, airborne: boolean) {
  if (id === 158) return 'airGuard';
  if (!airborne) return null;
  if (id >= 300 && id < 400) return 'airMelee';
  if (id >= 400 && id < 600) return 'airBulletSkill';
  if ([202, 203, 214, 218, 219].includes(id)) return 'airDashFlight';
  return null;
}

// Use engine action starts and contact events so a trade, projectile or one-frame
// action remains visible. The replay stepper mutates its frame in place.
export interface TechWindow {
  side: number;
  round: number;
  frame: number;
  tech: number;
  from: number;
  limitBefore: number;
  frames: number;
  behavior: string | null;
  hit: boolean;
  counter: boolean;
  guard: boolean;
  gotHit: boolean;
  stuffed: boolean;
  limit100: boolean;
  damage: number;
  attacks: number[];
  responseId?: number;
}
export function techObserver(sides: number[]) {
  const rows: TechWindow[] = [],
    active: TechWindow[] = [];
  const sources = [new Map(), new Map()],
    attacks: ({ frame: number; id: number; kind: string | null } | null)[] = [null, null];
  let frame: number,
    round: number,
    limits: number[],
    live: boolean,
    previousRound: number | undefined;
  function each(fn: (row: TechWindow) => void) {
    for (const r of active)
      if (live && r.round === round && frame > r.frame && frame <= r.frame + windowFrames) fn(r);
  }
  function setState(s: BattleState) {
    frame = s.frame + 1;
    round = s.currentRound;
    live = s.matchState === fighting;
    limits = s.players.map((p: PlayerState) => p.realLimit);
    if (!live || round !== previousRound) {
      active.length = 0;
      sources.forEach((m) => m.clear());
      attacks.fill(null);
    }
    previousRound = round;
  }
  const tap = {
    action(n: unknown, p: PlayerState, id: number) {
      if (!live) return;
      const side = 1 - p.id,
        air = p.positionY > 0;
      if (isTech(id) && hitstun(p.actionId) && air && limits[p.id] < 100 && sides.includes(side)) {
        const r = {
          side,
          round,
          frame,
          tech: id,
          from: p.actionId,
          limitBefore: limits[p.id],
          frames: 0,
          behavior: null,
          hit: false,
          counter: false,
          guard: false,
          gotHit: false,
          stuffed: false,
          limit100: false,
          damage: 0,
          attacks: [] as number[],
        };
        rows.push(r);
        active.push(r);
      }
      const kind = airAction(id, air);
      if (id >= 300 && id < 700) attacks[p.id] = { frame, id, kind };
      each((r) => {
        if (r.side === p.id && id >= 300 && id < 700) r.attacks.push(id);
        // 每个窗口只标记首次行为，后续接触和伤害另行累计。
        if (r.side !== side || r.behavior) return;
        if (kind) {
          r.behavior = kind;
          r.responseId = id;
        } else if (hitstun(id)) r.behavior = 'interrupted';
        else if (id === 10 || id === 215 || !air) r.behavior = 'passiveLanding';
      });
    },
    spawn(n: unknown, obj: Record<string, any>, parent: Record<string, any>) {
      const m = sources[obj.owner];
      m.set(obj.handle, parent.handle === undefined ? attacks[obj.owner] : m.get(parent.handle));
    },
    block(n: unknown, obj: Record<string, any>, p: PlayerState) {
      if (!guard(p.actionId)) return;
      each((r) => {
        if (p.id === 1 - r.side) r.guard = true;
      });
    },
    sequence() {},
    dispatch() {},
  };
  const stats = {
    event(e: import('../../../battle/types.ts').EngineEvent) {
      each((r) => {
        if (e.side === r.side) {
          if (e.kind === 'counterHit') r.counter = true;
          if (e.kind === 'comboHit' && e.amount > 0) {
            r.hit = true;
            r.damage += e.amount;
          }
        } else if (e.kind === 'comboHit' && e.amount > 0) {
          r.gotHit = true;
          const a = e.object ? sources[e.side].get(e.object.handle) : attacks[e.side];
          if (a?.frame > r.frame && ['airMelee', 'airBulletSkill'].includes(a.kind))
            r.stuffed = true;
        }
      });
    },
  };
  function finalizeFrame(s: BattleState) {
    each((r) => {
      r.frames++;
      const q = s.players[1 - r.side];
      if (r.hit && q.realLimit >= 100) r.limit100 = true;
      if (!r.behavior && q.positionY <= 0) r.behavior = 'passiveLanding';
    });
    while (active.length && active[0].frame + windowFrames <= frame) active.shift();
  }
  return { sides: [{}, {}], tap, stats, setState, finalizeFrame, rows };
}

export function summarize(
  rows: Pick<
    TechWindow,
    | 'hit'
    | 'counter'
    | 'guard'
    | 'gotHit'
    | 'stuffed'
    | 'limit100'
    | 'damage'
    | 'attacks'
    | 'behavior'
  >[],
) {
  const metrics: Record<string, number | null> = {};
  for (const key of ['hit', 'counter', 'guard', 'gotHit', 'stuffed', 'limit100', 'damage'] as const)
    metrics[key] = mean(rows, (r) => r[key]);
  return {
    n: rows.length,
    ...metrics,
    distinctAttackIds: [...new Set(rows.flatMap((r) => r.attacks))].sort((a, b) => a - b),
    behaviors: Object.fromEntries(
      behaviors.map((k) => [k, rows.filter((r) => (r.behavior ?? 'unresolved') === k).length]),
    ),
  };
}
