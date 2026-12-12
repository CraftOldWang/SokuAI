import { readReplay } from '../replay-io.ts';
import type { Side, PlayerState, BattleData, BattleState } from '../../../battle/types.ts';
// 链路六 · 从录像的命中事件还原妖梦连段起手，供快照提取和人类基准共用。
import { observer, walk, fighting } from '../../analyzers/replay.ts';
import { resolve } from 'node:path';
import { names } from '../../analyzers/action-names.ts';

export const confirmable = new Set([
  300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 311, 330, 520, 521, 540, 541, 560, 561,
]);
export const special = new Set([305, 520, 521, 540, 541, 560, 561]);
export const zone = (x: number) => (x <= 120 || x >= 1160 ? 'corner' : 'mid');
export const hitstun = (id: number) => id >= 50 && id < 150;
export const spell = (id: number) => id >= 600 && id < 690;
const labels: Record<number, string> = {
  300: '5A',
  301: 'far 5A',
  305: 'DA',
  306: 'j.A',
  307: 'j.6A',
  308: 'j.2A',
  309: 'j.8A',
};
export const label = (id: number) => labels[id] ?? names[id] ?? String(id);
export const pct = (n: number | null | undefined) => (n == null ? '—' : (100 * n).toFixed(1) + '%');
export const mean = <T>(rows: readonly T[], get: (row: T) => unknown) =>
  rows.length ? rows.reduce((sum: number, r: T) => sum + Number(get(r)), 0) / rows.length : null;

// Use the attacking object's originating player action for delayed Myon and
// projectile hits. Never attribute a lingering projectile to the current pose.
export function observeTrades(obs: ReturnType<typeof observer>) {
  const action = obs.tap.action;
  obs.tap.action = (ctx: { state: BattleState }, p: PlayerState, id: number) => {
    // Both attack boxes were captured before collisions. The first side's hit
    // can put the second attacker in hitstun before its damage event is emitted.
    if (hitstun(id) && p.actionId >= 300 && p.actionId < 690) {
      obs.sides[p.id].trade = { frame: ctx.state.frame + 1, id: p.actionId };
    }
    action(ctx, p, id);
  };
  return obs;
}
// 延迟命中按攻击对象追溯发招动作；同帧相杀时，本体可能已进入受击动作。
export function source(
  event: import('../../../battle/types.ts').EngineEvent,
  history: Record<string, any>,
  frame: number,
) {
  const handle = event.object?.handle;
  if (handle === undefined) {
    if (hitstun(event.actionId ?? -1) && history.trade?.frame === frame) return history.trade.id;
    return event.actionId ?? -1;
  }
  return (
    (handle === history.follower ? history.command : history.sources.get(handle))?.id ??
    event.actionId ??
    -1
  );
}

// comboReset is emitted *before* the first comboHit, even for consecutive
// one-hit strings. Consume events in engine order, including multi-hit ticks.
export async function scan(
  root: string,
  row: Record<string, any>,
  sides: number[],
  data: BattleData,
  callbacks: Parameters<typeof scanReplay>[3] = {},
) {
  const replay = await readReplay(resolve(root, row.file), row);
  return scanReplay(replay, sides, data, callbacks);
}
export interface Opening {
  side: Side;
  frame: number;
  round: number;
  starter: number;
  finisher: number;
  x: number;
  air: boolean;
  zone: string;
  hits: number;
  damage: number;
  limit: number;
}
export function scanReplay(
  replay: Awaited<ReturnType<typeof readReplay>>,
  sides: number[],
  data: BattleData,
  {
    onOpening,
    onFrame,
  }: {
    onOpening?: (row: Opening, state: BattleState, obs: ReturnType<typeof observer>) => unknown;
    onFrame?: (state: BattleState, obs: ReturnType<typeof observer>) => unknown;
  } = {},
) {
  const obs = observeTrades(observer(data)),
    current: (Opening | null)[] = [null, null],
    openings: Opening[] = [];
  const starts: Opening[] = [];
  let state: BattleState, round: number, frame: number;
  const setState = obs.setState,
    record = obs.stats.event;
  obs.setState = (s: BattleState) => {
    state = s;
    frame = s.frame + 1;
    if (round !== s.currentRound || s.matchState !== fighting) current.fill(null);
    round = s.currentRound;
    setState(s);
  };
  obs.stats.event = (e: import('../../../battle/types.ts').EngineEvent) => {
    record(e);
    if (!sides.includes(e.side) || state.matchState !== fighting) return;
    if (e.kind === 'comboReset') current[e.side] = null;
    if (e.kind !== 'comboHit') return;
    const q = state.players[1 - e.side],
      id = source(e, obs.sides[e.side], frame);
    let c = current[e.side];
    if (!c) {
      c = {
        side: e.side,
        frame,
        round,
        starter: id,
        x: q.positionX,
        air: q.positionY > 0,
        zone: zone(q.positionX),
        hits: 0,
        damage: 0,
        limit: 0,
        finisher: id,
      };
      current[e.side] = c;
      openings.push(c);
      starts.push(c);
    }
    c.hits += e.hits ?? 1;
    c.damage += e.amount;
    c.limit = Math.max(c.limit, q.realLimit);
    if (e.amount > 0) c.finisher = id;
  };
  try {
    walk(replay, data, obs, (s: BattleState) => {
      for (const side of sides) {
        const c = current[side],
          q = s.players[1 - side];
        if (c && s.currentRound === c.round) c.limit = Math.max(c.limit, q.realLimit);
      }
      for (const c of starts) onOpening?.(c, s, obs);
      starts.length = 0;
      return onFrame?.(s, obs);
    });
  } finally {
    globalThis.pressureTap = null;
  }
  return openings.filter((c) => c.damage > 0);
}

export function validStart(
  c: Record<string, any>,
  state: BattleState,
  isStarter = (id: number) => confirmable.has(id),
) {
  const p = state.players[c.side],
    q = state.players[1 - c.side];
  return (
    c.frame === state.frame &&
    state.currentRound === c.round &&
    state.matchState === fighting &&
    isStarter(c.starter) &&
    c.damage > 0 &&
    q.hp > 2000 &&
    p.hp > 0 &&
    c.limit < 100 &&
    hitstun(q.actionId) &&
    !hitstun(p.actionId)
  );
}
