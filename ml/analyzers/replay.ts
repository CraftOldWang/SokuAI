/**
 * 【ml/analyzers/ 对局分析层】用带观察点的仿真逐帧重演对局。
 * 把输入、动作和物件来源串起来，供压制分析与分支试验使用。
 */

import type { BattleData, PlayerState, BattleState, Side } from '../../battle/types.ts';
// 链路六 · 向分析进程加载的游戏规则插入观测点，逐帧回放并记录动作、防御接触及对象来源。
import { getInstrumentedEngine } from '../../battle/instrumentation.ts';
export const { advance, loadMatchData, startMatch, fighting, initialize, stepper } =
  await getInstrumentedEngine();
export const ids = [0, 2, 3, 5, 6, 7, 9, 14, 17, 18];
/** 标记回放中的防御姿势，供估算防御结束帧。 */
export const guard = (id: number) => id >= 150 && id <= 166;
/** 标记地面和空中的破防动作。 */
export const crush = (id: number) => id === 143 || id === 145;
/** 以离最近版边的距离为准，距离不超过 160 时记为版边。 */
export const zone = (x: number) => (Math.min(x - 40, 1240 - x) <= 160 ? 'corner' : 'mid');
/** 按动作编号标注回放中的防御姿态。 */
export const stance = (id: number) =>
  id === 158 ? 'air' : id >= 159 ? 'wrong' : id >= 154 ? 'crouch' : 'stand';
/** 累加当前姿势到序列结束的帧数，扣除已过时间并计入命中停顿。 */
export function remaining(data: BattleData, p: PlayerState) {
  const group = data.actionSequences(p.characterId, p.actionId);
  if (group.kind !== 'ok') return 0;
  const ring = group.sequences;
  const poses = ring[p.sequenceId % ring.length].poses;
  return poses.slice(p.poseId).reduce((n, q) => n + q.duration, 0) - p.poseFrame + p.hitstop;
}
/** 按动作编号区分结界、跳跃、后撤和各类反击，未归类时返回 null。 */
export function defenderMove(id: number) {
  if (id >= 220 && id <= 226 && id !== 221) return 'BE';
  if (id >= 208 && id <= 212) return 'HJ';
  if (id >= 6 && id <= 8) return 'jump';
  if (id === 201 || id === 203) return 'backdash';
  if (id >= 300 && id < 700) return id >= 500 ? 'skill/card' : id < 400 ? 'jab/melee' : 'shot';
  return null;
}
const commandSeq: Record<number, number> = {
  410: 2,
  414: 2,
  411: 3,
  415: 3,
  412: 5,
  416: 5,
  560: 8,
  561: 8,
  565: 9,
  566: 9,
  570: 10,
  571: 10,
  572: 10,
  573: 10,
};
/** 按席位和句柄定位仍在场的物件，槽位已复用时返回 null。 */
export const live = (state: BattleState, side: number, handle: number | null) => {
  if (handle === null) return null;
  const obj = state.objectManagers[side].slots[handle & 65535];
  return obj?.handle === handle ? obj : null;
};
type ActorSource = {
  id?: number;
  owner?: number;
  handle?: number;
  actionId: number;
  sequenceId: number;
};
/** 为双方记录指令、动作、派生物件和防御接触，供回放推进时回填结果。 */
export function observer(data: BattleData) {
  const rounds: { first: number; last?: number }[] = [];
  type Row = {
    f: number;
    id: number;
    round: number;
    from: number;
    delay: number | null;
    firstProjectile?: number;
    returnDistance?: number | null;
    accepted?: number;
    released?: number;
  };
  interface Trace {
    actions: Row[];
    contacts: {
      f: number;
      round: number;
      source: number;
      seq: number;
      handle: number | null;
      a: number | null;
      start: number | null;
      /** 标记回放中的防御姿势，供估算防御结束帧。 */
      guard: number;
      /** 以离最近版边的距离为准，距离不超过 160 时记为版边。 */
      zone: string;
      distance: number | null;
      cover: boolean;
      recovery?: number | null;
    }[];
    events: {
      f: number;
      kind: string;
      id: number | undefined;
      amount: number;
      handle?: number;
      a?: number;
      start?: number;
      /** 以离最近版边的距离为准，距离不超过 160 时记为版边。 */
      zone?: string;
      distance?: number | null;
      cover?: boolean;
    }[];
    exits: { f: number; id: number }[];
    coverage: [number, number][];
    current: Row | null;
    command: Row | null;
    lastWrite?: Row | null;
    trade?: { frame: number; id: number };
    follower: number | null;
    dispatches: number;
    first: number | null;
    sources: Map<number, Row>;
  }
  const sides: Trace[] = [0, 1].map(() => ({
    actions: [],
    contacts: [],
    events: [],
    exits: [],
    coverage: [],
    current: null,
    sources: new Map(),
    follower: null,
    command: null,
    dispatches: 0,
    first: null,
  }));
  function context(n: { state: BattleState }, side: number) {
    const s = sides[side],
      opp = n.state.players[1 - side],
      m = live(n.state, side, s.follower);
    const distance = m
      ? Math.round(Math.hypot(m.positionX - opp.positionX, m.positionY - opp.positionY) * 100) / 100
      : null;
    const cover = hasCover(n.state, side, s);
    return { zone: zone(opp.positionX), distance, cover };
  }
  function hasCover(state: BattleState, side: number, s: Trace) {
    return state.objectManagers[side].slots.some(
      (o) =>
        o?.actionId === 801 &&
        o.sequenceId === 0 &&
        o.collisionLimit > 0 &&
        o.collisionType === 0 &&
        s.sources.get(o.handle)?.id === 412,
    );
  }
  const tap = {
    action(n: { state: BattleState }, p: PlayerState, id: number) {
      const s = sides[p.id],
        f = n.state.frame + 1;
      if (n.state.matchState !== fighting) return;
      if (guard(p.actionId) && !guard(id)) s.exits.push({ f, id });
      if ((id >= 300 && id < 700) || defenderMove(id) || [200, 202, 204, 214].includes(id)) {
        const row = {
          f,
          id,
          from: p.actionId,
          round: n.state.currentRound,
          delay: s.first !== null && s.current?.id === p.actionId ? s.dispatches - s.first : null,
        };
        if (p.characterId === 5) Object.assign(row, context(n, p.id));
        s.actions.push(row);
        s.current = row;
      } else s.current = null;
      s.first = null;
      s.dispatches = 0;
    },
    dispatch(n: { state: BattleState }, p: PlayerState, t: { flag20: boolean }) {
      const s = sides[p.id];
      if (!s.current || p.actionId < 300) return;
      s.dispatches++;
      if (
        t.flag20 &&
        p.collisionType !== 0 &&
        p.collisionType !== 3 &&
        !p.mem[2124] &&
        !p.mem[2125]
      )
        s.first ??= s.dispatches;
    },
    spawn(
      n: { state: BattleState },
      o: import('../../battle/types.ts').BattleObject,
      parent: ActorSource,
    ) {
      const s = sides[o.owner];
      if (n.state.players[o.owner].characterId !== 5) return;
      if (o.actionId === 899 && o.sequenceId === 0 && o.layer === -1 && parent.id === o.owner)
        s.follower = o.handle;
      const origin =
        parent.handle === undefined
          ? s.current
          : parent.handle === s.follower
            ? s.command
            : s.sources.get(parent.handle);
      if (origin) s.sources.set(o.handle, origin);
      if (origin?.id === 412 && o.actionId === 801 && o.sequenceId === 0)
        origin.firstProjectile ??= n.state.frame + 1;
    },
    sequence(
      n: { state: BattleState },
      o: import('../../battle/types.ts').BattleObject,
      id: number,
    ) {
      const s = sides[o.owner];
      if (s?.follower !== o.handle || n.state.players[o.owner].characterId !== 5) return;
      if (o.sequenceId === 8 && id === 0 && s.command)
        s.command.returnDistance = context(n, o.owner).distance;
      if (id === 6 && [602, 605].includes(n.state.players[o.owner].actionId)) s.command = s.current;
      else if (o.sequenceId === 0 && id > 0) {
        // The player may have cancelled in input dispatch after writing the mailbox this tick.
        const origin = s.lastWrite ?? s.current;
        s.command = origin && commandSeq[origin.id] === id ? origin : null;
        if (s.command) {
          s.command.accepted = n.state.frame + 1;
          Object.assign(s.command, { receiptDistance: context(n, o.owner).distance });
        }
      }
    },
    block(n: { state: BattleState }, t: ActorSource, p: PlayerState) {
      const side = 1 - p.id,
        s = sides[side];
      if (
        (t.owner ?? t.id) !== side ||
        n.state.players[side].characterId !== 5 ||
        n.state.matchState !== fighting ||
        !(guard(p.actionId) || crush(p.actionId))
      )
        return;
      const origin =
        t.handle === undefined
          ? s.current
          : t.handle === s.follower
            ? s.command
            : s.sources.get(t.handle);
      const row = {
        f: n.state.frame + 1,
        round: n.state.currentRound,
        source: t.actionId,
        seq: t.sequenceId,
        handle: t.handle ?? null,
        a: origin?.id ?? (t.handle === undefined ? t.actionId : null),
        start: origin?.f ?? null,
        guard: p.actionId,
        ...context(n, side),
      };
      s.contacts.push(row);
    },
  };
  let current: BattleState;
  const stats = {
    event(e: import('../../battle/types.ts').EngineEvent) {
      const s = sides[e.side],
        f = current.frame + 1;
      if (
        e.kind === 'spiritSpent' &&
        commandSeq[e.actionId!] &&
        current.players[e.side].characterId === 5
      ) {
        s.lastWrite = s.current;
        if (s.current) s.current.released = f;
      }
      if (e.kind === 'comboHit' && current.players[e.side].characterId === 5) {
        const h = e.object?.handle,
          origin = h === undefined ? s.current : h === s.follower ? s.command : s.sources.get(h);
        s.events.push({
          f,
          kind: e.kind,
          id: e.actionId,
          amount: e.amount,
          handle: h,
          a: origin?.id,
          start: origin?.f,
          ...context({ state: current }, e.side),
        });
        return;
      }
      if (
        [
          'comboHit',
          'wrongblock',
          'guardCrush',
          'borderEscape',
          'spiritBlocked',
          'spiritOrbBlocked',
          'counterHit',
          'hit',
        ].includes(e.kind)
      )
        s.events.push({
          f,
          kind: e.kind,
          id: e.actionId,
          amount: e.amount,
          handle: e.object?.handle,
        });
    },
  };
  return {
    tap,
    sides,
    stats,
    rounds,
    /** 在原地推进前绑定当前战局，供引擎观察点读取。 */
    setState(state: BattleState) {
      current = state;
      if (state.matchState === fighting) {
        const r = (rounds[state.currentRound] ??= { first: state.frame + 1 });
        r.last = state.frame + 1;
      }
    },
    /** 在推进完成后补全本帧接触记录的恢复时机。 */
    finalizeFrame(state: BattleState) {
      for (const side of [0, 1]) {
        const s = sides[side],
          p = state.players[1 - side];
        if (
          state.matchState === fighting &&
          state.players[side].characterId === 5 &&
          hasCover(state, side, s)
        ) {
          const prev = s.coverage.at(-1);
          if (prev?.[1] === state.frame - 1) prev[1] = state.frame;
          else s.coverage.push([state.frame, state.frame]);
        }
        for (let i = s.contacts.length - 1; i >= 0 && s.contacts[i].f === state.frame; i--) {
          const c = s.contacts[i];
          c.recovery = guard(p.actionId) ? state.frame + remaining(data, p) : null;
        }
      }
    },
  };
}
// Single-owner stepping. advanceFrame reads the old players' color at 272..275 for afterimages.
// Preserve those bytes and the memory image sizes. Snapshots passed to independent branches use structuredClone.
/** 原地推进并返回最终状态，onFrame 返回 false 可提前停下，保留分支需复制状态。 */
export function walk(
  replay: import('../../battle/types.ts').ParsedReplay,
  data: BattleData,
  obs: {
    sides: { follower?: number | null }[];
    tap?: typeof globalThis.pressureTap;
    stats?: import('../../battle/types.ts').BattleStats;
    setState(state: BattleState): void;
    finalizeFrame(state: BattleState): void;
  },
  onFrame?: (state: BattleState) => unknown,
) {
  const previous = globalThis.pressureTap;
  globalThis.pressureTap = null;
  const state = initialize(replay, data, {});
  for (let side = 0; side < 2; side++)
    obs.sides[side].follower =
      state.objectManagers[side].slots.find(
        (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
      )?.handle ?? null;
  globalThis.pressureTap = obs.tap;
  try {
    const step = stepper(state, data, obs.stats);
    while (state.inputIndex < replay.frameCount && state.matchState !== 5) {
      if (state.frame > replay.frameCount + 10000) throw Error('Replay stalled');
      obs.setState(state);
      step(
        replay.player1.inputWords[state.inputIndex],
        replay.player2.inputWords[state.inputIndex],
      );
      obs.finalizeFrame(state);
      if (onFrame?.(state) === false) break;
    }
    return state;
  } finally {
    globalThis.pressureTap = previous;
  }
}
