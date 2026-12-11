// 链路六 · 向分析进程加载的游戏规则插入观测点，逐帧回放并记录动作、防御接触及对象来源。
// Analysis-only observation points in the local port. The file on disk is never rewritten.
// Fail closed if the pinned port changes. All observers run after/beside the original operation.
import { registerHooks } from 'node:module';
import { readFile } from 'node:fs/promises';
const rules = new URL('../../battle/game-rules.mjs', import.meta.url).href;
const taps = [
  ['function Y(n, i, t) {', 'if (!h1(i)) globalThis.pressureTap?.action(n,i,t);'],
  ['function ur(n, i, t, a) {', 'if (!h1(i)) globalThis.pressureTap?.action(n,i,t);'],
  ['function Oxi(n, i) {\n  let t = ft(n, i);', 'globalThis.pressureTap?.dispatch(n,i,t);'],
  ['function D(n, i, t) {', 'if (i.actionId === 899) globalThis.pressureTap?.sequence(n,i,t);'],
  [
    'function hBi(n, i, t, a, c) {',
    'const result = pressureBlock(n,i,t,a,c); if(result) globalThis.pressureTap?.block(n,t,a); return result; }\nfunction pressureBlock(n,i,t,a,c){',
  ],
  ['    Y(n, P, c.actionId),', 'globalThis.pressureTap?.spawn(n,P,p),'],
];
const hook = registerHooks({
  load(url, ctx, next) {
    const response = next(url, ctx);
    if (url !== rules) return response;
    let source = response.source.toString().replaceAll('\r\n', '\n');
    for (const [needle, addition] of taps) {
      // 每个观测点在规则源码中必须恰好出现一次，防止引擎更新后插错位置。
      if (source.split(needle).length !== 2)
        throw Error('Unsupported engine observation point: ' + needle);
      source = source.replace(needle, () => needle + '\n' + addition);
    }
    return { ...response, source };
  },
});
export const { advance, loadMatchData, startMatch } = await import('../../battle/engine.mjs');
export const { Ha: fighting, Ma: initialize } = await import(rules);
hook.deregister();
const { parseReplayBinary } = await import('../../ml/export-dataset.mjs');
export async function readReplay(path, item) {
  const bytes = await readFile(path);
  const replay = parseReplayBinary(bytes);
  if (
    !item.verified.ok ||
    bytes.length !== item.bytes ||
    replay.frameCount !== item.verified.frameCount ||
    replay.player1.character.id !== item.characters[0] ||
    replay.player2.character.id !== item.characters[1]
  )
    throw Error('Replay/manifest mismatch: ' + item.id);
  return replay;
}
export const ids = [0, 2, 3, 5, 6, 7, 9, 14, 17, 18];
export const guard = (id) => id >= 150 && id <= 166;
export const crush = (id) => id === 143 || id === 145;
export const zone = (x) => (Math.min(x - 40, 1240 - x) <= 160 ? 'corner' : 'mid');
export const stance = (id) =>
  id === 158 ? 'air' : id >= 159 ? 'wrong' : id >= 154 ? 'crouch' : 'stand';
export function remaining(data, p) {
  const ring = data.actionSequences(p.characterId, p.actionId).sequences;
  const poses = ring[p.sequenceId % ring.length].poses;
  return poses.slice(p.poseId).reduce((n, q) => n + q.duration, 0) - p.poseFrame + p.hitstop;
}
export function defenderMove(id) {
  if (id >= 220 && id <= 226 && id !== 221) return 'BE';
  if (id >= 208 && id <= 212) return 'HJ';
  if (id >= 6 && id <= 8) return 'jump';
  if (id === 201 || id === 203) return 'backdash';
  if (id >= 300 && id < 700) return id >= 500 ? 'skill/card' : id < 400 ? 'jab/melee' : 'shot';
  return null;
}
const commandSeq = {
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
export const live = (state, side, handle) => {
  const obj = state.objectManagers[side].slots[handle & 65535];
  return obj?.handle === handle ? obj : null;
};
export function observer(data) {
  const rounds = [];
  const sides = [0, 1].map(() => ({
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
  function context(n, side) {
    const s = sides[side],
      opp = n.state.players[1 - side],
      m = live(n.state, side, s.follower);
    const distance = m
      ? Math.round(Math.hypot(m.positionX - opp.positionX, m.positionY - opp.positionY) * 100) / 100
      : null;
    const cover = hasCover(n.state, side, s);
    return { zone: zone(opp.positionX), distance, cover };
  }
  function hasCover(state, side, s) {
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
    action(n, p, id) {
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
    dispatch(n, p, t) {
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
    spawn(n, o, parent) {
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
    sequence(n, o, id) {
      const s = sides[o.owner];
      if (s?.follower !== o.handle || n.state.players[o.owner].characterId !== 5) return;
      if (o.sequenceId === 8 && id === 0 && s.command)
        s.command.returnDistance = context(n, o.owner).distance;
      if (id === 6 && [602, 605].includes(n.state.players[o.owner].actionId)) s.command = s.current;
      else if (o.sequenceId === 0 && id > 0) {
        // The player may have cancelled in input dispatch after writing the mailbox this tick.
        const origin = s.lastWrite ?? s.current;
        s.command = commandSeq[origin?.id] === id ? origin : null;
        if (s.command) {
          s.command.accepted = n.state.frame + 1;
          Object.assign(s.command, { receiptDistance: context(n, o.owner).distance });
        }
      }
    },
    block(n, t, p) {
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
  let current;
  const stats = {
    event(e) {
      const s = sides[e.side],
        f = current.frame + 1;
      if (
        e.kind === 'spiritSpent' &&
        commandSeq[e.actionId] &&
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
    setState(state) {
      current = state;
      if (state.matchState === fighting) {
        const r = (rounds[state.currentRound] ??= { first: state.frame + 1 });
        r.last = state.frame + 1;
      }
    },
    finalizeFrame(state) {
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
export const { replayStepper: stepper } = await import('../../battle/advance-frame.mjs');
export function walk(replay, data, obs, onFrame) {
  globalThis.pressureTap = null;
  const state = initialize(replay, data, {});
  for (let side = 0; side < 2; side++)
    obs.sides[side].follower =
      state.objectManagers[side].slots.find(
        (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
      )?.handle ?? null;
  globalThis.pressureTap = obs.tap;
  const step = stepper(state, data, obs.stats);
  while (state.inputIndex < replay.frameCount && state.matchState !== 5) {
    if (state.frame > replay.frameCount + 10000) throw Error('Replay stalled');
    obs.setState(state);
    step(replay.player1.inputWords[state.inputIndex], replay.player2.inputWords[state.inputIndex]);
    obs.finalizeFrame(state);
    if (onFrame?.(state) === false) break;
  }
  globalThis.pressureTap = null;
  return state;
}
