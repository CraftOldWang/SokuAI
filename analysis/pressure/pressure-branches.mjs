// 链路六 · 从实战压制衔接中挑选样本，重建局面后分支试跑防守、抢招和脱压输入。
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { walk, observer, readReplay, stepper, guard, fighting, live } from './pressure-engine.mjs';
import { buckets, byCount, inc, netGap } from './pressure-mining.mjs';
const scripts = {
  300: [16],
  301: [16],
  320: [16],
  321: [16],
  322: [16],
  323: [16],
  330: [20],
  303: [18],
  311: [18],
  302: [24],
  304: [26],
  306: [16],
  307: [24],
  308: [18],
  309: [17],
  400: [32],
  401: [40],
  402: [34],
  404: [32],
  406: [34],
  410: [64],
  411: [72],
  412: [66],
  414: [64],
  415: [72],
  416: [66],
  560: [2, 0, 34],
};
const rank = (s) => createHash('sha256').update(s).digest().readUInt32LE(0);
export function samples(perspectives) {
  const counts = {},
    cells = new Map();
  for (const p of perspectives)
    for (const t of p.transitions) {
      // 候选限于被防后的衔接，必须有已知延迟和可执行的后续招式脚本。
      if (!t.onBlock || t.delay === null || !scripts[t.b] || t.handle !== null) continue;
      const pair = t.a + '>' + t.b;
      inc(counts, pair);
      const key = [p.opponent, t.zone, pair].join('/');
      const order = rank([p.replay, p.side, t.frame].join('/'));
      if (!cells.has(key) || order < cells.get(key).order)
        cells.set(key, { order, pair, replay: p.replay, side: p.side, opponent: p.opponent, ...t });
    }
  const top = new Set([
    ...byCount(counts)
      .slice(0, 5)
      .map((x) => x[0]),
    '304>560',
  ]);
  return {
    selectionCounts: counts,
    pairs: [...top],
    snapshots: [...cells.values()].filter((s) => top.has(s.pair)),
  };
}
const away = (p, q) =>
  p.positionX > q.positionX ? 8 : p.positionX < q.positionX ? 4 : p.direction === 1 ? 4 : 8;
const world = (word, p) =>
  p.direction === 1 ? word : (word & ~12) | ((word & 4) << 1) | ((word & 8) >> 1);
const hold = (p, q, low) => away(p, q) | (low ? 2 : 0);
export function forkObserver(base, data, state) {
  const obs = observer(data);
  base.sides.forEach((s, i) => {
    const sources = new Map([...s.sources].filter(([h]) => live(state, i, h)));
    Object.assign(
      obs.sides[i],
      structuredClone({
        current: s.current,
        command: s.command,
        lastWrite: s.lastWrite,
        sources,
        first: s.first,
        dispatches: s.dispatches,
        follower: s.follower,
      }),
    );
  });
  return obs;
}
function makeBranch(seed, data, base) {
  const state = structuredClone(seed),
    obs = forkObserver(base, data, state),
    step = stepper(state, data, obs.stats);
  return {
    state,
    obs,
    step: (side, attack, defend) => {
      globalThis.pressureTap = obs.tap;
      obs.setState(state);
      step(side === 0 ? attack : defend, side === 0 ? defend : attack);
      obs.finalizeFrame(state);
    },
  };
}
function predictedTicks(seed, data, base, s, low) {
  const { state, obs, step } = makeBranch(seed, data, base);
  const ticks = [],
    observe = obs.tap.dispatch,
    attacker = obs.sides[s.side];
  let age = null;
  obs.tap.dispatch = (n, p, t) => {
    observe(n, p, t);
    if (p.id !== s.side) return;
    if (attacker.current?.f === s.start && attacker.first !== null)
      age = attacker.dispatches - attacker.first;
    else if (age !== null) age++;
    if (age !== null) ticks[age] = state.frame + 1;
  };
  for (let i = 0; i < 100 && ticks.length < 15 && state.matchState === fighting; i++) {
    const d = state.players[1 - s.side],
      y = state.players[s.side];
    step(s.side, 0, hold(d, y, low));
  }
  return ticks;
}
export function jabDirection(input, p, q) {
  const back = away(p, q),
    forward = back === 8 ? 4 : 8;
  return { '5A': 0, '4A': back, '2A': 2, '6A': forward, '3A': forward | 2 }[input];
}
// Probe the specified jab inputs with this character, spacing and input history. Pick the earliest live attack box.
export function chooseJab(seed, data, base, s, inputs = ['5A', '4A']) {
  const trials = [];
  for (const input of inputs) {
    const back = input === '4A';
    const { state, obs, step } = makeBranch(seed, data, base);
    let active = null,
      action = null,
      start = null;
    for (let i = 0; i < 95 && state.matchState === fighting; i++) {
      const p = state.players[1 - s.side],
        y = state.players[s.side];
      step(s.side, 0, jabDirection(input, p, y) | (i % 2 === 0 ? 16 : 0));
      const a = obs.sides[1 - s.side].actions.find((x) => x.id >= 300 && x.id < 400);
      if (!a || p.actionId !== a.id) continue;
      start = a.f;
      action = a.id;
      if (
        data.actionSequences(p.characterId, p.actionId).sequences[p.sequenceId].poses[
          p.framePoseId ?? p.poseId
        ]?.hitBoxes?.length
      ) {
        active = state.frame;
        break;
      }
    }
    trials.push({ input, back, action, start, active });
  }
  const best = [...trials].sort((a, b) => (a.active ?? Infinity) - (b.active ?? Infinity))[0];
  return { trials, back: best.back, input: best.input };
}
function trial(seed, data, base, s, tick, delay, response, jab, low) {
  const { state, obs, step } = makeBranch(seed, data, base);
  const a = obs.sides[s.side],
    d = obs.sides[1 - s.side],
    recipe = scripts[s.b];
  const guard0 = base.sides[s.side].contacts.findLast((x) => x.f === s.frame);
  const result = {
    delay,
    response,
    target: tick ?? null,
    start: null,
    actualDelay: null,
    link: false,
    firstContact: null,
    gap: null,
    outcome: null,
    defenderAction: null,
    defenderFrame: null,
    counterHit: false,
    spiritBlocked: 0,
    orbBlocked: 0,
    youmuDamage: 0,
    defenderDamage: 0,
  };
  const sp0 = seed.players[1 - s.side].spirit,
    max0 = seed.players[1 - s.side].maxSpirit;
  let planned = null,
    escapeAt = null,
    escapeId = null;
  const border = response === 'BE2' || response === 'BE4';
  let hadActive = false;
  const incoming = new Map(),
    record = obs.stats.event.bind(obs.stats);
  const hasAttackBox = (p) =>
    !!data.actionSequences(p.characterId, p.actionId).sequences[p.sequenceId]?.poses[
      p.framePoseId ?? p.poseId
    ]?.hitBoxes.length;
  obs.stats.event = (e) => {
    if (e.side === 1 - s.side && e.kind === 'hit') {
      const p = state.players[s.side],
        f = state.frame + 1;
      const target = a.current?.f === tick && a.current?.id === s.b;
      incoming.set(
        f,
        target
          ? hasAttackBox(p)
            ? 'active'
            : hadActive
              ? 'recovery'
              : 'startup'
          : f <= tick
            ? 'beforeB'
            : 'afterB',
      );
    }
    record(e);
  };
  // All four defender scripts run from the same blocked frame, including when a cancel window is missing.
  for (
    let i = 0;
    i < Math.max(85, (tick ?? seed.frame) - seed.frame + 75) && state.matchState === fighting;
    i++
  ) {
    const p = state.players[s.side],
      q = state.players[1 - s.side],
      f = state.frame + 1;
    const offset = tick === undefined ? -1 : f - tick + recipe.length - 1;
    const input = offset >= 0 && offset < recipe.length ? world(recipe[offset], p) : 0;
    let defend = hold(q, p, low);
    if (response === 'mash') defend = (jab.back ? away(q, p) : 0) | (i % 2 === 0 ? 16 : 0);
    if (response === 'HJ') defend = escapeAt === null ? (i === 0 ? 2 : 129) : 1;
    if (border && escapeAt === null)
      defend = (response === 'BE4' ? away(q, p) : 2) | (i % 2 === 0 ? 128 : 0);
    step(s.side, input, defend);
    if (!planned && tick !== undefined)
      planned = a.actions.find((x) => x.id === s.b && x.f === tick) ?? null;
    if (planned && !hadActive)
      hadActive =
        (a.current === planned && hasAttackBox(p)) ||
        state.objectManagers[s.side].slots.some(
          (o) =>
            o &&
            a.sources.get(o.handle) === planned &&
            ((o.actionId === 800 && o.sequenceId === 1) ||
              (o.actionId === 801 && o.sequenceId === 0)),
        ) ||
        !!planned.accepted;
    if (!result.defenderAction) {
      const move = d.actions.find((x) =>
        response === 'mash'
          ? x.id >= 300 && x.id < 400
          : response === 'HJ'
            ? x.id >= 208 && x.id <= 212
            : border
              ? x.id >= 220 && x.id <= 226
              : false,
      );
      if (move) {
        result.defenderAction = move.id;
        result.defenderFrame = move.f;
        escapeAt = move.f;
        escapeId = move.id;
      }
    }
  }
  const enemy = d.events.filter((e) => e.kind === 'comboHit'),
    hits = a.events.filter((e) => e.kind === 'comboHit'),
    contacts = planned ? a.contacts.filter((c) => c.start === planned.f && c.a === s.b) : [],
    ownHits = planned ? hits.filter((c) => c.start === planned.f && c.a === s.b) : [];
  const first = [...contacts.map((c) => ({ ...c, kind: 'block' })), ...ownHits].sort(
    (x, y) => x.f - y.f,
  )[0];
  result.start = planned?.f ?? null;
  result.actualDelay = planned?.delay ?? null;
  result.inputAction = a.actions.find((x) => x.f === tick)?.id ?? null;
  result.link = !!planned && planned.from !== s.a;
  result.receipt = planned?.accepted ?? null;
  result.firstContact = first?.f ?? null;
  const prior = first
    ? (a.contacts.filter((c) => c !== first && c.f < first.f).at(-1) ?? guard0)
    : null;
  result.gap = first ? netGap(prior, first.f, d.exits) : null;
  result.counterHit =
    !!first &&
    first.kind === 'comboHit' &&
    a.events.some((e) => e.kind === 'counterHit' && e.f === first.f && e.handle === first.handle);
  result.guardCrush = !!first && [143, 145].includes(first.guard);
  result.stuffedAt = enemy[0]?.f ?? null;
  result.interruption =
    result.stuffedAt === null ? null : (incoming.get(result.stuffedAt) ?? 'unknown');
  result.otherContact =
    a.contacts.some((c) => !planned || c.start !== planned.f) || hits.length > ownHits.length;
  result.defenderDamage = hits.reduce((sum, e) => sum + e.amount, 0);
  result.youmuDamage = enemy.reduce((sum, e) => sum + e.amount, 0);
  for (const e of d.events) {
    if (e.kind === 'spiritBlocked') result.spiritBlocked += e.amount;
    if (e.kind === 'spiritOrbBlocked') result.orbBlocked += e.amount;
  }
  result.spiritDelta = state.players[1 - s.side].spirit - sp0;
  result.maxSpiritDelta = state.players[1 - s.side].maxSpirit - max0;
  result.outcome =
    first?.kind === 'block'
      ? result.guardCrush
        ? 'crush'
        : 'block'
      : first
        ? 'hit'
        : enemy.length && ['beforeB', 'startup', 'active'].includes(result.interruption)
          ? 'stuffed'
          : !planned
            ? 'noAction'
            : enemy.length
              ? 'punished'
              : s.b === 560 && !planned.accepted
                ? 'commandLost'
                : 'whiff';
  result.escapeResult =
    response === 'HJ' || border
      ? escapeId === null || (first && first.f < escapeAt)
        ? 'notActivatedBeforeContact'
        : ownHits.some((h) => h.f >= escapeAt)
          ? 'caughtByB'
          : hits.some((h) => h.f >= escapeAt)
            ? 'caughtByOther'
            : contacts.some((c) => c.f >= escapeAt)
              ? 'reblocked'
              : 'escaped'
      : null;
  return result;
}
export async function verify(perspectives, manifest, root, data) {
  const selection = samples(perspectives),
    results = [],
    skips = [];
  const grouped = Map.groupBy(selection.snapshots, (s) => s.replay);
  for (const [replayId, rows] of grouped) {
    const item = manifest.replays.find((i) => i.id === replayId);
    const replay = await readReplay(resolve(root, item.file), item),
      base = observer(data);
    const frames = Map.groupBy(rows, (r) => r.frame),
      end = Math.max(...frames.keys());
    walk(replay, data, base, (seed) => {
      for (const s of frames.get(seed.frame) ?? []) {
        const p = seed.players[s.side],
          q = seed.players[1 - s.side];
        if (p.actionId !== s.a || base.sides[s.side].current?.f !== s.start || !guard(q.actionId)) {
          skips.push({ replayId, frame: s.frame, reason: 'not live A blockstun' });
          continue;
        }
        const low = (q.actionId >= 154 && q.actionId <= 157) || q.actionId >= 163;
        const ticks = predictedTicks(seed, data, base, s, low);
        const jab = chooseJab(seed, data, base, s);
        const trials = [];
        for (const delay of buckets)
          for (const response of ['guard', 'mash', 'HJ', 'BE2', 'BE4'])
            trials.push(trial(seed, data, base, s, ticks[delay], delay, response, jab, low));
        results.push({
          replay: replayId,
          frame: s.frame,
          inputIndex: seed.inputIndex,
          round: s.round,
          side: s.side,
          opponent: s.opponent,
          zone: s.zone,
          a: s.a,
          b: s.b,
          stance: s.stance,
          cover: s.cover,
          distance: Math.round(Math.abs(p.positionX - q.positionX)),
          firstCancel: ticks[0] ?? null,
          jab,
          trials,
        });
        globalThis.pressureTap = base.tap;
      }
      return seed.frame < end;
    });
  }
  return { pairs: selection.pairs, eligible: selection.selectionCounts, skips, results };
}
