// 链路六 · 把逐帧轨迹按攻方视角整理为压制段、招式衔接和防守方脱压尝试。
import { guard, crush, stance, defenderMove } from './pressure-engine.mjs';
export const names = {
  6: '跳8',
  7: '跳9',
  8: '跳7',
  200: '66',
  201: '44',
  202: 'j66',
  203: 'j44',
  204: '停冲',
  208: 'HJ8',
  209: 'HJ9',
  210: 'HJ7',
  211: '66HJ8',
  212: '66HJ9',
  214: '飞翔',
  300: 'c5A',
  301: 'fA',
  302: '6A',
  303: '2A',
  304: '3A',
  305: '66A',
  306: 'jA',
  307: 'j6A',
  308: 'j2A',
  309: 'j8A',
  311: 'f2A',
  320: 'AA',
  321: 'AAA',
  322: 'AAAA',
  323: 'AAAAA',
  330: '4A',
  400: '5B',
  401: '6B',
  402: '2B',
  404: 'jB',
  406: 'j2B',
  408: '66B',
  410: '5C',
  411: '6C',
  412: '2C',
  414: 'jC',
  415: 'j6C',
  416: 'j2C',
  418: '66C',
  500: '236B',
  505: '236B改1',
  506: '236C改1',
  510: '236B改2',
  511: '236C改2',
  520: '623B',
  521: '623C',
  525: '623B改1',
  526: '623C改1',
  530: '623B改2',
  531: '623C改2',
  540: '214B',
  541: '214C',
  545: '214B改1',
  546: '214C改1',
  550: '214B改2',
  551: '214C改2',
  560: '22B',
  561: '22C',
  565: '22B改1',
  566: '22C改1',
  570: '22B改2',
  571: '22C改2',
  572: 'j22B改2',
  573: 'j22C改2',
};
export const name = (id) => (id === null ? '来源未定位' : (names[id] ?? String(id)));
export const buckets = [0, 1, 2, 4, 8, 14];
export const gapBin = (g) =>
  g === null
    ? 'unmeasured'
    : g <= 0
      ? '<=0'
      : g <= 3
        ? '1..3'
        : g <= 8
          ? '4..8'
          : g <= 20
            ? '9..20'
            : '>20';
export function inc(obj, key, n = 1) {
  obj[key] = (obj[key] ?? 0) + n;
}
export const byCount = (o) =>
  Object.entries(o).sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
export function quantile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * q)];
}
const opening = (c) => c.handle === null || [899, 800, 801].includes(c.source);
function groupAt(list) {
  const map = new Map();
  for (const x of list) {
    if (!map.has(x.f)) map.set(x.f, []);
    map.get(x.f).push(x);
  }
  return map;
}
const between = (v, lo, hi) => v.filter((x) => x.f >= lo && x.f <= hi);
function lastBefore(list, f) {
  return list.findLast((x) => x.f <= f);
}
export function netGap(prev, frame, exits) {
  if (!prev || prev.recovery === null) return null;
  // Natural ground/air recovery can move under time stop or landing. Use the observed release when visible.
  // 计算空隙时优先用实际观察到的恢复帧；未观察到时回退到预计恢复帧。
  const natural = exits.find(
    (x) => x.f > prev.f && x.f <= frame && [0, 1, 2, 3, 4, 5, 9, 10].includes(x.id),
  );
  return frame - (natural?.f ?? prev.recovery);
}
export function minePerspective(raw, side, item) {
  const self = raw.sides[side],
    opp = raw.sides[1 - side],
    episodes = [],
    post22 = [],
    attempts = [];
  const blocks = groupAt(self.contacts),
    sa = groupAt(self.actions),
    oa = groupAt(opp.actions),
    se = groupAt(self.events),
    oe = groupAt(opp.events),
    ex = groupAt(opp.exits);
  let episode, deadline, attempt;
  const close = (end, outcome) => {
    if (!episode) return;
    episode.end = end;
    episode.outcome = outcome;
    episodes.push(episode);
    episode = null;
  };
  for (const [round, r] of raw.rounds.entries()) {
    if (!r) continue;
    for (let f = r.first; f <= r.last; f++) {
      if (episode && f > deadline) close(f - 1, 'reset');
      if (attempt && f > attempt.f + 30) attempt = null;
      const ownEvents = se.get(f) ?? [],
        enemyEvents = oe.get(f) ?? [],
        contacts = blocks.get(f) ?? [];
      const struck = ownEvents.some((e) => e.kind === 'comboHit'),
        stuffed = enemyEvents.some((e) => e.kind === 'comboHit');
      // Actions are polled before combat. Prefer the final action for jump -> HJ on the same tick.
      if (episode) {
        const a = (oa.get(f) ?? []).filter((x) => defenderMove(x.id)).at(-1);
        if (a) {
          const next = (sa.get(f) ?? []).at(-1) ?? lastBefore(self.actions, f);
          const last = episode.contacts.at(-1);
          attempt = {
            f,
            id: a.id,
            kind: defenderMove(a.id),
            a: last.a,
            b: next && next.f > last.start ? next.id : null,
            origin: last.start,
            zone: last.zone,
            round,
            result: 'clear30',
            end: null,
          };
          episode.response = attempt;
          attempts.push(attempt);
          close(f, attempt.kind);
        }
      }
      if (attempt && (struck || stuffed || contacts.length)) {
        attempt.result = struck ? 'caught' : stuffed ? 'punishedYoumu' : 'reblocked';
        attempt.end = f;
        attempt.caughtBy = ownEvents.find((e) => e.kind === 'comboHit')?.a ?? null;
        attempt = null;
      }
      for (const c of contacts) {
        if (!episode && guard(c.guard) && opening(c))
          episode = { start: f, round, zone: c.zone, contacts: [] };
        if (!episode) continue;
        episode.contacts.push(c);
        deadline = Infinity;
      }
      if (!episode) continue;
      if (ex.has(f) && !contacts.length) deadline = f + 45;
      if (enemyEvents.some((e) => e.kind === 'guardCrush') || contacts.some((c) => crush(c.guard)))
        close(f, 'crush');
      else if (struck) close(f, 'hit');
      else if (stuffed) close(f, 'stuffed');
    }
    close(r.last, 'round/replay');
    if (attempt && r.last - attempt.f < 30) attempt.result = 'censored';
    attempt = null;
  }
  const transitions = [];
  for (const ep of episodes) {
    ep.actions = between(self.actions, ep.start, ep.end);
    const instances = new Map();
    for (const c of ep.contacts) {
      if (!guard(c.guard) || c.start === null) continue;
      if (!instances.has(c.start)) instances.set(c.start, []);
      instances.get(c.start).push(c);
    }
    for (const [start, cs] of instances) {
      const first = cs[0],
        a = first.a;
      const b = self.actions.find((x) => x.f > start && x.f <= ep.end && x.round === ep.round);
      const block = b && ep.contacts.find((c) => c.start === b.f && c.a === b.id && c.f >= first.f);
      const hitEnd = ep.response?.result === 'caught' ? ep.response.end : ep.end;
      const hit =
        b &&
        self.events.find(
          (e) => e.kind === 'comboHit' && e.start === b.f && e.f >= first.f && e.f <= hitEnd,
        );
      const contact = block && (!hit || block.f <= hit.f) ? block : hit;
      const prior = contact
        ? ep.contacts
            .slice(0, block === contact ? ep.contacts.indexOf(block) : undefined)
            .filter((c) => c.f <= contact.f)
            .at(-1)
        : null;
      const onBlock = !b || b.f > first.f;
      const delay = b && onBlock && b.from === a ? b.delay : null;
      const gap = b && onBlock && prior && contact ? netGap(prior, contact.f, opp.exits) : null;
      transitions.push({
        round: ep.round,
        episode: ep.start,
        start,
        frame: first.f,
        a,
        b: b?.id ?? 'STOP/RESET',
        bFrame: b?.f ?? null,
        zone: first.zone,
        stance: stance(first.guard),
        guard: first.guard,
        myon: first.distance === null ? 'unknown' : first.distance <= 180 ? 'near' : 'far',
        cover: first.cover,
        bCover: b?.cover ?? null,
        contactCover: contact?.cover ?? null,
        intervalCover:
          contact && prior
            ? self.coverage.some(([lo, hi]) => lo <= contact.f && hi >= prior.f)
            : null,
        onBlock,
        delay,
        gap,
        contact: contact?.f ?? null,
        afterEscape: !!contact && contact.f > ep.end,
        result: contact ? (contact === block ? 'block' : 'hit') : b ? 'noContact' : 'stop',
        recovery: prior && gap !== null ? contact.f - gap : null,
        source: first.source,
        handle: first.handle,
      });
    }
    const starts = self.actions.filter(
      (a) =>
        a.id === 560 &&
        a.round === ep.round &&
        ((a.f >= ep.start && a.f <= ep.end) ||
          ep.contacts.some((c) => c.a === 560 && c.start === a.f)),
    );
    for (const a of starts) {
      const nextAttacks = self.actions.filter(
        (x) => x.round === ep.round && x.f > a.f && x.id >= 300,
      );
      const following = nextAttacks.slice(0, 4);
      const entry = following.findIndex((x) => x.id === 412);
      post22.push({
        f: a.f,
        round: a.round,
        distance: a.distance,
        receiptDistance: a.receiptDistance ?? null,
        returnDistance: a.returnDistance ?? null,
        accepted: a.accepted ?? null,
        follow: following.map((x) => x.id),
        until: (nextAttacks[4]?.f ?? raw.rounds[a.round].last + 1) - 1,
        eligible: following.length,
        first2C: entry < 0 ? null : entry + 1,
        received2C: following.some((x) => x.id === 412 && x.accepted),
        emitted2C: following.some((x) => x.id === 412 && x.firstProjectile),
        sameEpisode: entry >= 0 && following[entry].f <= ep.end,
      });
    }
  }
  return {
    perspective: { side, opponent: item.oppId },
    episodes,
    transitions,
    escapes: attempts,
    post22: [...new Map(post22.map((x) => [x.f, x])).values()],
    defenderEvents: Object.fromEntries(
      ['wrongblock', 'borderEscape', 'spiritBlocked', 'spiritOrbBlocked', 'guardCrush'].map((k) => [
        k,
        opp.events.filter((e) => e.kind === k).map(({ f, amount }) => [f, amount]),
      ]),
    ),
    endedInputs: raw.inputs,
  };
}
