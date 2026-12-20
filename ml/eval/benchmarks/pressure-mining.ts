import type { Side } from '../../../battle/types.ts';
// 链路六 · 把逐帧轨迹按攻方视角整理为压制段、招式衔接和防守方脱压尝试。
import { guard, crush, stance, defenderMove } from './pressure-engine.ts';
import { names } from '../../analyzers/action-names.ts';
export { names };
export const name = (id: number) => (id === null ? '来源未定位' : (names[id] ?? String(id)));
export { DELAY_BUCKETS as buckets } from '../../../macro/vocabulary.ts';
export const gapBin = (g: number) =>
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
export function inc(obj: Record<string, any>, key: string, n = 1) {
  obj[key] = (obj[key] ?? 0) + n;
}
export const byCount = (o: Record<string, number>) =>
  Object.entries(o).sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
export function quantile(values: number[], q: number) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * q)];
}
const opening = (c: Record<string, any>) => c.handle === null || [899, 800, 801].includes(c.source);
function groupAt(list: any) {
  const map = new Map();
  for (const x of list) {
    if (!map.has(x.f)) map.set(x.f, []);
    map.get(x.f).push(x);
  }
  return map;
}
const between = (v: Record<string, any>[], lo: number, hi: number) =>
  v.filter((x) => x.f >= lo && x.f <= hi);
function lastBefore(list: Record<string, any>, f: number) {
  return list.findLast((x: Record<string, any>) => x.f <= f);
}
export function netGap(
  prev: Record<string, any> | null | undefined,
  frame: number,
  exits: Record<string, any>[],
) {
  if (!prev || prev.recovery === null) return null;
  // Natural ground/air recovery can move under time stop or landing. Use the observed release when visible.
  // 计算空隙时优先用实际观察到的恢复帧；未观察到时回退到预计恢复帧。
  const natural = exits.find(
    (x) => x.f > prev.f && x.f <= frame && [0, 1, 2, 3, 4, 5, 9, 10].includes(x.id),
  );
  return frame - (natural?.f ?? prev.recovery);
}
export function minePerspective(raw: Record<string, any>, side: Side, item: Record<string, any>) {
  const self = raw.sides[side],
    opp = raw.sides[1 - side],
    episodes: Record<string, any>[] = [],
    post22 = [],
    attempts = [];
  const blocks = groupAt(self.contacts),
    sa = groupAt(self.actions),
    oa = groupAt(opp.actions),
    se = groupAt(self.events),
    oe = groupAt(opp.events),
    ex = groupAt(opp.exits);
  let episode: Record<string, any> | null | undefined,
    deadline = 0,
    attempt: Record<string, any> | undefined | null;
  const close = (end: number, outcome: string) => {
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
      const struck = ownEvents.some((e: Record<string, any>) => e.kind === 'comboHit'),
        stuffed = enemyEvents.some((e: Record<string, any>) => e.kind === 'comboHit');
      // Actions are polled before combat. Prefer the final action for jump -> HJ on the same tick.
      if (episode) {
        const a = (oa.get(f) ?? []).filter((x: Record<string, any>) => defenderMove(x.id)).at(-1);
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
        attempt.caughtBy =
          ownEvents.find((e: Record<string, any>) => e.kind === 'comboHit')?.a ?? null;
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
      if (
        enemyEvents.some((e: Record<string, any>) => e.kind === 'guardCrush') ||
        contacts.some((c: Record<string, any>) => crush(c.guard))
      )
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
      const b = self.actions.find(
        (x: Record<string, any>) => x.f > start && x.f <= ep.end && x.round === ep.round,
      );
      const block =
        b &&
        ep.contacts.find(
          (c: Record<string, any>) => c.start === b.f && c.a === b.id && c.f >= first.f,
        );
      const hitEnd = ep.response?.result === 'caught' ? ep.response.end : ep.end;
      const hit =
        b &&
        self.events.find(
          (e: Record<string, any>) =>
            e.kind === 'comboHit' && e.start === b.f && e.f >= first.f && e.f <= hitEnd,
        );
      const contact = block && (!hit || block.f <= hit.f) ? block : hit;
      const prior = contact
        ? ep.contacts
            .slice(0, block === contact ? ep.contacts.indexOf(block) : undefined)
            .filter((c: Record<string, any>) => c.f <= contact.f)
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
            ? self.coverage.some(([lo, hi]: [number, number]) => lo <= contact.f && hi >= prior.f)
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
      (a: Record<string, any>) =>
        a.id === 560 &&
        a.round === ep.round &&
        ((a.f >= ep.start && a.f <= ep.end) ||
          ep.contacts.some((c: Record<string, any>) => c.a === 560 && c.start === a.f)),
    );
    for (const a of starts) {
      const nextAttacks = self.actions.filter(
        (x: Record<string, any>) => x.round === ep.round && x.f > a.f && x.id >= 300,
      );
      const following = nextAttacks.slice(0, 4);
      const entry = following.findIndex((x: Record<string, any>) => x.id === 412);
      post22.push({
        f: a.f,
        round: a.round,
        distance: a.distance,
        receiptDistance: a.receiptDistance ?? null,
        returnDistance: a.returnDistance ?? null,
        accepted: a.accepted ?? null,
        follow: following.map((x: Record<string, any>) => x.id),
        until: (nextAttacks[4]?.f ?? raw.rounds[a.round].last + 1) - 1,
        eligible: following.length,
        first2C: entry < 0 ? null : entry + 1,
        received2C: following.some((x: Record<string, any>) => x.id === 412 && x.accepted),
        emitted2C: following.some((x: Record<string, any>) => x.id === 412 && x.firstProjectile),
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
        opp.events
          .filter((e: Record<string, any>) => e.kind === k)
          .map(({ f, amount }: Record<string, any>) => [f, amount]),
      ]),
    ),
    endedInputs: raw.inputs,
  };
}
