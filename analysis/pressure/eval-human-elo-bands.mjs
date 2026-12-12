// 链路六 · 从各 Elo 段的人类妖梦视角量化压制窗口和 j.6A 起跳方式，供模型基准对照。
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  walk,
  observer,
  guard,
  zone,
  fighting,
  ids,
  readReplay,
  loadMatchData,
} from './pressure-engine.mjs';
const { persistentMyon, coverShots } = await import('../../ml/myon.mjs');

export const horizon = 90;
export const expectedSeq = new Map([
  [410, 2],
  [414, 2],
  [411, 3],
  [415, 3],
  [412, 5],
  [416, 5],
  [560, 8],
  [561, 8],
  [565, 9],
  [566, 9],
  [570, 10],
  [571, 10],
  [572, 10],
  [573, 10],
]);
const attack = (a) => a.id >= 300 && a.id < 690;
const firstFrame = (rows) => (rows.length ? Math.min(...rows.map((x) => x.f)) : Infinity);

export function scoreWindow(a, d, start, q0, q, escape) {
  const hits = a.events.filter((e) => e.kind === 'comboHit'),
    enemy = d.events.filter((e) => e.kind === 'comboHit');
  const moves = a.actions.filter(attack),
    contacts = [...a.contacts, ...hits];
  const touched = new Set(contacts.map((c) => c.start));
  const confirm = contacts.some((c) => c.start > start);
  // Score attacks started in the first half, allowing 45+ frames for contact.
  const attempts = moves.filter((m) => m.f <= start + horizon / 2);
  return {
    moves: [...new Set(moves.map((m) => m.id))],
    crush: d.events.some((e) => e.kind === 'guardCrush'),
    spiritDamage: d.events
      .filter((e) => e.kind === 'spiritBlocked')
      .reduce((s, e) => s + e.amount, 0),
    hit: hits.length > 0,
    counter: a.events.some((e) => e.kind === 'counterHit'),
    escaped: !!escape,
    caught: !!escape && hits.some((e) => e.f >= escape),
    stuffed: firstFrame(enemy) < firstFrame(contacts),
    attempts: attempts.length,
    whiffs: attempts.filter((m) => !touched.has(m.f)).length,
    confirm,
    confirmHit: hits.some((c) => c.start > start),
    confirmBlock: a.contacts.some((c) => c.start > start),
    used22B: moves.some((m) => m.id === 560),
    hpDelta: q.hp - q0.hp,
    spiritDelta: q.spirit - q0.spirit,
  };
}

export function summary(trials) {
  const sum = (k) => trials.reduce((n, t) => n + Number(t[k]), 0);
  const rate = (k, n = trials.length) => (n ? sum(k) / n : null);
  return {
    n: trials.length,
    crush: rate('crush'),
    spiritDamage: rate('spiritDamage'),
    hit: rate('hit'),
    counter: rate('counter'),
    catches: sum('caught'),
    activated: sum('escaped'),
    catchRate: rate('caught', sum('escaped')),
    stuffed: rate('stuffed'),
    whiffs: sum('whiffs'),
    attempts: sum('attempts'),
    whiffRate: rate('whiffs', sum('attempts')),
    moves: [...new Set(trials.flatMap((t) => t.moves))].sort((a, b) => a - b),
    confirm: rate('confirm'),
    confirmHit: rate('confirmHit'),
    confirmBlock: rate('confirmBlock'),
    used22B: rate('used22B'),
    hpDelta: rate('hpDelta'),
    spiritDelta: rate('spiritDelta'),
    writes: sum('writes'),
    drops: sum('drops'),
    pending: sum('pending'),
    coverFollow: rate('coverFollow'),
  };
}

const tiers = [1800, 2000, 2300, 2500];
const kinds = ['pressure', 'wrong', 'wrongAll', 'busy'];
const output = resolve('output/analysis/human-elo-pressure-bands');
const isHJ = (id) => id >= 208 && id <= 212;
const isEscape = (id) => isHJ(id) || id === 220 || (id >= 222 && id <= 226);
const isJump = (id) => id >= 6 && id <= 8;
const auditedActionIds = [6, 7, 8, 9, 10, 27, 28, 29, 208, 209, 210, 211, 212, 307];

export function jumpSource(id, from) {
  if (isJump(id)) return 'normalJump';
  if (!isHJ(id)) return null;
  // 高跳按前一动作区分射击取消与技能取消，便于追溯 j.6A 的起跳来源。
  if (from >= 400 && from <= 418) return 'bulletCancelHJ';
  if (from >= 500 && from <= 599) return 'skillCancelHJ';
  return 'regularHJ';
}

export function jumpAction(track, p, id, frame, round) {
  if (track.round !== round) {
    track.round = round;
    track.takeoff = null;
  }
  const source = jumpSource(id, p.actionId);
  if (source) {
    track.takeoff = { id, from: p.actionId, source, frame, airFrame: null, path: [] };
    return;
  }
  const jump = track.takeoff;
  if (id === 307) {
    const start = {
      frame,
      round,
      from: p.actionId,
      sequence: p.sequenceId,
      y: p.positionY,
      vy: p.speedY,
      takeoff: jump && {
        id: jump.id,
        from: jump.from,
        source: jump.source,
        offset: frame - jump.frame,
        airborneOffset: jump.airFrame === null ? null : frame - jump.airFrame,
        path: [...jump.path],
      },
    };
    track.starts.push(start);
    track.frameStarts.push(start);
  }
  if (id === 10) track.takeoff = null;
  else if (jump) jump.path.push({ id, offset: frame - jump.frame });
}

export function jumpFrame(track, p, frame) {
  for (const start of track.frameStarts) {
    start.postY = p.positionY;
    start.postAction = p.actionId;
  }
  track.frameStarts.length = 0;
  const jump = track.takeoff;
  if (!jump) return;
  if (p.positionY > 0) jump.airFrame ??= frame;
  else if (jump.airFrame !== null) track.takeoff = null;
}

export function eligibleSides(entry, { rmin, rmax }) {
  return [0, 1].filter(
    (side) =>
      entry.characters[side] === 5 && entry.ratings[side] >= rmin && entry.ratings[side] <= rmax,
  );
}

function begin(kind, state, q, a, d) {
  return {
    kind,
    start: state.frame,
    round: state.currentRound,
    zone: zone(q.positionX),
    q0: { hp: q.hp, spirit: q.spirit },
    actions: a.actions.length,
    contacts: a.contacts.length,
    events: a.events.length,
    enemy: d.events.length,
    escape: null,
    writes: 0,
    drops: 0,
    pending: null,
    coverFollow: false,
  };
}

function finish(w, a, d, q) {
  const own = {
    actions: a.actions.slice(w.actions),
    events: a.events.slice(w.events),
    contacts: a.contacts.slice(w.contacts),
  };
  return {
    ...scoreWindow(own, { events: d.events.slice(w.enemy) }, w.start, w.q0, q, w.escape),
    writes: w.writes,
    drops: w.drops,
    pending: Number(w.pending !== null),
    coverFollow: w.coverFollow,
    zone: w.zone,
  };
}

function measure(replay, data, sides, youmuSides) {
  const obs = observer(data);
  const results = Object.fromEntries(kinds.map((k) => [k, []]));
  const jumpTracks = youmuSides.map((side) => ({
    side,
    round: null,
    takeoff: null,
    starts: [],
    frameStarts: [],
    actionCounts: Object.fromEntries(auditedActionIds.map((id) => [id, 0])),
  }));
  const observeAction = obs.tap.action;
  obs.tap.action = (n, p, id) => {
    observeAction(n, p, id);
    if (n.state.matchState !== fighting) return;
    const track = jumpTracks.find((t) => t.side === p.id);
    if (!track) return;
    if (Object.hasOwn(track.actionCounts, id)) track.actionCounts[id]++;
    jumpAction(track, p, id, n.state.frame + 1, n.state.currentRound);
  };
  const tracks = sides.map((side) => ({
    side,
    windows: new Map(),
    actions: 0,
    previousSeq: null,
    previousCover: false,
  }));
  const record = obs.stats.event;
  obs.stats.event = (e) => {
    record(e);
    if (e.kind !== 'spiritSpent' || !expectedSeq.has(e.actionId)) return;
    for (const t of tracks) {
      const w = t.windows.get('busy');
      if (w && t.side === e.side) {
        w.writes++;
        w.pending = expectedSeq.get(e.actionId);
      }
    }
  };
  try {
    walk(replay, data, obs, (state) => {
      for (const track of jumpTracks) jumpFrame(track, state.players[track.side], state.frame);
      for (const t of tracks) {
        const { side, windows } = t;
        const p = state.players[side],
          q = state.players[1 - side];
        const a = obs.sides[side],
          d = obs.sides[1 - side];
        const seq = persistentMyon(state, side)?.sequenceId;
        const covered = coverShots(state, side).length > 0;
        const newMoves = a.actions.slice(t.actions);
        const lastFrame = state.inputIndex >= replay.frameCount;
        // First score the step that just happened. Anchors are post-contact snapshots.
        for (const [kind, w] of windows) {
          if (w.escape === null && isEscape(q.actionId)) w.escape = state.frame;
          if (kind === 'busy') {
            if (w.pending !== null && !p.mem[2258]) {
              if (!(t.previousSeq === 0 && seq === w.pending)) w.drops++;
              w.pending = null;
            }
            if (
              t.previousCover &&
              newMoves.some(
                (m) => attack(m) || (m.id >= 6 && m.id <= 8) || (m.id >= 200 && m.id <= 214),
              )
            )
              w.coverFollow = true;
          }
          if (
            state.frame - w.start >= horizon ||
            state.matchState !== fighting ||
            state.currentRound !== w.round ||
            lastFrame
          ) {
            results[kind].push(finish(w, a, d, q));
            windows.delete(kind);
          }
        }
        if (state.matchState === fighting) {
          const contact = a.contacts.at(-1);
          const blocked = contact?.f === state.frame && guard(q.actionId);
          const wrong = blocked && q.actionId >= 159;
          const eligible = {
            pressure: blocked,
            wrong: wrong && [302, 304].includes(contact.source),
            wrongAll: wrong,
            busy: seq === 5 && covered && a.command?.id === 412,
          };
          for (const kind of kinds) {
            if (!lastFrame && eligible[kind] && !windows.has(kind))
              windows.set(kind, begin(kind, state, q, a, d));
          }
        }
        t.actions = a.actions.length;
        t.previousCover = covered;
        t.previousSeq = seq;
      }
    });
  } finally {
    globalThis.pressureTap = null;
  }
  return { results, jumpTracks };
}

export async function loadHumanBands(path) {
  if (path === null) return null;
  try {
    return JSON.parse(await readFile(path ?? resolve('benchmarks/baselines/human-elo-pressure-bands.json'), 'utf8'));
  } catch (error) {
    if (path === undefined && error.code === 'ENOENT') return null;
    throw error;
  }
}

const pct = (x) => (x === null ? '—' : (100 * x).toFixed(1) + '%');
const dec = (x) => (x === null ? '—' : x.toFixed(2));
const sources = ['normalJump', 'regularHJ', 'bulletCancelHJ', 'skillCancelHJ'];
const sourceLabels = [
  'Normal jump',
  'Regular high jump',
  'Bullet-cancel high jump',
  'Skill-cancel high jump',
];
const histogram = (rows, key) =>
  Object.fromEntries([...Map.groupBy(rows, key)].map(([value, group]) => [value, group.length]));

export function summarizeJ6A(starts, pressure, replays) {
  const eligible = starts.filter((s) => s.inBand);
  const direct = eligible.filter((s) => s.takeoff && s.takeoff.path.every((step) => step.id === 9));
  const rising = (s) => s.y > 0 && s.vy > 0;
  const rates = (count) => ({
    count,
    per100Pressure: pressure ? (100 * count) / pressure : null,
    perReplay: count / replays,
  });
  const band = (maxY) => {
    const low = direct.filter((s) => rising(s) && s.y <= maxY);
    return {
      ...rates(low.length),
      bySource: Object.fromEntries(
        sources.map((source) => [source, low.filter((s) => s.takeoff.source === source).length]),
      ),
    };
  };
  const heightBin = (s) =>
    s.y <= 0 ? '≤0' : s.y <= 40 ? '0–40' : s.y <= 80 ? '40–80' : s.y <= 120 ? '80–120' : '120+';
  const practical = band(80);
  return {
    ...practical,
    ultraLow: band(40),
    practical,
    audit: {
      totalStarts: starts.length,
      inBandStarts: eligible.length,
      directStarts: direct.length,
      heightBins: histogram(eligible, heightBin),
      risingDirectHeightBins: histogram(direct.filter(rising), heightBin),
      fromAction: histogram(starts, (s) => s.from),
      takeoffId: histogram(starts, (s) => s.takeoff?.id ?? 'none'),
      directOffsets: histogram(direct, (s) => s.takeoff.offset),
      directAirborneOffsets: histogram(direct, (s) => s.takeoff.airborneOffset ?? 'same-frame'),
      risingLowOffsets: histogram(
        direct.filter((s) => rising(s) && s.y <= 80),
        (s) => s.takeoff.offset,
      ),
      starts,
    },
  };
}

const tkRate = (stat) => [stat.count, dec(stat.per100Pressure), dec(stat.perReplay)].join(' / ');

export function humanTable(report) {
  const rows = [
    ['Replays / Youmu perspectives', (b) => b.replays + ' / ' + b.perspectives],
    [
      'Pressure windows (mid / corner)',
      (b) => b.pressure.n + ' (' + b.pressure.mid + ' / ' + b.pressure.corner + ')',
    ],
    ['Guard crush', (b) => pct(b.pressure.crush)],
    ['Mean spirit damage', (b) => dec(b.pressure.spiritDamage)],
    ['Hit conversion', (b) => pct(b.pressure.hit)],
    ['Counter hit', (b) => pct(b.pressure.counter)],
    ['Escape caught / activated', (b) => b.pressure.catches + ' / ' + b.pressure.activated],
    ['Escape catch rate', (b) => pct(b.pressure.catchRate)],
    ['Stuffed before next contact', (b) => pct(b.pressure.stuffed)],
    [
      'Whiff rate',
      (b) => pct(b.pressure.whiffRate) + ' (' + b.pressure.whiffs + '/' + b.pressure.attempts + ')',
    ],
    [
      'Distinct attack IDs (total / mean per replay)',
      (b) => b.pressure.moves.length + ' / ' + dec(b.pressure.meanDistinctPerReplay),
    ],
    ...[
      ['wrong', '302/304'],
      ['wrongAll', 'all'],
    ].flatMap(([k, label]) => [
      ['Wrong-block windows (' + label + ')', (b) => b[k].n],
      [
        'Follow-up hit / block / either (' + label + ')',
        (b) => [b[k].confirmHit, b[k].confirmBlock, b[k].confirm].map(pct).join(' / '),
      ],
      ['22B use (' + label + ')', (b) => pct(b[k].used22B)],
      [
        'Mean defender spirit / HP delta (' + label + ')',
        (b) => dec(b[k].spiritDelta) + ' / ' + dec(b[k].hpDelta),
      ],
    ]),
    ['Active 2C windows', (b) => b.busy.n],
    ['Dropped / issued commands', (b) => b.busy.drops + ' / ' + b.busy.writes],
    ['Wasted spirit', (b) => b.busy.wastedSpirit],
    ['Follow-up under 2C cover', (b) => pct(b.busy.coverFollow)],
    ...(report.bands.every((b) => b.tk.practical)
      ? [
          [
            'All j.6A starts (all Youmu / in-band Youmu)',
            (b) => b.tk.audit.totalStarts + ' / ' + b.tk.audit.inBandStarts,
          ],
          ...['ultraLow', 'practical'].flatMap((key, i) => {
            const height = i === 0 ? 'Y ≤ 40' : 'Y ≤ 80';
            return [
              ...sources.map((source, j) => [
                sourceLabels[j] + ' → rising j.6A (' + height + ')',
                (b) => b.tk[key].bySource[source],
              ]),
              [
                'Total rising Jump/HJ → j.6A (' +
                  height +
                  ', count / per 100 pressure windows / per replay)',
                (b) => tkRate(b.tk[key]),
              ],
            ];
          }),
          ...['≤0', '0–40', '40–80', '80–120', '120+'].map((bin) => [
            'j.6A height bin ' + bin + ' (all in-band / direct rising)',
            (b) =>
              (b.tk.audit.heightBins[bin] ?? 0) +
              ' / ' +
              (b.tk.audit.risingDirectHeightBins[bin] ?? 0),
          ]),
          [
            'Rising j.6A at Y ≤ 80 by frames since jump action',
            (b) =>
              Object.entries(b.tk.audit.risingLowOffsets)
                .map(([offset, count]) => offset + 'f × ' + count)
                .join(', ') || '—',
          ],
        ]
      : [['Fast HJ → j.6A (count / per 100 pressure windows / per replay)', (b) => tkRate(b.tk)]]),
  ];
  return [
    '## Human Elo reference bands',
    '',
    report.protocol,
    '',
    '| Metric | ' + report.bands.map((b) => 'Human ' + b.elo).join(' | ') + ' |',
    '|---|' + report.bands.map(() => '---:|').join(''),
    ...rows.map(([name, get]) => '| ' + [name, ...report.bands.map(get)].join(' | ') + ' |'),
  ].join('\n');
}

export async function run({
  root = resolve('data/web-collect-rep/soku-elo-tiers'),
  out = output,
} = {}) {
  const manifest = JSON.parse(await readFile(resolve(root, 'manifest.json'), 'utf8'));
  const data = await loadMatchData(ids);
  const report = {
    version: 2,
    horizon,
    protocol:
      'AI columns use 80 snapshots with scripted defenders. Human columns use real-match 90-frame forward windows across 40 replays per tier. Windows start after the anchor frame, end early at round or replay end, and are spaced by at least 90 frames within each side, round and category. Mirrors include each individually in-band Youmu. Primary wrong-block anchors require source 302 or 304. The j.6A audit records each start for both Youmu sides, including out-of-band mirrors. Rates use in-band Youmu only. Rising low-air counts use height and positive vertical speed at the 307 transition, directly from a jump or through falling action 9, across the whole replay. Regular high jump includes ground-dash takeoffs (211/212). Bullet cancels use ground/air B and C actions (400–418), and skill cancels use action IDs 500–599. The height bins are upper-inclusive.',
    bands: [],
  };
  for (const elo of tiers) {
    const tier = 'elo_' + elo;
    const entries = manifest.replays.filter((e) => e.tier === tier);
    if (entries.length !== 40 || new Set(entries.map((e) => e.id)).size !== 40)
      throw Error('Expected 40 unique replays in ' + tier);
    const pooled = Object.fromEntries(kinds.map((k) => [k, []]));
    let perspectives = 0,
      distinct = 0;
    const starts = [];
    const actionCounts = Object.fromEntries(auditedActionIds.map((id) => [id, 0]));
    for (const entry of entries) {
      const sides = eligibleSides(entry, manifest.tierStats[tier]);
      if (!sides.length) throw Error('No in-band Youmu in ' + entry.id);
      const replay = await readReplay(resolve(root, entry.file), entry);
      const youmuSides = [0, 1].filter((side) => entry.characters[side] === 5);
      const { results, jumpTracks } = measure(replay, data, sides, youmuSides);
      perspectives += sides.length;
      for (const track of jumpTracks) {
        for (const id of auditedActionIds) actionCounts[id] += track.actionCounts[id];
        for (const start of track.starts)
          starts.push({
            replay: entry.id,
            side: track.side,
            inBand: sides.includes(track.side),
            ...start,
          });
      }
      distinct += new Set(results.pressure.flatMap((w) => w.moves)).size;
      for (const k of kinds) pooled[k].push(...results[k]);
    }
    const b = {
      elo,
      replays: entries.length,
      perspectives,
      ...Object.fromEntries(kinds.map((k) => [k, summary(pooled[k])])),
    };
    const mid = pooled.pressure.filter((w) => w.zone === 'mid').length;
    Object.assign(b.pressure, {
      mid,
      corner: b.pressure.n - mid,
      meanDistinctPerReplay: distinct / b.replays,
    });
    b.busy.wastedSpirit = 200 * b.busy.drops;
    b.tk = summarizeJ6A(starts, b.pressure.n, b.replays);
    b.tk.audit.actionCounts = actionCounts;
    report.bands.push(b);
    console.log('Scored ' + entries.length + ' replays for ' + tier);
  }
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out + '.json', JSON.stringify(report, null, 2) + '\n');
  await writeFile(out + '.md', humanTable(report) + '\n');
  return report;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run();
