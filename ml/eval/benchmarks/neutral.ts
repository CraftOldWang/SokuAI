import type { BattleData, Side, PlayerState } from '../../../battle/types.ts';
// 链路五 · 从录像的出招、接触和受击帧衡量中立交锋，按分组生成基准数据与报告。
import assert from 'node:assert/strict';
import { readFile, readdir, mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { initialize, loadMatchData, readReplay, stepper, fighting } from './pressure-engine.ts';
const { eligibleSides } = await import('./eval-human-elo-bands.ts');
const { animation, signedLimit } = await import('../../../battle/queries/replay.ts');
const { parseReplayBinary } = await import('../../datasets/replay-io.ts');

const output = fileURLToPath(new URL('../../../output/', import.meta.url));
const b = new Set([400, 401, 402, 404, 406]),
  c = new Set([410, 411, 412, 414, 415, 416]);
const melee = (id: number) => (id >= 300 && id < 400) || id === 408 || id === 418;
const jump = (id: number) => (id >= 6 && id <= 8) || (id >= 208 && id <= 212);
const free = (id: number) => id < 50 || id >= 200;
const protocol = [
  'The four bands pool counts from verified in-band Youmu perspectives. Showcase rows use P1. Neutral frames start in combat with both fighters outside hitstun, knockdown, tech and guard (actions 50–199). Distance is horizontal.',
  'Flight share and B/C start frequencies use neutral frames at ≥260 px. Approaches start in neutral at ≥320 px in action 214 with input toward the opponent. Per-1k approaches use neutral frames at ≥320 px. First incoming hit (including trades), outgoing hit, or block through +45f classifies the approach.',
  'Shot risk uses every B start, at every range. A hit on frames 0 through +35 counts once. Cancel risk uses the subset whose next action is jump/HJ startup within that window and counts hits at or after that startup. C risk uses the analogous C starts.',
  'Melee attempts start in neutral at any distance. A first player-body hit or guard during that move is an entry. Before contact an incoming hit is an intercept, and all other contactless attempts are whiffs. Entry rates divide by contacts. A guarded entry is a safe blockstring if another own contact lands within 45f before the defender leaves guard or the attacker is hit. Cover checks a live own attack-ready object inside the camera bounds at contact. Windows end at round boundaries. Rates pool raw events. A dash means no denominator.',
].join(' ');
const fields: Record<string, [string, string, number]> = {
  flightShare: ['flight', 'mid', 100],
  approachPer1k: ['approach', 'far', 1000],
  approachIntercepted: ['approachLost', 'approach', 100],
  cleanHit: ['approachHit', 'approach', 100],
  guard: ['approachBlock', 'approach', 100],
  bPer1k: ['midB', 'mid', 1000],
  cPer1k: ['midC', 'mid', 1000],
  bShotPunishedRate: ['bHit', 'shotsB', 100],
  bCancelHjPunishedRate: ['cancelHit', 'cancelB', 100],
  cShotPunishedRate: ['cHit', 'shotsC', 100],
  bulletCoverEntry: ['covered', 'entry', 100],
  entryDirectHit: ['direct', 'entry', 100],
  entrySafeBlockstring: ['string', 'entry', 100],
  entrySingleGuard: ['single', 'entry', 100],
  meleeWhiff: ['whiff', 'attempt', 100],
  meleeIntercepted: ['stuffed', 'attempt', 100],
};
export function counts() {
  return Object.fromEntries(
    Object.values(fields).flatMap(([a, b]) => [
      [a, 0],
      [b, 0],
    ]),
  );
}
export function summarize(label: string, rows: Record<string, any>[]) {
  const totals = counts();
  for (const r of rows) for (const key of Object.keys(totals)) totals[key] += r.counts[key];
  // 先跨录像合并分子与分母，机会数为零的指标留空。
  const metrics = Object.fromEntries(
    Object.entries(fields).map(([k, [a, b, s]]) => [
      k,
      totals[b] ? (totals[a] * s) / totals[b] : null,
    ]),
  );
  const projectile =
    rows.length && rows.every((r) => r.counts.projectile)
      ? Object.fromEntries(
          ['frames', 'blocks', 'grazes'].map((key) => [
            key,
            rows.reduce((n: any, r) => n + r.counts.projectile[key], 0),
          ]),
        )
      : null;
  return {
    label,
    replays: rows.length,
    perspectives: rows.reduce((n: any, r) => n + r.sides.length, 0),
    counts: totals,
    metrics,
    ...(projectile ? { projectile } : {}),
  };
}
const firstAfter = (events: Record<string, any>[], f: number, end: number) =>
  events.find((e) => e.f >= f && e.f <= end);
export function scoreRound(
  t: Record<string, any>,
  { starts, hits, contacts, guardExits }: Record<string, any>,
) {
  for (const [i, s] of starts.entries()) {
    const next = starts[i + 1],
      end = s.f + 35;
    if (b.has(s.id) || c.has(s.id)) {
      const isB = b.has(s.id);
      t[isB ? 'shotsB' : 'shotsC']++;
      if (firstAfter(hits, s.f, end)) t[isB ? 'bHit' : 'cHit']++;
      if (s.neutral && s.dist >= 260) t[isB ? 'midB' : 'midC']++;
      if (isB && next && jump(next.id) && next.f <= end) {
        t.cancelB++;
        if (firstAfter(hits, next.f, end)) t.cancelHit++;
      }
    }
    if (!s.neutral) continue;
    if (s.id === 214 && s.toward && s.dist >= 320) {
      t.approach++;
      const received = firstAfter(hits, s.f, s.f + 45),
        dealt = firstAfter(contacts, s.f, s.f + 45);
      if (received && (!dealt || received.f <= dealt.f)) t.approachLost++;
      else if (dealt) t[dealt.block ? 'approachBlock' : 'approachHit']++;
    }
    if (!melee(s.id)) continue;
    t.attempt++;
    const last = next?.f ?? Infinity;
    const entry = contacts.find((e: Record<string, any>) => e.start === s && e.body);
    const received = firstAfter(hits, s.f, last);
    if (!entry || (received && received.f < entry.f)) {
      t[received ? 'stuffed' : 'whiff']++;
      continue;
    }
    t.entry++;
    t.covered += Number(entry.cover);
    if (!entry.block) {
      t.direct++;
      continue;
    }
    const follow = firstAfter(contacts, entry.f + 1, entry.f + 45);
    const safe =
      follow &&
      !firstAfter(hits, entry.f, follow.f) &&
      !firstAfter(guardExits, entry.f + 1, follow.f - 1);
    t[safe ? 'string' : 'single']++;
  }
}
function measure(
  replay: import('../../../battle/types.ts').ReplayMetadata & {
    frameCount: number;
    player1: { inputWords: ArrayLike<number> };
    player2: { inputWords: ArrayLike<number> };
  },
  data: BattleData,
  sides: number[],
  projectileStats = false,
) {
  const state = initialize(replay, data, {}),
    t: Record<string, any> = counts();
  const rounds = new Map();
  let active = false,
    dist: number,
    neutral: boolean,
    frame: number | undefined;
  const round = () => {
    if (!rounds.has(state.currentRound))
      rounds.set(
        state.currentRound,
        [0, 1].map(() => ({ starts: [], hits: [], contacts: [], guardExits: [] })),
      );
    return rounds.get(state.currentRound);
  };
  function contact(side: number, body: boolean, block: boolean) {
    const log = round()[side];
    const cover =
      body &&
      state.objectManagers[side].slots.some(
        (o) =>
          o &&
          o.parentA === null &&
          o.collisionType === 0 &&
          signedLimit(o.collisionLimit) > 0 &&
          o.positionX >= state.camera.leftEdge &&
          o.positionX <= state.camera.rightEdge &&
          o.positionY >= state.camera.bottomEdge &&
          o.positionY <= state.camera.topEdge &&
          (o.customRect !== null || animation({ state, data }, o)?.frame.attackBoxes.length),
      );
    log.contacts.push({ f: frame, body, block, cover, start: log.starts.at(-1) });
  }
  const tap = {
    dispatch() {},
    spawn() {},
    sequence() {},
    action(n: any, p: PlayerState, id: number) {
      if (!active) return;
      const logs = round();
      if (p.actionId >= 150 && p.actionId <= 166 && (id < 150 || id > 166))
        logs[1 - p.id].guardExits.push({ f: frame });
      const x = state.players[1 - p.id].positionX - p.positionX;
      logs[p.id].starts.push({
        f: frame,
        id,
        dist,
        neutral,
        toward: x * p.inputData.keyInput.horizontalAxis > 0,
      });
    },
    block(n: any, attacker: Record<string, any>, target: Record<string, any>) {
      if (active && (attacker.owner ?? attacker.id) === 1 - target.id)
        contact(1 - target.id, attacker.handle === undefined, true);
    },
  };
  const step = stepper(state, data, {
    event(e) {
      if (active && projectileStats && sides.includes(e.side) && e.object?.manager === 1 - e.side) {
        if (e.kind === 'projectileBlocked') t.projectile.blocks++;
        if (e.kind === 'projectileGrazed') t.projectile.grazes++;
      }
      if (!active || e.kind !== 'comboHit') return;
      round()[1 - e.side].hits.push({ f: frame });
      contact(e.side, e.object?.handle === undefined, false);
    },
  });
  if (projectileStats) t.projectile = { frames: 0, blocks: 0, grazes: 0 };
  globalThis.pressureTap = tap;
  try {
    while (state.inputIndex < replay.frameCount && state.matchState !== 5) {
      assert.ok(state.frame < replay.frameCount + 10000, 'stalled replay');
      active = state.matchState === fighting;
      if (active && projectileStats) t.projectile.frames += sides.length;
      frame = state.frame + 1;
      const [p, q] = state.players;
      dist = Math.abs(p.positionX - q.positionX);
      neutral = active && free(p.actionId) && free(q.actionId);
      if (neutral && dist >= 260)
        for (const side of sides) {
          t.mid++;
          t.far += Number(dist >= 320);
          t.flight += Number(state.players[side].actionId === 214);
        }
      step(
        replay.player1.inputWords[state.inputIndex],
        replay.player2.inputWords[state.inputIndex],
      );
    }
  } finally {
    globalThis.pressureTap = null;
  }
  for (const logs of rounds.values()) for (const side of sides) scoreRound(t, logs[side]);
  if (replay.player2.character.id === 6 && sides.includes(0)) {
    const startup = [560, 561, 565, 566, 570, 571];
    const followThrough = [562, 563, 567, 568, 572, 573];
    t.remilia22AuditVersion = 2;
    t.remilia22 = [];
    for (const [roundIndex, [youmu, remilia]] of rounds) {
      const attacks = youmu.contacts.filter((e: Record<string, any>) => !e.block);
      for (const [index, start] of remilia.starts.entries()) {
        if (!startup.includes(start.id)) continue;
        const later = remilia.starts.slice(index + 1);
        const exit = later.find((s: Record<string, any>) => !followThrough.includes(s.id));
        const attack = later.find(
          (s: Record<string, any>) => s.id >= 300 && !followThrough.includes(s.id),
        );
        const end = Math.min(start.f + 90, (exit?.f ?? Infinity) + 15, (attack?.f ?? Infinity) - 1);
        const guard = remilia.contacts.find(
          (e: Record<string, any>) => e.block && e.f >= start.f && e.f <= end,
        );
        const hit = firstAfter(youmu.hits, start.f, end);
        const punish = firstAfter(attacks, start.f + 1, Math.min(end, (hit?.f ?? Infinity) - 1));
        t.remilia22.push({
          round: roundIndex,
          frame: start.f,
          action: start.id,
          windowEnd: end,
          guard: guard?.f ?? null,
          hit: hit?.f ?? null,
          punish: punish?.f ?? null,
          punishAction: punish?.start?.id ?? null,
          punishBody: punish?.body ?? null,
        });
      }
    }
  }
  assert.ok(t.shotsB + t.shotsC + t.attempt > 0, 'No attack starts observed in replay');
  return t;
}
export { measure as measureNeutral };
function markdown(report: Record<string, any>) {
  const lines = [
    '# Youmu neutral benchmark',
    '',
    protocol,
    '',
    report.bands
      .map((b: Record<string, any>) => b.elo + ' band ' + b.rmin + '–' + b.rmax + ' Elo')
      .join(' · '),
    '',
  ];
  for (const [title, keys] of [
    [
      'Movement and approaches',
      ['flightShare', 'approachPer1k', 'approachIntercepted', 'cleanHit', 'guard'],
    ],
    [
      'Shot starts and 35-frame risk',
      ['bPer1k', 'cPer1k', 'bShotPunishedRate', 'bCancelHjPunishedRate', 'cShotPunishedRate'],
    ],
    [
      'Melee entries',
      [
        'bulletCoverEntry',
        'entryDirectHit',
        'entrySafeBlockstring',
        'entrySingleGuard',
        'meleeWhiff',
        'meleeIntercepted',
      ],
    ],
  ] as const) {
    lines.push(
      '## ' + title,
      '',
      '| Group | Matches | ' +
        keys.map((k: string) => k + (k.endsWith('Per1k') ? '' : ' %')).join(' | ') +
        ' |',
      '|---|---:|' + keys.map(() => '---:').join('|') + '|',
      ...report.groups.map(
        (r: Record<string, any>) =>
          '| ' +
          [r.label, r.replays, ...keys.map((k) => r.metrics[k]?.toFixed(2) ?? '—')].join(' | ') +
          ' |',
      ),
      '',
    );
  }
  return lines.join('\n');
}
export async function writeNeutralReport(
  name: string,
  { groups, rows }: Record<string, any>,
  tierStats: Record<string, any>,
) {
  const bands = [1800, 2000, 2300, 2500].map((elo) => {
    const { rmin, rmax } = tierStats['elo_' + elo];
    return { elo, rmin, rmax, group: 'Human ' + elo };
  });
  const report = { schema: 'neutral-benchmark-v1', protocol, fields, bands, groups, rows };
  const base = resolve(output, 'analysis', name);
  await mkdir(resolve(output, 'analysis'), { recursive: true });
  await writeFile(base + '.json', JSON.stringify(report, null, 2) + '\n');
  await writeFile(base + '.md', markdown(report));
}
export async function run() {
  const corpus = resolve(output, '../data/web-collect-rep/soku-elo-tiers');
  const manifest = JSON.parse(await readFile(resolve(corpus, 'manifest.json'), 'utf8'));
  const files = await readdir(resolve(output, '../showcases'));
  const groups = [],
    rows: Record<string, any>[] = [],
    seen = new Set();
  // Cache one matchup at a time to bound the parsed pattern memory.
  let cached: BattleData, key: string | undefined;
  async function record(
    label: string,
    file: string,
    replay: import('../../../types/soku.d.ts').ParsedReplay,
    sides: number[],
  ) {
    const ids = [replay.player1.character.id, replay.player2.character.id];
    assert.ok(sides.length && sides.every((i: number) => ids[i] === 5));
    const match = ids.slice().sort().join(',');
    if (key !== match) {
      cached = await loadMatchData(ids);
      key = match;
    }
    rows.push({ label, file, sides, counts: measure(replay, cached!, sides) });
  }
  for (const elo of [1800, 2000, 2300, 2500]) {
    const tier = 'elo_' + elo,
      label = 'Human ' + elo;
    const entries = manifest.replays
      .filter((r: Record<string, any>) => r.tier === tier)
      .sort((a: Record<string, any>, b: Record<string, any>) => a.oppId - b.oppId);
    assert.equal(entries.length, 40);
    for (const r of entries) {
      assert.ok(!seen.has(r.id));
      seen.add(r.id);
      await record(
        label,
        r.file,
        await readReplay(resolve(corpus, r.file), r),
        eligibleSides(r, manifest.tierStats[tier]),
      );
    }
    groups.push(
      summarize(
        label,
        rows.filter((r) => r.label === label),
      ),
    );
    console.log(label, 'complete');
  }
  await writeNeutralReport('human-elo-neutral-bands', { groups, rows }, manifest.tierStats);
  for (const id of [21, 22, 24, 25, 26, 27]) {
    const label = 'Showcase ' + id,
      matches = files.filter((f) => f.startsWith(id + '_') && f.endsWith('.rep'));
    assert.equal(matches.length, 1);
    const file = matches[0];
    await record(
      label,
      file,
      parseReplayBinary(await readFile(resolve(output, '../showcases', file))),
      [0],
    );
    groups.push(summarize(label, rows.slice(-1)));
  }
  await writeNeutralReport('neutral-benchmark-baseline', { groups, rows }, manifest.tierStats);
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await run();
