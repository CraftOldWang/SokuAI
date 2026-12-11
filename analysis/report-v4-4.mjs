// V4.4 历史评测报告入口。
// 汇总训练计数、留出评测和整场对局审计。
import assert from 'node:assert/strict';
import { readFile, writeFile, rename } from 'node:fs/promises';
import { summarizeForensics } from './report-v4-3.mjs';
import { spiritSummary } from '../ml/spirit-economy.mjs';

const root = 'output/analysis/';
const output = root + 'ppo-macro-v4-4-evaluation/';
const work = output + 'work/';
const read = async (path) => JSON.parse((await readFile(path, 'utf8')).replace(/^\uFEFF/, ''));
const sum = (rows, f) => rows.reduce((n, row) => n + f(row), 0);
const ratio = (n, d) => (d ? n / d : null);
const pct = (x) => (x == null ? '—' : (100 * x).toFixed(2) + '%');
const decimal = (x) => (x == null ? '—' : x.toFixed(2));
const fraction = (n, d) => (n == null ? '—' : n + '/' + d);
const table = (headers, rows) =>
  [
    '| ' + headers.join(' | ') + ' |',
    '| ' + headers.map(() => '---').join(' | ') + ' |',
    ...rows.map((row) => '| ' + row.join(' | ') + ' |'),
  ].join('\n');
const names = ['V4_3 best U359', 'V4_3 final U360', 'V4_4 best U427', 'V4_4 final U480'];
const ids = ['v43-best', 'v43-final', 'best', 'final'];
const keys = {
  standard: [
    'combo1_final',
    'reimu',
    'remilia',
    'sakuya',
    'tenshi',
    'v1_final',
    'youmu_normal',
    'youmu_super',
    'yuyuko',
  ],
  original: ['sakuya-final', 'remilia-best', 'remilia-final', 'allround1-final'],
  v2: ['sakuya-v2', 'yuyuko-v2', 'reimu-v2', 'remilia-v2', 'iku-v2', 'iku-boss'],
  v3: ['reimu', 'sakuya', 'remilia', 'yuyuko', 'iku'],
};
const labels = {
  combo1_final: 'Combo1 final',
  v1_final: 'V1 final',
  youmu_normal: 'Lua Youmu normal',
  youmu_super: 'Lua Youmu super',
  'sakuya-final': 'Sakuya V1 final',
  'remilia-best': 'Remilia V1 best',
  'remilia-final': 'Remilia V1 final',
  'allround1-final': 'Allround1 final',
  'sakuya-v2': 'Sakuya V2 final',
  'yuyuko-v2': 'Yuyuko V2 final',
  'reimu-v2': 'Reimu V2 final',
  'remilia-v2': 'Remilia V2 final',
  'iku-v2': 'Iku V2 best',
  'iku-boss': 'Boss Iku V1 final',
};
const counts = (rows) => ({
  sets: rows.length,
  wins: sum(rows, (r) => +r.win),
  roundsWon: sum(rows, (r) => r.rounds.at(-1).score[0]),
  roundsLost: sum(rows, (r) => r.rounds.at(-1).score[1]),
  meanDamageDealt: ratio(
    sum(rows, (r) => r.dmgDealt),
    rows.length,
  ),
  meanDamageTaken: ratio(
    sum(rows, (r) => r.dmgTaken),
    rows.length,
  ),
  ...spiritSummary(rows),
});

function forensic(rows, matches) {
  const standard = summarizeForensics(rows);
  const details = rows.flatMap((row) => row.upgraded);
  const crush = details.flatMap((row) => row.crushes);
  const converted = crush.filter((row) => row.damage > 0);
  const charges = details.flatMap((row) => row.charges);
  const air = details.flatMap((row) => row.airLinks);
  const contacts = air.filter((row) => row.contact !== undefined);
  const gap = contacts.filter((row) => row.gap).length;
  const spells = Object.fromEntries(
    [603, 604].map((id) => {
      const r = standard.spellCards.byId[id];
      return [
        id,
        {
          casts: r.casts,
          hitOrCrush: r.hits + r.crushOnly,
          chipOnly: r.chipOnly,
          whiffs: r.pureWhiffs,
          blockedNoChip: r.blockOnly,
          chipDamage: r.chipDamage,
        },
      ];
    }),
  );
  const clones = Object.fromEntries(
    [602, 605].map((id) => [
      id,
      Object.fromEntries(
        ['casts', 'activeFrames', 'damage', 'ownDamageTaken', 'netDamage', 'guardCrushes'].map(
          (k) => [k, sum(details, (r) => r.clones[id][k])],
        ),
      ),
    ]),
  );
  const shots = Object.fromEntries(
    Object.entries(standard.supers).map(([move, r]) => [
      move,
      { ...r, unresolvedOrStandalone: r.cast - r.gapless - r.gapped },
    ]),
  );
  return {
    crush22B: {
      total: crush.length,
      converted: converted.length,
      highJumpJ2aTwoC: converted.filter((r) => r.highJumpJ2aTwoC).length,
      anyJ2aTwoC: converted.filter((r) => r.route === 'j2a_2c').length,
      directTwoC: converted.filter((r) => r.freshDirectTwoC).length,
      meanConversionDamage: ratio(
        sum(converted, (r) => r.damage),
        converted.length,
      ),
    },
    remilia: standard.remilia22B,
    charge: {
      total: charges.length,
      perBO3: ratio(charges.length, rows.length),
      uncovered: charges.filter((r) => !r.initialCover).length,
      covered: charges.filter((r) => r.initialCover).length,
      coveredAtCommit: charges.filter((r) => r.commitCover).length,
      guardCrushes: sum(charges, (r) => r.guardCrushes),
    },
    spells,
    clones,
    unassignedCloneFrames: sum(details, (r) => r.unassignedCloneFrames),
    shots,
    air: {
      starts: air.length,
      contacts: contacts.length,
      gaps: gap,
      gapless: contacts.length - gap,
      unconnected: air.length - contacts.length,
      gapRate: ratio(gap, contacts.length),
      guardedJ6A: standard.airPressure.guardedJ6A,
    },
    economy: spiritSummary(matches),
    liveObserverReplay: Object.fromEntries(
      Object.keys(details[0].telemetry).map((k) => [k, sum(details, (r) => r.telemetry[k])]),
    ),
  };
}

function trainingCounters(updates) {
  const entries = updates.map((update) => update.behavior.badHabits);
  return Object.fromEntries(
    ['airJ6cContacts', 'airJ6cGapCount', 'charged3ATotal', 'uncoveredCharged3A'].map((k) => [
      k,
      sum(entries, (r) => r[k] ?? 0),
    ]),
  );
}

async function build() {
  const prior = await read(root + 'ppo-macro-v4-3-report.json');
  const training = await read(root + 'ppo-macro-v4-4/summary.json');
  const metrics = await read('output/ml-models/youmu_ppo_macro_v4_4_metrics.json');
  assert.deepEqual(
    [training.selectedUpdate, metrics.selectedUpdate, metrics.updates.at(-1).update],
    [427, 427, 480],
  );
  const integrity = await read(work + 'integrity.json');
  const trainingHoldout = await read(work + 'holdout.json');
  const benchmarks = Object.fromEntries(
    await Promise.all(
      ['pressure', 'combo', 'tech-catch'].map(async (k) => [
        k,
        await read(work + 'held-' + k + '.json'),
      ]),
    ),
  );
  for (const row of benchmarks.pressure.models) {
    const trials = row.runs
      .filter((r) => ['mid', 'corner'].includes(benchmarks.pressure.snapshots[r.sample].kind))
      .flatMap((r) => r.trials);
    assert.equal(trials.length, 160);
    Object.assign(row.pressure, {
      charged3A: sum(trials, (r) => r.audit.charged[304]),
      starts3A: sum(trials, (r) => r.audit.normals[304]),
      nakedCharged3A: sum(trials, (r) => r.nakedCharged3A),
    });
  }
  const checkpoints = Object.fromEntries(
    ids.map((id, i) => {
      const { model, sha256 } = benchmarks.combo.models[i];
      const reference =
        i < 2
          ? prior.checkpoints[i === 0 ? 'best' : 'final'].sha256
          : training.exportsSha256[model + '.json'];
      assert.equal(sha256, reference, model);
      return [id, { model, sha256, update: [359, 360, 427, 480][i] }];
    }),
  );
  for (const [i, id] of ['best', 'final'].entries()) {
    const original = prior.benchmarks[id];
    for (const k of [
      'n',
      'spiritDamage',
      'hit',
      'counter',
      'catches',
      'activated',
      'stuffed',
      'charged3A',
      'starts3A',
      'nakedCharged3A',
    ]) {
      assert.equal(benchmarks.pressure.models[i].pressure[k], original.pressure[k], k);
    }
    for (const k of ['n', 'limitRate', 'damage'])
      assert.equal(benchmarks.combo.models[i].summary[k], original.combo[k], k);
    for (const k of ['n', 'hit'])
      assert.equal(benchmarks['tech-catch'].models[i].summary[k], original.tech[k], k);
  }
  assert.deepEqual(
    Object.values(benchmarks).map((row) => row.snapshots.length),
    [80, 60, 40],
  );
  const aggregated = Object.fromEntries(ids.map((id) => [id, {}]));
  const raw = [];
  for (const job of await read(work + 'jobs.json')) {
    const key = [job.id, job.suite, job.key, job.seed].join('-');
    const record = await read(work + 'combat-' + key + '.json');
    assert.deepEqual(record.job, job);
    assert.ok(
      record.batch.matchResults.every(
        (m) =>
          Math.max(...m.rounds.at(-1).score) === 2 && m.win === (m.rounds.at(-1).score[0] === 2),
      ),
      key,
    );
    if (['v2', 'v3'].includes(job.suite)) {
      record.forensics = await read(work + 'audit-' + key + '.json');
      assert.ok(record.forensics.every((row) => row.step6Revision === 3));
    }
    const suite = (aggregated[job.id][job.suite] ??= {});
    const rival = (suite[job.key] ??= { matches: [], forensics: [] });
    rival.matches.push(...record.batch.matchResults);
    rival.forensics.push(...(record.forensics ?? []));
    raw.push(record);
  }
  const pooledForensics = {};
  const combat = {};
  for (const [id, suites] of Object.entries(aggregated)) {
    combat[id] = {};
    for (const [suite, rows] of Object.entries(suites)) {
      const cells = Object.values(rows);
      const matches = cells.flatMap((r) => r.matches);
      combat[id][suite] = {
        total: counts(matches),
        byOpponent: Object.fromEntries(
          Object.entries(rows).map(([key, r]) => [key, counts(r.matches)]),
        ),
      };
      if (['v2', 'v3'].includes(suite)) {
        const f = (pooledForensics[id] ??= {});
        f[suite] = {
          total: forensic(
            cells.flatMap((r) => r.forensics),
            matches,
          ),
          byOpponent: Object.fromEntries(
            Object.entries(rows).map(([key, r]) => [key, forensic(r.forensics, r.matches)]),
          ),
        };
      }
    }
  }
  for (const [i, id] of ['v43-best', 'v43-final'].entries()) {
    const source = prior.combat[i === 0 ? 'best' : 'final'];
    const map = {
      standard: source.standard,
      original: Object.fromEntries(keys.original.map((k) => [k, source.rivals[k]])),
      v2: source.v2,
    };
    for (const [suite, rows] of Object.entries(map)) {
      const byOpponent = Object.fromEntries(
        Object.entries(rows).map(([key, r]) => [key, { sets: r.matches, wins: r.wins }]),
      );
      const historical = {
        total: {
          sets: sum(Object.values(byOpponent), (r) => r.sets),
          wins: sum(Object.values(byOpponent), (r) => r.wins),
        },
        byOpponent,
      };
      if (combat[id][suite]) {
        for (const [k, r] of Object.entries(byOpponent)) {
          assert.equal(combat[id][suite].byOpponent[k].wins, r.wins);
          assert.equal(combat[id][suite].byOpponent[k].sets, r.sets);
        }
      } else combat[id][suite] = historical;
    }
    combat[id]['standard-06'] = {
      total: { sets: source.standardTotal06.matches, wins: source.standardTotal06.wins },
    };
  }
  combat['v43-best'].direct = {
    total: {
      sets: 10,
      wins: prior.combat.best.direct.final.wins,
      roundsWon: prior.combat.best.direct.final.roundsWon,
      roundsLost: prior.combat.best.direct.final.roundsLost,
    },
  };
  assert.deepEqual(
    keys.v3.map((k) => combat['v43-final'].v3.byOpponent[k].wins),
    [1, 10, 9, 5, 0],
  );
  assert.deepEqual(
    ids.map((id) => combat[id].standard.total.sets),
    [100, 100, 100, 100],
  );
  for (const id of ['best', 'final']) {
    const variant = combat[id]['standard-06'];
    for (const k of keys.standard.filter((k) => !variant.byOpponent[k]))
      variant.byOpponent[k] = combat[id].standard.byOpponent[k];
    variant.total = { sets: 100, wins: sum(Object.values(variant.byOpponent), (r) => r.wins) };
    for (const [suite, n] of Object.entries({ original: 40, v2: 60, v3: 50, direct: 10 })) {
      assert.equal(combat[id][suite].total.sets, n, id + '/' + suite);
    }
  }
  const compare = (id) => {
    const row = combat[id];
    return [
      row.v2.total.wins + row.v3.total.wins,
      row.direct?.total.wins ?? 5,
      row.standard.total.wins,
    ];
  };
  const rank = [...ids]
    .filter((id) => id !== 'v43-best')
    .sort((a, b) => {
      const x = compare(a),
        y = compare(b);
      return y[0] - x[0] || y[1] - x[1] || y[2] - x[2];
    });
  const candidate = rank.find((id) => ['best', 'final'].includes(id));
  const telemetry = {
    v44Updates: trainingCounters(metrics.updates.slice(360)),
    last20: trainingCounters(metrics.updates.slice(-20)),
    matchedV44BO3: Object.fromEntries(
      ['best', 'final'].map((id) => [
        id,
        Object.fromEntries(
          ['v2', 'v3'].map((suite) => [suite, pooledForensics[id][suite].total.liveObserverReplay]),
        ),
      ]),
    ),
  };
  return {
    checkpoints,
    integrity,
    trainingHoldout,
    benchmarks,
    combat,
    pooledForensics,
    telemetry,
    showcase: {
      primary: rank[0],
      v44Candidate: candidate,
      basis: 'Pooled V2+V3 BO3 wins, then direct wins, then historical Standard 100.',
    },
    raw,
  };
}

function render(r) {
  const { combat, benchmarks, pooledForensics, telemetry, showcase, integrity, trainingHoldout } =
    r;
  const label = (id) => names[ids.indexOf(id)];
  const row = (title, f) => [title, ...ids.map(f)];
  const held = (title, kind, f) => [title, ...benchmarks[kind].models.map(f)];
  const score = (c) => (c ? fraction(c.wins, c.sets) : '—');
  const league = (key) =>
    table(
      ['Matchup', ...names],
      [
        ...keys[key].map((k) => row(labels[k] ?? k, (id) => score(combat[id][key]?.byOpponent[k]))),
        row('Pooled', (id) => score(combat[id][key]?.total)),
      ],
    );
  const t = (name, f) => [name, ...['v43-final', 'best', 'final'].map(f)];
  const lines = [
    '# Youmu PPO Macro V4_4 Step 6 evaluation',
    '',
    `**Primary showcase pick · ${label(showcase.primary)}.** The V4_4 candidate, ${label(showcase.v44Candidate)}, won ${combat[showcase.v44Candidate].v2.total.wins + combat[showcase.v44Candidate].v3.total.wins}/110 across the two rival suites and ${score(combat[showcase.v44Candidate].direct.total)} against U360 directly. Selection ranks pooled V2 and V3 wins first, then the direct result, then historical Standard 100.`,
    '',
    '## Protocol and replay provenance',
    '',
    'Youmu played P1 in the original evaluator with the archived decks, frame limits and seed order. Historical Standard uses P1 action/button 0.6/1.0 and neural P2 0.5/0.8. The 0.6 Standard control repeats the neural matches at 0.6 for all four settings and shares the seven Lua rows. V1 final uses seeds 1–20. All other matchups use seeds 1–10. Original, V2, V3 and direct use action/button temperature 0.6 on both sides. V3 uses the five selected archived checkpoints. Direct uses the archived Youmu mirror deck and puts U360 on P2.',
    '',
    'Pressure uses 80 ordered snapshots and 160 main trials at seed 7 and 90f. Combo uses 30 corner and 30 midscreen pins, seed 7 and 200f. Tech uses 40 pins with three fixed responses and a 45f post-tech scoring window within 90f. The two V4_3 controls reproduced the historical headline outcomes. All three replay checkups use cold greedy policies.',
    '',
    `Verified ${trainingHoldout.heldSets} held-out replay sets and ${trainingHoldout.heldReplayIds} pinned payload hashes. The four V4_4 training snapshot pools match their training-time hashes and have zero set, replay ID and content-hash overlap. The inherited V4_3 training and BC provenance was checked in its archived audit. V4_4 trained against all five V3 rivals, plus V2 Remilia, V2 Iku and Boss Iku. Those BO3s measure performance against known opponents. The direct opponent U360 was also a training anchor.`,
    '',
    `Windows Below Normal priority was set and checked at process creation. Concurrency was capped at six. SHA-256 verified ${integrity.unchanged}/${integrity.checked} files. This includes the 537 files from the 531-file training inventory plus six primary exports, the six pool snapshots, and the JSONL training telemetry. No evaluation model writes.`,
    '',
    '## Held-out replay checkups',
    '',
    table(
      ['Metric', ...names],
      [
        held('Pressure · mean spirit damage', 'pressure', (m) => decimal(m.pressure.spiritDamage)),
        held('Pressure · hit', 'pressure', (m) => pct(m.pressure.hit)),
        held('Pressure · counter hit', 'pressure', (m) => pct(m.pressure.counter)),
        held(
          'Pressure · escape catch',
          'pressure',
          (m) =>
            fraction(m.pressure.catches, m.pressure.activated) +
            ' (' +
            pct(m.pressure.catchRate) +
            ')',
        ),
        held('Pressure · stuffed', 'pressure', (m) => pct(m.pressure.stuffed)),
        held('Pressure · charged 3A / naked / all 3A starts', 'pressure', (m) =>
          [m.pressure.charged3A, m.pressure.nakedCharged3A, m.pressure.starts3A].join(' / '),
        ),
        held('Combo · Limit 100', 'combo', (m) => pct(m.summary.limitRate)),
        held('Combo · corner Limit 100', 'combo', (m) => pct(m.summary.corner.limitRate)),
        held('Combo · mean damage', 'combo', (m) => decimal(m.summary.damage)),
        held('Tech catch', 'tech-catch', (m) =>
          fraction(m.runs.filter((x) => x.hit).length, m.runs.length),
        ),
        held('Tech catch · clean punish', 'tech-catch', (m) =>
          fraction(m.runs.filter((x) => x.hit && !x.gotHit).length, m.runs.length),
        ),
      ],
    ),
    '',
    '## BO3 results',
    '',
    table(
      ['Suite', ...names],
      [
        ...[
          ['Standard 100 historical', 'standard'],
          ['Standard 100 at 0.6', 'standard-06'],
          ['Original Rival 40', 'original'],
          ['V2 Rival 60', 'v2'],
          ['V3 Rival 50', 'v3'],
          ['Direct vs U360', 'direct'],
        ].map(([name, key]) => row(name, (id) => score(combat[id][key]?.total))),
        row('Direct rounds won / lost', (id) => {
          const c = combat[id].direct?.total;
          return c ? c.roundsWon + ' / ' + c.roundsLost : '—';
        }),
        row('Boss Iku rounds won / played', (id) => {
          const c = combat[id].v2?.byOpponent['iku-boss'];
          const historical = id === 'v43-best' ? '2/22' : null;
          return historical ?? fraction(c.roundsWon, c.roundsWon + c.roundsLost);
        }),
      ],
    ),
    '',
    '### Standard 100 · historical temperatures',
    '',
    league('standard'),
    '',
    '### Original Rival 40',
    '',
    league('original'),
    '',
    '### V2 Rival 60',
    '',
    league('v2'),
    '',
    '### V3 Rival 50',
    '',
    league('v3'),
    '',
    '## Upgraded forensics',
    '',
    'All three policies use the same deterministic frame replay observer. Each archived or newly generated BO3 must reproduce consumed inputs, final score, fighting frames and opponent guard-crush count. U359 has no upgraded forensic baseline. A missing denominator appears as —.',
    '',
    'A 22B conversion starts with damage before crush recovery or within the 45f fallback and follows the engine combo counter. The high jump route requires a recorded cancel from 22B into high jump, an airborne j.2A opener, a grounded 2C start and its damage in that combo. A direct 2C must originate after the crush. Remilia punish rates use clean blocked 22B entries that reached rebound action 564. Both windows require damage while Remilia is still in 564.',
    '',
    'Charged 3A counts openings that reached sequence 1. Cover is a live, hittable Myon 2C projectile at action entry. The separate commit count checks the same condition at the charged transition. A 236B or 236C gap requires an observed guard exit between the preceding melee block and the new contact or the 40f cutoff. Standalone and unresolved casts have their own count. Punish means incoming damage within 40f and graze means an attributed projectile graze in that window. Air links are next-action 415 after a guarded j.6A within 45f. The gap rate divides by links with an attributed hit or block.',
    '',
    'Spells count casts with an attributed damaging hit or guard crush, chip-only blocks, empty blocks and whiffs. Clone active frames read the signed short at offset 2262 after each fighting frame and include frozen frames while the timer stays positive. Net HP damage subtracts Youmu HP lost from opponent HP lost during that window. Spirit and flight percentages use pre-step fighting frames. Low spirit is ≤200, empty is ≤0, and flight is action 214.',
    '',
  ];
  for (const [suite, title] of [
    ['v2', 'V2 Rival 60'],
    ['v3', 'V3 Rival 50'],
  ]) {
    const get = (id) => pooledForensics[id][suite].total;
    const show = (name, f) => t(name, (id) => f(get(id)));
    lines.push(
      '### ' + title,
      '',
      table(
        ['Metric', ...names.slice(1)],
        [
          show('22B crushes / converted', (x) => x.crush22B.total + ' / ' + x.crush22B.converted),
          show(
            '22B HJC j.2A → 2C / direct 2C',
            (x) => x.crush22B.highJumpJ2aTwoC + ' / ' + x.crush22B.directTwoC,
          ),
          show('22B mean converted damage', (x) => decimal(x.crush22B.meanConversionDamage)),
          show(
            'Remilia 564 punish / blocked rebounds · 45f from block',
            (x) =>
              fraction(x.remilia.punishedRebounds, x.remilia.blockedRebounds) +
              ' (' +
              pct(x.remilia.punishRate) +
              ')',
          ),
          show(
            'Remilia 564 punish / blocked rebounds · 45f from rebound',
            (x) =>
              fraction(x.remilia.punishedFromReboundStart, x.remilia.blockedRebounds) +
              ' (' +
              pct(ratio(x.remilia.punishedFromReboundStart, x.remilia.blockedRebounds)) +
              ')',
          ),
          show(
            'Charged 3A starts / per BO3',
            (x) => x.charge.total + ' / ' + decimal(x.charge.perBO3),
          ),
          show('Charged 3A uncovered / covered / crushes', (x) =>
            [x.charge.uncovered, x.charge.covered, x.charge.guardCrushes].join(' / '),
          ),
          show('Charged 3A covered at commit', (x) => x.charge.coveredAtCommit),
          ...[
            [603, '未来永劫斩'],
            [604, '迷津慈航斩'],
          ].map(([id, name]) =>
            show(
              id + ' ' + name + ' casts / hit or crush / chip-only / empty block / whiff',
              (x) => {
                const s = x.spells[id];
                return [s.casts, s.hitOrCrush, s.chipOnly, s.blockedNoChip, s.whiffs].join(' / ');
              },
            ),
          ),
          ...[
            [602, 240],
            [605, 600],
          ].map(([id, length]) =>
            show(id + ' (' + length + 'f) casts / active frames / net HP / crushes', (x) => {
              const s = x.clones[id];
              return [s.casts, s.activeFrames, s.netDamage, s.guardCrushes].join(' / ');
            }),
          ),
          show(
            'Clone 602 / 605 opponent HP lost',
            (x) => x.clones[602].damage + ' / ' + x.clones[605].damage,
          ),
          ...['236B', '236C'].map((move) =>
            show(move + ' casts / gapless / gapped / other', (x) => {
              const s = x.shots[move];
              return [s.cast, s.gapless, s.gapped, s.unresolvedOrStandalone].join(' / ');
            }),
          ),
          show(
            '236C grazed / punished',
            (x) => x.shots['236C'].grazed + ' / ' + x.shots['236C'].punished,
          ),
          show('j.6A → j.6C starts / contacts', (x) => x.air.starts + ' / ' + x.air.contacts),
          show(
            'j.6C gapped / contacts',
            (x) => fraction(x.air.gaps, x.air.contacts) + ' (' + pct(x.air.gapRate) + ')',
          ),
          show('Low spirit / empty spirit / flight', (x) =>
            [x.economy.lowSpiritShare, x.economy.zeroSpiritShare, x.economy.flightFrameShare]
              .map(pct)
              .join(' / '),
          ),
          show('Self guard crushes', (x) => x.economy.selfGuardCrushes),
        ],
      ),
      '',
    );
  }
  const actual = ['best', 'final'].flatMap((id) =>
    ['v2', 'v3'].map((s) => pooledForensics[id][s].total),
  );
  const live = telemetry.last20;
  lines.push(
    '## Live telemetry diagnosis',
    '',
    `U461–U480 logged ${live.airJ6cContacts} attributed air contacts and ${live.airJ6cGapCount} gaps, plus ${live.uncoveredCharged3A}/${live.charged3ATotal} uncovered charged 3As (${pct(ratio(live.uncoveredCharged3A, live.charged3ATotal))}). In the V4_4 V2/V3 BO3s, offline replay found ${sum(actual, (x) => x.air.starts)} air links and ${sum(actual, (x) => x.air.contacts)} contacts. The training observer replaying the same BO3 events counted ${sum(actual, (x) => x.liveObserverReplay.airJ6cContacts)} contacts. Its handle filter tags newly spawned descendants. The existing Myon itself can hit or be blocked in sequence 3, so those contacts bypass the live handle filter. The dashboard also plots only the gapped subset.`,
    '',
    `The live charge denominator includes completed sequence 0 → 1 charges only. The numerator tests for no active Myon 2C at entry and requires the opponent within 180 px, in guard or in stun. On the same BO3 frames, the offline observer found ${sum(actual, (x) => x.charge.uncovered)}/${sum(actual, (x) => x.charge.total)} V4_4 charges without that projectile at entry and the live condition flagged ${sum(actual, (x) => x.liveObserverReplay.uncoveredCharged3A)}/${sum(actual, (x) => x.liveObserverReplay.charged3ATotal)}. The lack of projectile cover persists. Defender guard or stun can still protect startup, which is why the held-out pressure benchmark counts naked charges separately.`,
    '',
    '## Remaining gaps',
    '',
    `- ${label(showcase.v44Candidate)} won ${score(combat[showcase.v44Candidate].v2.byOpponent['iku-boss'])} against Boss Iku and ${score(combat[showcase.v44Candidate].v3.byOpponent.iku)} against V3 Iku. Each opponent has ten seeds with Youmu fixed on P1.`,
    `- On the replay pressure checkup, both V4_4 checkpoints have lower hit and mean spirit damage than U360. Their Limit 100 and clean tech punish rates both improved.`,
    `- ${label(showcase.v44Candidate)} scored ${score(combat[showcase.v44Candidate].standard.total)} on historical Standard and ${score(combat[showcase.v44Candidate].original.total)} on Original Rivals. U360 scored ${score(combat['v43-final'].standard.total)} and ${score(combat['v43-final'].original.total)}. Sakuya fell from 10/10 to ${score(combat[showcase.v44Candidate].v2.byOpponent['sakuya-v2'])} in V2 and ${score(combat[showcase.v44Candidate].v3.byOpponent.sakuya)} in V3.`,
    `- The two V4_4 checkpoints produced ${sum(actual, (x) => x.crush22B.highJumpJ2aTwoC)} verified high jump conversions across 220 rival BO3s. They took ${sum(actual, (x) => x.economy.selfGuardCrushes)} self guard crushes in those same matches.`,
    '',
    '[Raw runs, recorded inputs, frame audits and model hash manifest](./ppo-macro-v4-4-evaluation/summary.json)',
    '',
  );
  return lines.join('\n');
}

const result = await build();
await writeFile(output + 'summary.json.partial', JSON.stringify(result) + '\n');
await rename(output + 'summary.json.partial', output + 'summary.json');
await writeFile(root + 'ppo-macro-v4-4-report.md', render(result));
