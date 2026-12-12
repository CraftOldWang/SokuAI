// V5.1 历史评测报告入口。
// 按计划合并对局和专项基准，输出版本对照报告。
import assert from 'node:assert/strict';
import { rename, writeFile } from 'node:fs/promises';
import {
  archive,
  auditPath,
  forensicSuites,
  hash,
  heldKinds,
  keyFor,
  loadCombat,
  out,
  read,
  root,
  save,
  v51Out,
} from './run-v5-evaluation.mjs';
import { bo3, forensic, labels, renderForensics, table, titles, totals } from './report-v5.mjs';
import { revision } from './forensic-v5.mjs';

const work = v51Out + 'evaluation-work/';
const baselines = ['v43-final', 'v44-final', 'v5-best', 'v5-final'];
const candidates = ['v51-best', 'v51-final'];
const ids = [...baselines, ...candidates];
const opponents = ['v44-final', 'v43-final', 'v5-final'];
const rivals = ['v2', 'v3', 'v31'];
const score = (row) => row.wins + '/' + row.sets;
const pct = (n, d = 1) => (d && n != null ? ((100 * n) / d).toFixed(2) + '%' : '—');
const decimal = (n, d = 1) => (d && n != null ? (n / d).toFixed(2) : '—');
const sum = (rows, f) => rows.reduce((n, row) => n + f(row), 0);
const pooledWins = (rows, suites) => sum(suites, (suite) => rows[suite].total.wins);
const heading = (title, headers, rows) => [title, '', table(headers, rows), ''];

async function loadAudits(job, batch) {
  const stored = await read(auditPath(job, work));
  assert.deepEqual(stored.job, job);
  assert.ok(
    stored.matches.every((row) => row.revision === revision),
    keyFor(job),
  );
  assert.deepEqual(
    stored.matches.map((row) => row.seed),
    batch.matchResults.map((row) => row.seed),
    keyFor(job),
  );
  return stored.matches;
}

export async function collect(jobs, old = null) {
  const suites = {};
  for (const job of jobs) {
    const batch = await loadCombat(job, old, old ? undefined : work);
    const suite = (suites[job.suite] ??= {});
    const row = (suite[job.key] ??= {
      matches: [],
      audit: [],
      opponent: job.opponent,
      sha256: job.opponentSha256,
    });
    row.matches.push(...batch.matchResults);
    if (forensicSuites.includes(job.suite)) row.audit.push(...(await loadAudits(job, batch)));
  }
  suites['v2-requested'] = {
    ...Object.fromEntries(Object.entries(suites.v2).filter(([key]) => key !== 'iku-boss')),
    ...suites['v2-requested'],
  };
  if (suites.standard) suites['standard-06'] = { ...suites.standard, ...suites['standard-06'] };
  const combat = {},
    forensics = {};
  const flatten = (groups, field) => groups.flatMap((row) => row[field]);
  for (const [kind, suite] of Object.entries(suites)) {
    const groups = Object.values(suite);
    const matches = flatten(groups, 'matches');
    assert.equal(matches.length, kind === 'direct' ? opponents.length * 10 : totals[kind], kind);
    combat[kind] = {
      total: bo3(matches),
      byOpponent: Object.fromEntries(
        Object.entries(suite).map(([key, { matches, opponent, sha256 }]) => [
          key,
          {
            ...bo3(matches),
            opponent,
            sha256,
            seeds: matches.map((m) => m.seed),
            matchScores: matches.map((m) => m.rounds.at(-1).score),
          },
        ]),
      ),
    };
    if (kind === 'direct') assert.ok(groups.every((row) => row.matches.length === 10));
    if (forensicSuites.includes(kind)) {
      forensics[kind] = {
        total: forensic(flatten(groups, 'audit'), matches),
        byOpponent: Object.fromEntries(
          Object.entries(suite).map(([key, row]) => [key, forensic(row.audit, row.matches)]),
        ),
      };
    }
  }
  const groups = rivals.flatMap((suite) => Object.values(suites[suite]));
  forensics.pooled = forensic(flatten(groups, 'audit'), flatten(groups, 'matches'));
  assert.equal(forensics.pooled.sets, 160);
  return { combat, forensics };
}

async function benchmarks(plan, prior) {
  const result = {};
  for (const kind of heldKinds) {
    const current = await read(work + 'held-' + kind + '.json');
    const old = prior.benchmarks[kind];
    for (const key of [
      'snapshots',
      'heldSets',
      'heldReplays',
      'seed',
      'horizon',
      'version',
      'protocol',
    ]) {
      assert.deepEqual(current[key], old[key], kind + '.' + key);
    }
    if (kind === 'pressure')
      for (const row of current.models) {
        const trials = row.runs
          .filter((r) => ['mid', 'corner'].includes(current.snapshots[r.sample].kind))
          .flatMap((r) => r.trials);
        assert.equal(trials.length, 160);
        Object.assign(row.pressure, {
          charged3A: sum(trials, (r) => r.audit.charged[304]),
          starts3A: sum(trials, (r) => r.audit.normals[304]),
          nakedCharged3A: sum(trials, (r) => r.nakedCharged3A),
        });
      }
    const [u480, best, final] = current.models;
    const field = kind === 'pressure' ? 'pressure' : 'summary';
    assert.deepEqual(u480[field], old.models['v44-final'][field], kind + ' U480 summary');
    assert.deepEqual(u480.runs, old.models['v44-final'].runs, kind + ' U480 trial parity');
    const models = { ...old.models, 'v51-best': best, 'v51-final': final };
    for (const id of ids) assert.equal(models[id].sha256, plan.checkpoints[id].sha256, id);
    result[kind] = { ...current, models };
  }
  return result;
}

function paired(combat, left, right, suites) {
  const counts = { bothWin: 0, onlyLeft: 0, onlyRight: 0, bothLose: 0 };
  for (const suite of suites) {
    const first = combat[left][suite].byOpponent;
    const second = combat[right][suite].byOpponent;
    assert.deepEqual(Object.keys(first).sort(), Object.keys(second).sort());
    for (const [key, row] of Object.entries(first)) {
      const other = second[key];
      assert.equal(row.opponent, other.opponent);
      if (row.sha256 && other.sha256) assert.equal(row.sha256, other.sha256);
      assert.deepEqual(row.seeds, other.seeds);
      for (const [i, match] of row.matchScores.entries()) {
        const a = match[0] === 2,
          b = other.matchScores[i][0] === 2;
        counts[a ? (b ? 'bothWin' : 'onlyLeft') : b ? 'onlyRight' : 'bothLose']++;
      }
    }
  }
  return { ...counts, delta: counts.onlyLeft - counts.onlyRight };
}

export async function build() {
  const [plan, prior, archiveData, evalIntegrity, training, modelIntegrity, trainingHoldout] =
    await Promise.all([
      read('benchmarks/manifests/v5-1-eval-plan.json'),
      read(out + 'eval-summary.json'),
      read(archive),
      read(work + 'integrity.json'),
      read(v51Out + 'summary.json'),
      read(v51Out + 'model-integrity.json'),
      read(v51Out + 'holdout.json'),
    ]);
  for (const [path, expected] of Object.entries(plan.references))
    assert.equal(await hash(path), expected, path);
  assert.equal(await hash(archive), plan.sourceSha256);
  assert.equal(modelIntegrity.changed, 0);
  assert.equal(trainingHoldout.heldOutOverlap, 0);
  assert.deepEqual(evalIntegrity.changed, []);
  for (const [id, pin] of Object.entries(plan.checkpoints))
    assert.equal(evalIntegrity.sha256[pin.path], pin.sha256, id);
  const combat = { ...prior.combat },
    forensics = { ...prior.forensics };
  const cachedV43 = await collect(plan.baselineAudits, archiveData);
  for (const suite of forensicSuites) {
    assert.deepEqual(cachedV43.combat[suite], prior.combat['v43-final'][suite]);
  }
  forensics['v43-final'] = cachedV43.forensics;
  for (const id of candidates) {
    const result = await collect(plan.jobs.filter((job) => job.id === id));
    combat[id] = result.combat;
    forensics[id] = result.forensics;
  }
  const comparisons = {};
  for (const [left, right] of [
    ...candidates.flatMap((id) => baselines.map((base) => [id, base])),
    candidates.toReversed(),
  ]) {
    comparisons[left + '/' + right] = Object.fromEntries(
      [...Object.keys(titles).map((suite) => [suite, [suite]]), ['rival160', rivals]].map(
        ([key, suites]) => [key, paired(combat, left, right, suites)],
      ),
    );
  }
  return {
    checkpoints: plan.checkpoints,
    reference: { ...plan.references, [archive]: plan.sourceSha256 },
    combat,
    forensics,
    paired: comparisons,
    benchmarks: await benchmarks(plan, prior),
    training: training.ppo,
    trainingHoldout,
    integrity: { training: modelIntegrity, evaluation: evalIntegrity },
    jobCount: plan.jobs.length,
    baselineAudits: plan.baselineAudits.length,
  };
}

export function render(result) {
  const {
    checkpoints,
    combat,
    forensics,
    benchmarks: held,
    paired,
    training,
    trainingHoldout,
    integrity,
  } = result;
  const names = {
    'v43-final': 'V4_3 U360',
    'v44-final': 'V4_4 U480',
    'v5-best': 'V5 U210',
    'v5-final': 'V5 U240',
    'v51-best': `V5.1 best U${checkpoints['v51-best'].update}`,
    'v51-final': 'V5.1 final U420',
  };
  const cols = ids.map((id) => names[id]);
  const results = (label, f) => [label, ...ids.map(f)];
  const heldRow = (label, kind, f) => results(label, (id) => f(held[kind].models[id]));
  const behavior = (label, f) => results(label, (id) => f(forensics[id].pooled));
  const pooled = (id) => pooledWins(combat[id], rivals);
  const direct = (id) => sum(opponents, (opp) => combat[id].direct.byOpponent[opp].wins);
  const [first, second] = [...candidates].sort(
    (a, b) =>
      pooled(b) - pooled(a) ||
      direct(b) - direct(a) ||
      combat[b].standard.total.wins - combat[a].standard.total.wins,
  );
  const lines = [
    '# Youmu PPO Macro V5.1 · Full-Match Mastery',
    '',
    `${names[first]} ranks first among the V5.1 checkpoints on archived rival wins, with pooled head-to-head and Standard 100 as tiebreakers. The two checkpoints won ${pooled(first)}/160 and ${pooled(second)}/160 rival BO3s, and ${direct(first)}/30 and ${direct(second)}/30 directly against the three baselines. U480 won ${pooled('v44-final')}/160 archived rival BO3s.`,
    '',
    ...heading(
      '## BO3 strength',
      ['Suite', ...cols],
      [
        ...Object.entries(titles).map(([key, title]) =>
          results(title, (id) => score(combat[id][key].total)),
        ),
        results('Archived V2 + V3', (id) => pooledWins(combat[id], rivals.slice(0, 2)) + '/110'),
        results('Archived V2 + V3 + V3.1', (id) => pooled(id) + '/160'),
      ],
    ),
    ...heading(
      '## Direct head-to-head',
      ['P1', 'P2', 'BO3 wins', 'Round score'],
      [
        ...candidates.flatMap((id) => opponents.map((opp) => [id, opp])),
        ['v44-final', 'v43-final'],
        ['v5-best', 'v44-final'],
        ['v5-final', 'v44-final'],
      ].map(([id, opp]) => {
        const row = combat[id].direct.byOpponent[opp];
        return [names[id], names[opp], score(row), row.roundsWon + '–' + row.roundsLost];
      }),
    ),
    '## Paired rivalry',
    '',
    'Cells show first-only wins / second-only wins / net wins for the same matchup and seed. The 160-match pool uses the archived Iku boss.',
    '',
    table(
      ['Pair', 'V2 60', 'V2 60 with Iku V2 final', 'V3 50', 'V3.1 50', 'Pooled 160'],
      Object.entries(paired).map(([pair, r]) => [
        pair
          .split('/')
          .map((id) => names[id])
          .join(' vs '),
        ...['v2', 'v2-requested', 'v3', 'v31', 'rival160'].map((key) =>
          [r[key].onlyLeft, r[key].onlyRight, r[key].delta].join(' / '),
        ),
      ]),
    ),
    '',
    ...heading(
      '## Held-out replay benchmarks',
      ['Metric', ...cols],
      [
        heldRow('Pressure 80 · mean spirit damage', 'pressure', (m) =>
          decimal(m.pressure.spiritDamage),
        ),
        ...[
          ['crush', 'guard crush'],
          ['hit', 'hit'],
          ['counter', 'counter hit'],
          ['catchRate', 'escape catch'],
          ['stuffed', 'stuffed'],
        ].map(([key, label]) =>
          heldRow('Pressure · ' + label, 'pressure', (m) => pct(m.pressure[key])),
        ),
        heldRow('Pressure · charged 3A / naked / all starts', 'pressure', (m) =>
          [m.pressure.charged3A, m.pressure.nakedCharged3A, m.pressure.starts3A].join(' / '),
        ),
        heldRow('Combo 60 · Limit 100', 'combo', (m) => pct(m.summary.limitRate)),
        heldRow('Combo · midscreen Limit 100', 'combo', (m) => pct(m.summary.mid.limitRate)),
        heldRow('Combo · corner Limit 100', 'combo', (m) => pct(m.summary.corner.limitRate)),
        heldRow('Combo · mean damage', 'combo', (m) => decimal(m.summary.damage)),
        heldRow(
          'Tech Catch 40 · hits / 120 responses',
          'tech-catch',
          (m) => m.runs.filter((r) => r.hit).length + '/120',
        ),
        heldRow(
          'Tech Catch · clean punish',
          'tech-catch',
          (m) => m.runs.filter((r) => r.hit && !r.gotHit).length + '/120',
        ),
      ],
    ),
    ...heading(
      '## Pooled behavior rates · 160 BO3s per checkpoint',
      ['Metric', ...cols],
      [
        behavior('Okizeme conversion', (r) =>
          pct(r.okizeme.combined.convertedWindows, r.okizeme.combined.opportunities),
        ),
        behavior('Resolved 236B gapless', (r) =>
          pct(r.specials['236B'].gapless, r.specials['236B'].gapless + r.specials['236B'].gapped),
        ),
        behavior('j.6C contact gap rate', (r) =>
          r.air.gapRate == null ? '—' : pct(r.air.gapRate),
        ),
        ...[603, 604].map((id) =>
          behavior(id + ' true hit rate', (r) => pct(r.spells[id].trueHits, r.spells[id].casts)),
        ),
        ...[602, 605].map((id) =>
          behavior(id + ' net HP per cast', (r) =>
            decimal(r.clones[id].netDamage, r.clones[id].casts),
          ),
        ),
        behavior('Limit 100 share of non-spell spirit spends', (r) =>
          pct(r.spiritSpends.limit100Count, r.spiritSpends.allCount),
        ),
      ],
    ),
    '## Deep behavior forensics',
    '',
    'The input observer checks consumed inputs against the match tape, including score, fighting and flight frames, and guard-crush counts. A dash marks zero opportunities. Okizeme uses damage or guard contact within 90 frames of knockdown or wakeup. The pooled rate counts each episode once. Resolved 236B rates use gapless plus gapped links as the denominator. Clone net HP is opposing HP lost minus Youmu HP lost while the clone is active.',
    '',
    ...renderForensics(
      'Archived V2 + V3 + V3.1 · pooled 160 BO3s',
      (id) => forensics[id].pooled,
      ids,
      names,
    ),
    ...forensicSuites.flatMap((suite) =>
      renderForensics(titles[suite], (id) => forensics[id][suite].total, ids, names),
    ),
    '## Matchup breakdown',
    '',
  ];
  for (const [key, title] of Object.entries(titles)) {
    lines.push(
      ...heading(
        '### ' + title,
        ['Opponent', ...cols],
        Object.keys(combat[ids[0]][key].byOpponent).map((opp) =>
          results(labels[opp] ?? opp, (id) => score(combat[id][key].byOpponent[opp])),
        ),
      ),
    );
  }
  const bo3Mix = training.allUpdates.bo3;
  lines.push(
    '## Training and provenance',
    '',
    `U241–U420 completed ${bo3Mix.completed} BO3s. ${bo3Mix.frameCapped} ended at the fighting-frame cap. Full-match episodes by opponent pool were ${bo3Mix.byPool.lua} Lua/God, ${bo3Mix.byPool['human-bc']} rivals, ${bo3Mix.byPool.anchor} anchors, and ${bo3Mix.byPool.selfplay} self-play. The ordinary reset sampler used 71% BO3 and 29% maintenance drills. GRPO collected ${training.allUpdates.grpoMacroSteps} additional steps against ${training.allUpdates.ppoMacroSteps} ordinary PPO steps. The percentages use separate sampling units.`,
    '',
    `Verified zero held-out overlap across four rollout pools, ${trainingHoldout.bc.replays} BC replays and ${trainingHoldout.demos.routes} demo routes against ${trainingHoldout.heldSets} held-out sets and ${trainingHoldout.heldReplays} replay payloads. The V5.1 candidates used the V5 BO3 protocol, fixed seeds and decks. U360 forensic totals were reconstructed from its cached inputs. Other baseline forensics and held-out results were reused from V5. U480 reproduced every held-out trial.`,
    '',
    `All ${integrity.training.checked} pre-existing model-file SHA-256 hashes matched after training. All ${integrity.evaluation.checked} model files present at the start of evaluation matched afterward. For both exports, JSON and packed JS maximum logit error stayed within 1e-5. The trainer closed its six ordinary worker threads and grouped worker, and evaluation joined every worker thread.`,
    '',
  );
  return lines.join('\n');
}

export async function report() {
  const result = await build();
  const markdown = render(result);
  await save(v51Out + 'eval-summary.json', result);
  const path = root + 'ppo-macro-v5-1-report.md';
  await writeFile(path + '.partial', markdown);
  await rename(path + '.partial', path);
  console.log(path, v51Out + 'eval-summary.json');
}
