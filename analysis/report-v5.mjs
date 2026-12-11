// V5 历史评测报告入口。
// 核对留出集并汇总 BO3、行为指标与版本对照。
import assert from 'node:assert/strict';
import { writeFile, rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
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
  work,
} from './run-v5-evaluation.mjs';
import { summarizeForensics } from './report-v4-3.mjs';
import { spiritSummary } from '../ml/spirit-economy.mjs';
import { revision } from './forensic-v5.mjs';

const ids = ['v43-final', 'v44-final', 'v5-best', 'v5-final'];
const analyzed = ids.slice(1);
const names = {
  'v43-final': 'V4_3 U360',
  'v44-final': 'V4_4 U480',
  'v5-best': 'V5 U210',
  'v5-final': 'V5 U240',
};
export const titles = {
  standard: 'Standard 100',
  'standard-06': 'Standard 100 at 0.6',
  original: 'Original Rival 40',
  v2: 'V2 Rival 60 · archived boss',
  'v2-requested': 'V2 Rival 60 · Iku V2 final boss',
  v3: 'V3 Specialist Rival 50',
  v31: 'V3.1 Human-Like Rival 50',
  'iku-god': 'Iku God AI 10',
};
export const labels = {
  combo1_final: 'Combo1 final',
  v1_final: 'Youmu V1 final',
  youmu_normal: 'Lua Youmu normal',
  youmu_super: 'Lua Youmu super',
  'sakuya-final': 'Sakuya V1 final',
  'remilia-best': 'Remilia V1 best',
  'remilia-final': 'Remilia V1 final',
  'allround1-final': 'Allround1 final',
  'iku-v2': 'Iku V2 best',
  'iku-boss': 'Boss Iku V1 final',
  'iku-v2-final': 'Boss Iku V2 final',
  'iku-god': 'Iku God AI',
};
export const totals = {
  standard: 100,
  'standard-06': 100,
  original: 40,
  v2: 60,
  'v2-requested': 60,
  v3: 50,
  v31: 50,
  'iku-god': 10,
};
const sum = (rows, f) => rows.reduce((n, row) => n + f(row), 0);
const count = (rows, f) => rows.filter(f).length;
const ratio = (n, d) => (d ? n / d : null);
const pct = (n) => (n == null ? '—' : (100 * n).toFixed(2) + '%');
const decimal = (n) => (n == null ? '—' : n.toFixed(2));
const frac = (n, d) => (d ? n + '/' + d : '—');
const list = (...items) => items.join(' / ');
const score = (row) => frac(row?.wins, row?.sets);
const add = (rows, key) => sum(rows, (row) => row[key]);
const fields = (rows, keys) => Object.fromEntries(keys.map((key) => [key, add(rows, key)]));
export const table = (headers, rows) =>
  [
    '| ' + headers.join(' | ') + ' |',
    '| ' + headers.map(() => '---').join(' | ') + ' |',
    ...rows.map((row) => '| ' + row.join(' | ') + ' |'),
  ].join('\n');

export function bo3(matches) {
  return {
    sets: matches.length,
    wins: count(matches, (m) => m.win),
    roundsWon: sum(matches, (m) => m.rounds.at(-1).score[0]),
    roundsLost: sum(matches, (m) => m.rounds.at(-1).score[1]),
    meanDamageDealt: ratio(add(matches, 'dmgDealt'), matches.length),
    meanDamageTaken: ratio(add(matches, 'dmgTaken'), matches.length),
    spirit: spiritSummary(matches),
  };
}

export function forensic(rows, matches) {
  const previous = summarizeForensics(rows);
  const details = rows.map((row) => row.details);
  const crushes = details.flatMap((row) => row.conversions);
  const converted = crushes.filter((row) => row.damage > 0);
  const charges = details.flatMap((row) => row.charges);
  const crushTypes = details.flatMap((row) => row.guardCrushes);
  const spells = Object.fromEntries(
    [603, 604].map((id) => {
      const r = previous.spellCards.byId[id];
      const row = {
        casts: r.casts,
        trueHits: r.hits,
        crushOnly: r.crushOnly,
        hitOrCrush: r.hits + r.crushOnly,
        chipOnly: r.chipOnly,
        whiff: r.pureWhiffs,
        emptyBlock: r.blockOnly,
        chipDamage: r.chipDamage,
      };
      assert.equal(row.casts, row.hitOrCrush + row.chipOnly + row.whiff + row.emptyBlock);
      return [id, row];
    }),
  );
  const clones = Object.fromEntries(
    [602, 605].map((id) => [
      id,
      fields(
        details.map((row) => row.clones[id]),
        ['casts', 'activeFrames', 'damage', 'ownDamageTaken', 'netDamage', 'guardCrushes'],
      ),
    ]),
  );
  const chargeByAction = Object.fromEntries(
    [304, 302].map((id) => {
      const attempts = charges.filter((row) => row.id === id);
      const whiffs = attempts.filter((row) => !row.hit && !row.block);
      return [
        id,
        {
          attempts: attempts.length,
          uncovered: count(attempts, (row) => !row.initialCover),
          coveredAtCommit: count(attempts, (row) => row.commitCover),
          whiffs: whiffs.length,
          uncoveredWhiffs: count(whiffs, (row) => !row.initialCover),
          instantCrushes: add(attempts, 'instantCrushes'),
          ordinaryCrushes: add(attempts, 'drainCrushes'),
        },
      ];
    }),
  );
  const recovery = details.flatMap((row) => row.remiliaRecovery);
  const outcomes = (rows) => ({
    opportunities: rows.length,
    hits: add(rows, 'hits'),
    guardContacts: add(rows, 'guardContacts'),
    hitWindows: count(rows, (row) => row.hits > 0),
    guardWindows: count(rows, (row) => row.guardContacts > 0),
    convertedWindows: count(rows, (row) => row.hits > 0 || row.guardContacts > 0),
  });
  const recoveries = recovery.filter((row) => row.landing || row.rebound);
  const recover = (phase) => {
    const attempts = recovery.filter((row) => row[phase]);
    return {
      opportunities: attempts.length,
      hits: add(attempts, phase + 'Hits'),
      punished: count(attempts, (row) => row[phase + 'Hits'] > 0),
    };
  };
  const oki = details.flatMap((row) => row.oki);
  const movement = fields(
    details.map((row) => row.movement),
    ['fightingFrames', 'flightFrames', 'neutralFrames', 'neutralBackWalkFrames', 'standoffFrames'],
  );
  const economy = spiritSummary(matches);
  assert.equal(movement.flightFrames, economy.flightFrames);
  assert.equal(movement.fightingFrames, economy.fightingFrames);
  const { airPressure: air, bulletDefense } = previous;
  return {
    sets: rows.length,
    crush22B: {
      count: crushes.length,
      converted: converted.length,
      highJumpJ2aTwoC: count(converted, (row) => row.highJumpJ2aTwoC),
      freshDirectTwoC: count(converted, (row) => row.freshDirectTwoC),
      damage: add(converted, 'damage'),
      meanDamage: ratio(add(converted, 'damage'), converted.length),
    },
    remilia: {
      archiveDefinition: previous.remilia22B,
      landing560: recover('landing'),
      rebound564: recover('rebound'),
      anyRecovery: {
        opportunities: recoveries.length,
        hits: sum(recoveries, (row) => row.landingHits + row.reboundHits),
        punished: count(recoveries, (row) => row.landingHits + row.reboundHits > 0),
      },
    },
    charge: chargeByAction,
    guardCrush: {
      all: crushTypes.length,
      instantCharged: count(crushTypes, (row) => row.type === 'chargedInstant'),
      spiritDrain: count(crushTypes, (row) => row.type === 'spiritDrain'),
      otherInstant: count(crushTypes, (row) => row.type === 'otherInstant'),
    },
    spiritSpends: fields(
      details.map((row) => row.spends),
      ['allCount', 'allSpirit', 'limit100Count', 'limit100Spirit'],
    ),
    spells,
    clones,
    unassignedCloneFrames: add(details, 'unassignedCloneFrames'),
    specials: Object.fromEntries(
      Object.entries(previous.supers).map(([key, row]) => [
        key,
        { ...row, standaloneOrUnresolved: row.cast - row.gapped - row.gapless },
      ]),
    ),
    air: {
      guardedJ6A: air.guardedJ6A,
      j6cLinks: air.gaplessJ6C + air.gappedJ6C + air.unconnectedJ6C,
      gapless: air.gaplessJ6C,
      gapped: air.gappedJ6C,
      unconnected: air.unconnectedJ6C,
      gapRate: air.j6cContactGapRate,
    },
    movement: {
      ...movement,
      flightShare: economy.flightFrameShare,
      neutralBackWalkShare: ratio(movement.neutralBackWalkFrames, movement.neutralFrames),
      standoffShare: ratio(movement.standoffFrames, movement.neutralFrames),
      farBack: bulletDefense.farBack,
      farBackEligible: bulletDefense.eligibleFarFrames,
      farBackShare: bulletDefense.farBackRate,
    },
    okizeme: {
      knockdown: outcomes(oki.map((row) => row.knockdown)),
      wakeup: outcomes(oki.flatMap((row) => (row.wakeup ? [row.wakeup] : []))),
      combined: outcomes(oki),
    },
    economy,
  };
}

export function checkForensicReference(now, old) {
  assert.deepEqual(
    [
      now.crush22B.count,
      now.crush22B.converted,
      now.crush22B.highJumpJ2aTwoC,
      now.crush22B.freshDirectTwoC,
    ],
    [
      old.crush22B.total,
      old.crush22B.converted,
      old.crush22B.highJumpJ2aTwoC,
      old.crush22B.directTwoC,
    ],
    '22B',
  );
  assert.deepEqual(now.remilia.archiveDefinition, old.remilia, 'Remilia');
  assert.deepEqual(now.clones, old.clones, 'clones');
  assert.deepEqual(now.economy, old.economy, 'spirit economy');
  assert.deepEqual(
    [now.air.guardedJ6A, now.air.j6cLinks, now.air.gapless, now.air.gapped, now.air.unconnected],
    [old.air.guardedJ6A, old.air.starts, old.air.gapless, old.air.gaps, old.air.unconnected],
    'air pressure',
  );
  for (const id of [603, 604]) {
    const m = now.spells[id],
      p = old.spells[id];
    assert.deepEqual(
      [m.casts, m.hitOrCrush, m.chipOnly, m.whiff, m.emptyBlock],
      [p.casts, p.hitOrCrush, p.chipOnly, p.whiffs, p.blockedNoChip],
      'spell ' + id,
    );
  }
  for (const key of ['236B', '236C']) {
    const { standaloneOrUnresolved, ...base } = now.specials[key];
    assert.deepEqual(
      { ...base, unresolvedOrStandalone: standaloneOrUnresolved },
      old.shots[key],
      key,
    );
  }
}

async function loadBenchmarks(prior) {
  const result = {};
  for (const kind of heldKinds) {
    const current = await read(work + 'held-' + kind + '.json');
    const previous = prior.benchmarks[kind];
    for (const key of [
      'snapshots',
      'heldSets',
      'heldReplays',
      'seed',
      'horizon',
      'version',
      'protocol',
    ]) {
      assert.deepEqual(current[key], previous[key], kind + '.' + key);
    }
    const v43 = previous.models[1];
    assert.equal(v43.sha256, prior.checkpoints['v43-final'].sha256);
    const [v44, best, final] = current.models;
    assert.equal(v44.sha256, prior.checkpoints.final.sha256);
    if (kind === 'pressure') {
      for (const row of current.models) {
        const trials = row.runs
          .filter((r) => ['mid', 'corner'].includes(current.snapshots[r.sample].kind))
          .flatMap((r) => r.trials);
        assert.equal(trials.length, 160);
        Object.assign(row.pressure, {
          charged3A: sum(trials, (r) => r.audit.charged[304]),
          starts3A: sum(trials, (r) => r.audit.normals[304]),
          nakedCharged3A: add(trials, 'nakedCharged3A'),
        });
      }
    }
    const field = kind === 'pressure' ? 'pressure' : 'summary';
    assert.deepEqual(v44[field], previous.models[3][field], kind + ' U480 replay parity');
    assert.deepEqual(v44.runs, previous.models[3].runs, kind + ' U480 trial parity');
    result[kind] = {
      ...current,
      models: Object.fromEntries(ids.map((id, i) => [id, [v43, v44, best, final][i]])),
    };
  }
  return result;
}

export async function verifyHoldout(prior) {
  const { protectedReplayIndex } = await import('./pressure/grpo-snapshot-pool.mjs');
  const { readSplit, highRoot } = await import('./combo/split.mjs');
  const [split, index, training, selected, command] = await Promise.all([
    readSplit(),
    protectedReplayIndex(),
    read(out + 'summary.json'),
    read(out + 'selection-audit.json'),
    read(out + 'command.json'),
  ]);
  const clean = (checks) => {
    for (const key of ['pressure', 'combo'])
      assert.deepEqual(checks[key], { set: 0, replayId: 0, sha256: 0 });
    return Object.fromEntries(['pressure', 'combo'].map((key) => [key, checks[key]]));
  };
  const pins = [];
  for (const { id, set, file, sha256 } of split.benchmark) {
    assert.equal(await hash(resolve(highRoot, file)), sha256, id);
    pins.push({ id, set, sha256 });
  }
  assert.deepEqual(pins, prior.trainingHoldout.pins);
  const simAudit = await read(root + 'specialist-train-snapshots-v4-3-top10-audit.json');
  const simulationHashes = new Map(
    simAudit.simulations.map((row) => ['v4-3-remilia-seed-' + row.seed, row.sha256]),
  );
  const digests = new Map();
  async function verifyRows(rows) {
    const verified = [];
    for (const row of rows) {
      if (simulationHashes.has(row.replay)) {
        assert.equal(row.replay, String(row.set));
        assert.equal(row.sha256, simulationHashes.get(row.replay));
        verified.push(row);
      } else {
        if (!digests.has(row.replay))
          digests.set(
            row.replay,
            await index.read(row.replay).then(({ row, digest }) => ({ row, digest })),
          );
        const { row: source, digest } = digests.get(row.replay);
        assert.equal(String(source.set), String(row.set), row.replay);
        if (row.sha256 !== undefined) assert.equal(digest, row.sha256, row.replay);
        verified.push({ ...row, sha256: digest });
      }
    }
    return clean(index.verify(verified));
  }
  const dataPath = 'output/ml-data/youmu-high2300-allchar-macro-v5/meta.json';
  const demoDir = root + 'cleista-demos-v5/youmu/';
  const routesPath = demoDir + 'routes.json';
  const [manifest, data, demo, routes] = await Promise.all([
    read(selected.path),
    read(dataPath),
    read(demoDir + 'meta.json'),
    read(routesPath),
  ]);
  assert.deepEqual(
    await Promise.all([
      hash(dataPath),
      hash(demoDir + 'meta.json'),
      hash(routesPath),
      hash(selected.path),
    ]),
    [
      training.inputs.dataMetaSha256,
      training.inputs.demoMetaSha256,
      training.inputs.demos.routesSha256,
      selected.sha256,
    ],
  );
  assert.ok(
    [manifest, data, demo, training.inputs, training.inputs.demos].every(
      (row) => row.heldOutOverlap === 0,
    ),
  );
  assert.equal(data.selectionManifestSha256, selected.sha256);
  assert.equal(data.totalReplays, manifest.replays.length);
  assert.deepEqual(new Set(data.replayIds), new Set(manifest.replays.map((row) => row.id)));
  assert.deepEqual(new Set(demo.replayIds), new Set(routes.routes.map((row) => row.replayId)));
  const bc = await verifyRows(manifest.replays.map((row) => ({ ...row, replay: row.id })));
  const demos = await verifyRows(
    routes.routes.map((row) => ({ replay: row.replayId, set: row.group, sha256: row.sha256 })),
  );
  const pools = {};
  for (const [key, row] of Object.entries(training.pools)) {
    assert.equal(await hash(row.path), row.sha256, row.path);
    const { snapshots } = await read(row.path);
    assert.equal(snapshots.length, row.snapshots);
    assert.deepEqual(clean(row), await verifyRows(snapshots));
    pools[key] = {
      path: row.path,
      sha256: row.sha256,
      snapshots: row.snapshots,
      overlap: clean(row),
    };
  }
  for (const row of Object.values(prior.trainingHoldout.poolChecks)) {
    assert.equal(await hash(row.path), row.sha256, row.path);
    clean(row.checks);
  }
  const inherited = prior.trainingHoldout.inherited;
  for (const row of Object.values({ ...inherited.pools, ...inherited.bcData })) {
    assert.deepEqual(row.overlap, { sets: 0, replayIds: 0, sha256: 0 });
  }
  assert.ok(
    prior.benchmarks['tech-catch'].snapshots.every((row) => split.ids.has(row.replay)),
    'Tech provenance',
  );
  return {
    heldSets: split.sets.size,
    heldReplays: pins.length,
    pins,
    bc: { replays: data.totalReplays, overlap: bc },
    demos: { routes: routes.routes.length, overlap: demos },
    pools,
    verifiedTrainingReplayPayloads: digests.size,
    inheritedV44: prior.trainingHoldout.poolChecks,
    inheritedV43: inherited,
    opponentTrainingExposure: command.rivals,
  };
}

function paired(rows, lhs, rhs, suites) {
  const totals = { bothWin: 0, onlyLeft: 0, onlyRight: 0, bothLose: 0 };
  for (const suite of suites) {
    for (const [key, first] of Object.entries(rows[lhs][suite])) {
      const second = rows[rhs][suite][key];
      assert.deepEqual(
        first.matches.map((row) => row.seed),
        second.matches.map((row) => row.seed),
        suite + '/' + key,
      );
      for (const [index, row] of first.matches.entries()) {
        const b = second.matches[index].win;
        totals[row.win ? (b ? 'bothWin' : 'onlyLeft') : b ? 'onlyRight' : 'bothLose']++;
      }
    }
  }
  return { ...totals, delta: totals.onlyLeft - totals.onlyRight };
}

async function build() {
  const [prior, plan, integrity] = await Promise.all([
    read(archive),
    read(work + 'plan.json'),
    read(work + 'integrity.json'),
  ]);
  assert.equal(await hash(archive), plan.sourceSha256);
  assert.deepEqual(integrity.changed, []);
  const trainingHoldout = await verifyHoldout(prior);
  const benchmarks = await loadBenchmarks(prior);
  for (const kind of heldKinds) {
    for (const id of ids)
      assert.equal(benchmarks[kind].models[id].sha256, plan.checkpoints[id].sha256);
  }
  const grouped = Object.fromEntries(ids.map((id) => [id, {}]));
  for (const job of plan.jobs) {
    const batch = await loadCombat(job, prior);
    const suite = (grouped[job.id][job.suite] ??= {});
    const row = (suite[job.key] ??= {
      matches: [],
      audit: [],
      source: job.opponent,
      sha256: job.opponentSha256,
    });
    row.matches.push(...batch.matchResults);
    if (forensicSuites.includes(job.suite) && analyzed.includes(job.id)) {
      const audited = await read(auditPath(job));
      assert.deepEqual(audited.job, job);
      assert.ok(
        audited.matches.every((r) => r.revision === revision),
        keyFor(job),
      );
      assert.deepEqual(
        audited.matches.map((r) => r.seed),
        batch.matchResults.map((r) => r.seed),
        keyFor(job),
      );
      row.audit.push(...audited.matches);
    }
  }
  const combat = {},
    forensics = {};
  for (const [id, suites] of Object.entries(grouped)) {
    suites['standard-06'] = { ...suites.standard, ...suites['standard-06'] };
    const { 'iku-boss': legacyBoss, ...others } = suites.v2;
    assert.equal(legacyBoss.matches.length, 10);
    suites['v2-requested'] = { ...others, ...suites['v2-requested'] };
    combat[id] = {};
    for (const [key, rivals] of Object.entries(suites)) {
      const cells = Object.values(rivals);
      const matches = cells.flatMap((row) => row.matches);
      assert.equal(matches.length, key === 'direct' ? 10 : totals[key], id + '/' + key);
      combat[id][key] = {
        total: bo3(matches),
        byOpponent: Object.fromEntries(
          Object.entries(rivals).map(([name, r]) => [
            name,
            {
              ...bo3(r.matches),
              opponent: r.source,
              sha256: r.sha256,
              seeds: r.matches.map((m) => m.seed),
              matchScores: r.matches.map((m) => m.rounds.at(-1).score),
            },
          ]),
        ),
      };
      if (forensicSuites.includes(key) && analyzed.includes(id)) {
        const rows = cells.flatMap((row) => row.audit);
        assert.equal(rows.length, matches.length);
        const target = (forensics[id] ??= {});
        target[key] = {
          total: forensic(rows, matches),
          byOpponent: Object.fromEntries(
            Object.entries(rivals).map(([name, r]) => [name, forensic(r.audit, r.matches)]),
          ),
        };
      }
    }
    if (analyzed.includes(id)) {
      const rivals = ['v2', 'v3', 'v31'].flatMap((suite) => Object.values(suites[suite]));
      forensics[id].pooled = forensic(
        rivals.flatMap((row) => row.audit),
        rivals.flatMap((row) => row.matches),
      );
    }
  }
  for (const [id, old] of [
    ['v43-final', 'v43-final'],
    ['v44-final', 'final'],
  ]) {
    for (const key of ['standard', 'standard-06', 'original', 'v2', 'v3']) {
      assert.equal(combat[id][key].total.wins, prior.combat[old][key].total.wins, id + '/' + key);
    }
  }
  for (const key of ['v2', 'v3'])
    checkForensicReference(
      forensics['v44-final'][key].total,
      prior.pooledForensics.final[key].total,
    );
  const comparison = {};
  for (const [lhs, rhs] of [
    ['v5-best', 'v44-final'],
    ['v5-final', 'v44-final'],
    ['v5-final', 'v5-best'],
  ]) {
    comparison[lhs + '/' + rhs] = Object.fromEntries(
      [
        ...Object.keys(totals).map((key) => [key, [key]]),
        ['v2-v3', ['v2', 'v3']],
        ['rival160', ['v2', 'v3', 'v31']],
      ].map(([key, suites]) => [key, paired(grouped, lhs, rhs, suites)]),
    );
  }
  return {
    checkpoints: plan.checkpoints,
    integrity,
    trainingHoldout,
    benchmarks,
    combat,
    forensics,
    paired: comparison,
    reference: { path: archive, sha256: plan.sourceSha256 },
    jobCount: plan.jobs.length,
  };
}

const summaryTable = (r) =>
  table(
    ['Suite', ...ids.map((id) => names[id])],
    [
      ...Object.entries(titles).map(([key, title]) => [
        title,
        ...ids.map((id) => score(r.combat[id][key].total)),
      ]),
      [
        'V2 + V3 · archived rival pool',
        ...ids.map((id) => frac(r.combat[id].v2.total.wins + r.combat[id].v3.total.wins, 110)),
      ],
      [
        'V2 + V3 + V3.1 · archived rival pool',
        ...ids.map((id) =>
          frac(
            sum(['v2', 'v3', 'v31'], (key) => r.combat[id][key].total.wins),
            160,
          ),
        ),
      ],
    ],
  );

function bossRounds(combat, suite, key) {
  const counts = combat[suite].byOpponent[key];
  return frac(counts.roundsWon, counts.roundsWon + counts.roundsLost);
}

export function renderForensics(title, selected, modelIds = analyzed, modelNames = names) {
  const show = (name, f) => [name, ...modelIds.map((id) => f(selected(id)))];
  const charge = (r, id) => {
    const m = r.charge[id];
    return list(m.attempts, m.uncoveredWhiffs, m.instantCrushes, m.ordinaryCrushes);
  };
  const spell = (r, id) => {
    const s = r.spells[id];
    return list(s.casts, s.trueHits, s.crushOnly, s.chipOnly, s.whiff, s.emptyBlock);
  };
  const clone = (r, id) => {
    const c = r.clones[id];
    return list(c.casts, c.netDamage);
  };
  const special = (r, key) => {
    const s = r.specials[key];
    return list(s.cast, s.gapless, s.gapped, s.standaloneOrUnresolved);
  };
  const oki = (r, key) => {
    const x = r.okizeme[key];
    return list(x.hits, x.guardContacts, frac(x.convertedWindows, x.opportunities));
  };
  return [
    '### ' + title,
    '',
    table(
      ['Metric', ...modelIds.map((id) => modelNames[id])],
      [
        show('22B guard-crush conversions', (r) => frac(r.crush22B.converted, r.crush22B.count)),
        show('22B HJC j.2A → 2C / fresh direct 2C / mean converted damage', (r) =>
          list(
            r.crush22B.highJumpJ2aTwoC,
            r.crush22B.freshDirectTwoC,
            decimal(r.crush22B.meanDamage),
          ),
        ),
        show('Remilia clean block → 564 punished', (r) =>
          frac(
            r.remilia.archiveDefinition.punishedRebounds,
            r.remilia.archiveDefinition.blockedRebounds,
          ),
        ),
        show('Remilia 560 seq 5 / 564 punished opportunities', (r) =>
          list(
            frac(r.remilia.landing560.punished, r.remilia.landing560.opportunities),
            frac(r.remilia.rebound564.punished, r.remilia.rebound564.opportunities),
          ),
        ),
        show('Remilia 560/564 damaging hits / recovery moves', (r) =>
          frac(r.remilia.anyRecovery.hits, r.remilia.anyRecovery.opportunities),
        ),
        show('Charged 3[A] attempts / uncovered whiffs / instant / spirit-drain crushes', (r) =>
          charge(r, 304),
        ),
        show('Charged 6[A] attempts / uncovered whiffs / instant / spirit-drain crushes', (r) =>
          charge(r, 302),
        ),
        show('All guard crushes · charged instant / spirit drain / other instant', (r) =>
          list(r.guardCrush.instantCharged, r.guardCrush.spiritDrain, r.guardCrush.otherInstant),
        ),
        show('Limit ≥ 100 spirit spends / all non-spell spends / wasted spirit', (r) =>
          list(
            r.spiritSpends.limit100Count,
            r.spiritSpends.allCount,
            r.spiritSpends.limit100Spirit,
          ),
        ),
        show('603 casts / hit / crush only / chip only / whiff / empty block', (r) =>
          spell(r, 603),
        ),
        show('604 casts / hit / crush only / chip only / whiff / empty block', (r) =>
          spell(r, 604),
        ),
        show('602 clone casts / net HP swing', (r) => clone(r, 602)),
        show('605 clone casts / net HP swing', (r) => clone(r, 605)),
        show('236B casts / gapless / gapped / other', (r) => special(r, '236B')),
        show('236C casts / gapless / gapped / other', (r) => special(r, '236C')),
        show('Guarded j.6A / j.6C links / gapless / gapped / no contact', (r) =>
          list(r.air.guardedJ6A, r.air.j6cLinks, r.air.gapless, r.air.gapped, r.air.unconnected),
        ),
        show('Flight / neutral back-walk / neutral standoff', (r) =>
          list(
            pct(r.movement.flightShare),
            pct(r.movement.neutralBackWalkShare),
            pct(r.movement.standoffShare),
          ),
        ),
        show('V4_4 far back input share', (r) => pct(r.movement.farBackShare)),
        show('Okizeme · knockdown hits / guard contacts / converted windows', (r) =>
          oki(r, 'knockdown'),
        ),
        show('Okizeme · wakeup hits / guard contacts / converted windows', (r) => oki(r, 'wakeup')),
        show('Okizeme · combined hits / guard contacts / converted episodes', (r) =>
          oki(r, 'combined'),
        ),
      ],
    ),
    '',
  ];
}

function render(r) {
  const { combat, forensics, trainingHoldout, benchmarks, integrity, verdict } = r;
  const direct = table(
    ['P1', 'P2', 'BO3 wins', 'Round score'],
    analyzed.map((id) => {
      const row = combat[id].direct.total;
      return [
        names[id],
        names[id === 'v44-final' ? 'v43-final' : 'v44-final'],
        score(row),
        row.roundsWon + '–' + row.roundsLost,
      ];
    }),
  );
  const held = (title, kind, f) => [title, ...ids.map((id) => f(benchmarks[kind].models[id]))];
  const pairedRows = Object.entries(r.paired).map(([key, suites]) => [
    key
      .split('/')
      .map((id) => names[id])
      .join(' vs '),
    ...['v2', 'v3', 'v31', 'rival160'].map((suite) =>
      list(suites[suite].onlyLeft, suites[suite].onlyRight, suites[suite].delta),
    ),
  ]);
  const lines = [
    '# Youmu PPO Macro V5 · Phase 2 Step 8A',
    '',
    '## Delivery decision',
    '',
    ...verdict.paragraphs.flatMap((p) => [p, '']),
    '## BO3 strength',
    '',
    summaryTable(r),
    '',
    table(
      ['Boss Iku rounds won / played', ...ids.map((id) => names[id])],
      [
        ['Iku V1 final', ...ids.map((id) => bossRounds(combat[id], 'v2', 'iku-boss'))],
        [
          'Iku V2 final',
          ...ids.map((id) => bossRounds(combat[id], 'v2-requested', 'iku-v2-final')),
        ],
      ],
    ),
    '',
    '### Direct head-to-head',
    '',
    direct,
    '',
    '### Paired BO3 changes',
    '',
    'Each cell shows first-only wins, second-only wins, and net wins on the same opponent and seed. The pool combines archived V2, V3 and V3.1.',
    '',
    table(
      ['Pair', 'V2 Rival 60', 'V3 Specialist 50', 'V3.1 Human-Like 50', 'Pooled 160'],
      pairedRows,
    ),
    '',
    '## Held-out replay benchmarks',
    '',
    table(
      ['Metric', ...ids.map((id) => names[id])],
      [
        held('Pressure · mean spirit damage', 'pressure', (m) => decimal(m.pressure.spiritDamage)),
        held('Pressure · guard crush', 'pressure', (m) => pct(m.pressure.crush)),
        held('Pressure · hit', 'pressure', (m) => pct(m.pressure.hit)),
        held('Pressure · counter hit', 'pressure', (m) => pct(m.pressure.counter)),
        held(
          'Pressure · escape catch',
          'pressure',
          (m) =>
            frac(m.pressure.catches, m.pressure.activated) + ' (' + pct(m.pressure.catchRate) + ')',
        ),
        held('Pressure · stuffed', 'pressure', (m) => pct(m.pressure.stuffed)),
        held('Pressure · charged 3A / naked / all starts', 'pressure', (m) =>
          list(m.pressure.charged3A, m.pressure.nakedCharged3A, m.pressure.starts3A),
        ),
        held('Combo · Limit 100', 'combo', (m) => pct(m.summary.limitRate)),
        held('Combo · midscreen Limit 100', 'combo', (m) => pct(m.summary.mid.limitRate)),
        held('Combo · corner Limit 100', 'combo', (m) => pct(m.summary.corner.limitRate)),
        held('Combo · mean damage', 'combo', (m) => decimal(m.summary.damage)),
        held('Tech catch · hit', 'tech-catch', (m) =>
          frac(
            count(m.runs, (x) => x.hit),
            m.runs.length,
          ),
        ),
        held('Tech catch · clean punish', 'tech-catch', (m) =>
          frac(
            count(m.runs, (x) => x.hit && !x.gotHit),
            m.runs.length,
          ),
        ),
      ],
    ),
    '',
    '## Deep behavior forensics',
    '',
    ...behaviorFindings(forensics, verdict.candidate).flatMap((paragraph) => [paragraph, '']),
    'The observer reproduced consumed inputs, final score, fighting and flight frames, and opponent guard-crush counts. Dashes mark rates with zero opportunities. Counts pool the same number of BO3s per checkpoint. Fighting time and episode denominators vary with play.',
    '',
    '22B conversion requires damage during the crush response window. The HJC route requires an observed 22B high-jump cancel, an airborne j.2A opener and damage from a grounded 2C in the same combo. The archived Remilia measure uses clean blocked 22B into 564 and a hit within 45 frames of the block. The wider measure counts all reached 560 seq 5 and 564 recoveries, regardless of how they started.',
    '',
    'A charged attempt reached sequence 1. An uncovered whiff had no live, hittable Myon shot at entry and registered neither a damaging hit nor a block during the charged phase. The count includes contactless interruptions. Spirit-drain crushes depleted spirit on the causing block. A charged instant crush is a body block of 302 or 304 in sequence 1 without spirit drain. Limit waste counts each positive 400–599 spend while the opponent’s real Limit is at least 100 at the spend event.',
    '',
    '603 and 604 use attributed spell contacts. Clone net HP subtracts Youmu HP lost from opponent HP lost on frames with the active clone timer, including hitstop. The V4_4 guard-gap rule scores 236B and 236C, with standalone or unresolved casts in the last column. Air links require the next action after guarded j.6A to be 415 within 45 frames.',
    '',
    'Flight divides action 214 frames by all fighting frames. Neutral uses both fighters outside actions 50–199. Back-walk is action 5. Standoff requires horizontal distance above 400 and both fighters in actions 0–5. Both movement shares use neutral frames. The V4_4 input measure is back input among frames past 400 with no visible opposing projectile.',
    '',
    'Okizeme counts damaging hits and blocks including crushes in the 90 engine frames after knockdown onset and, separately, after recovery begins at 98 or 197–199. An episode converts with either contact. The pooled episode counts each contact once across both windows. Windows end at a new knockdown or round boundary.',
    '',
    ...renderForensics(
      'Pooled archived V2 + V3 + V3.1 · 160 BO3s per checkpoint',
      (id) => forensics[id].pooled,
    ),
    ...forensicSuites.flatMap((key) =>
      renderForensics(titles[key], (id) => forensics[id][key].total),
    ),
    '## Matchup breakdown',
    '',
  ];
  for (const [key, title] of Object.entries(titles)) {
    lines.push(
      '### ' + title,
      '',
      table(
        ['Opponent', ...ids.map((id) => names[id])],
        Object.keys(combat[ids[0]][key].byOpponent).map((k) => [
          labels[k] ?? k,
          ...ids.map((id) => score(combat[id][key].byOpponent[k])),
        ]),
      ),
      '',
    );
  }
  lines.push(
    '## Protocol and provenance',
    '',
    'Historical Standard uses action/button temperatures 0.6/1.0 on P1 and neural P2 0.5/0.8. The all-0.6 control reuses the seven Lua rows. Youmu V1 uses seeds 1–20. Other matchups use 1–10. Original, V2, V3, V3.1 and direct all use 0.6 for both sides’ action and button temperatures. Youmu plays P1. Decks, frame limits and matchup definitions are drawn from the V4_4 archive. U480’s V3.1 replay was checked against every archived Stage A2 final round score.',
    '',
    'The historical Standard 100 has no Iku God AI slot. The supplemental 10 use the historical God AI settings, the archived P1 deck and Iku’s God AI deck. The archived Boss Iku is V1 final. The requested V2 variant changes that slot to Iku V2 final and preserves the Iku V2 best and Remilia V2 final slots. The pooled forensic row uses the archived suite.',
    '',
    'Pressure uses 80 ordered pins and 160 main trials at seed 7 and 90 frames. Combo uses 30 corner and 30 midscreen pins at seed 7 and 200 frames. Tech uses 40 pins with three fixed responses and a 45-frame post-tech window inside 90 frames. The policies start cold and greedy. U480 reproduced every archived held-out trial and U360 uses its verified cache.',
    '',
    `Verified all ${trainingHoldout.heldSets} held-out sets and ${trainingHoldout.heldReplays} pinned replay payloads. The ${trainingHoldout.bc.replays} V5 BC replays, ${trainingHoldout.demos.routes} demo routes and four PPO pools had zero set, replay-ID and content-hash overlaps with the held-out data. V5 faced the Human-Like rivals, V3 specialist rivals, V2 Remilia and Iku V2 final during training. U480 and U360 were training anchors. BO3s against those checkpoints measure performance against known opponents under fixed evaluation seeds.`,
    '',
    `All ${integrity.checked} model-file SHA-256 hashes matched before and after. Windows reported Below Normal priority for the evaluation process, with up to ${integrity.maxWorkers} worker threads, all joined at exit.`,
    '',
  );
  return lines.join('\n');
}

function behaviorFindings(forensics, id) {
  const baseline = forensics['v44-final'].pooled;
  const candidate = forensics[id].pooled;
  const specialGapless = (r) =>
    ratio(r.specials['236B'].gapless, r.specials['236B'].gapless + r.specials['236B'].gapped);
  const oki = (r) => ratio(r.okizeme.combined.convertedWindows, r.okizeme.combined.opportunities);
  const waste = (r) => frac(r.spiritSpends.limit100Count, r.spiritSpends.allCount);
  const spells = (r) =>
    frac(
      sum(Object.values(r.spells), (s) => s.hitOrCrush),
      sum(Object.values(r.spells), (s) => s.casts),
    );
  return [
    `Across the pooled rival matches, ${names[id]} converted ${pct(oki(candidate))} of okizeme episodes versus ${pct(oki(baseline))} for U480. Its 236B was gapless on ${pct(specialGapless(candidate))} of resolved strings versus ${pct(specialGapless(baseline))}. Its j.6C gap rate on contact fell from ${pct(baseline.air.gapRate)} to ${pct(candidate.air.gapRate)}.`,
    `Limit 100 spends fell from ${waste(baseline)} to ${waste(candidate)}. Effective 603/604 casts were ${spells(candidate)} versus ${spells(baseline)} for U480. Live 22B → HJC j.2A → 2C counts were ${candidate.crush22B.highJumpJ2aTwoC} for ${names[id]} and ${baseline.crush22B.highJumpJ2aTwoC} for U480. The clean-block Remilia punish measure was ${frac(candidate.remilia.archiveDefinition.punishedRebounds, candidate.remilia.archiveDefinition.blockedRebounds)} versus ${frac(baseline.remilia.archiveDefinition.punishedRebounds, baseline.remilia.archiveDefinition.blockedRebounds)}.`,
  ];
}

function delivery(result) {
  const { combat, benchmarks, paired: changes } = result;
  const rivalry = (id) => combat[id].v2.total.wins + combat[id].v3.total.wins;
  const direct = (id) => combat[id].direct.total.wins;
  const pick = ['v5-best', 'v5-final'].sort(
    (a, b) =>
      rivalry(b) - rivalry(a) ||
      direct(b) - direct(a) ||
      combat[b].standard.total.wins - combat[a].standard.total.wins,
  )[0];
  const delta = changes[pick + '/v44-final'].rival160.delta;
  const passes = rivalry(pick) >= rivalry('v44-final') && direct(pick) >= 5;
  const shift = changes['v5-final/v5-best'];
  const signed = (n) => (n > 0 ? '+' : '') + n;
  const paragraph = `${names[pick]} ranks first among the two V5 checkpoints by the archived V2 + V3 win criterion, with head-to-head and Standard 100 as tiebreakers. It won ${rivalry(pick)}/110 against U480’s ${rivalry('v44-final')}/110. Its net change across the three rival suites was ${delta >= 0 ? '+' : ''}${delta} wins on 160 paired matches. U210 won ${direct('v5-best')}/10 directly against U480 and U240 won ${direct('v5-final')}/10.`;
  const decision = passes
    ? `Deliver ${names[pick]} for strength. It met U480’s archived rival total and won at least half of the direct series.`
    : 'Keep U480 for strength-first delivery.';
  const baseline = 'v44-final';
  const pressure = (id) => benchmarks.pressure.models[id].pressure;
  const combo = (id) => benchmarks.combo.models[id].summary;
  const tech = (id) => count(benchmarks['tech-catch'].models[id].runs, (row) => row.hit);
  const capability = `On held-out replays, ${names[pick]} had ${decimal(pressure(pick).spiritDamage)} mean spirit damage versus ${decimal(pressure(baseline).spiritDamage)} for U480. Its Limit 100 rate was ${pct(combo(pick).limitRate)} versus ${pct(combo(baseline).limitRate)}, and it landed ${tech(pick)}/120 tech catches versus ${tech(baseline)}/120.`;
  const v2 = (id, key) => score(combat[id].v2.byOpponent[key]);
  const matchups = `Against V2 Remilia and V2 Yuyuko, ${names[pick]} went ${v2(pick, 'remilia-v2')} and ${v2(pick, 'yuyuko-v2')}. U480 went ${v2(baseline, 'remilia-v2')} and ${v2(baseline, 'yuyuko-v2')}.`;
  return {
    candidate: pick,
    delivery: passes ? pick : 'v44-final',
    paragraphs: [
      decision,
      paragraph,
      matchups,
      capability,
      `From U210 to U240, the paired rival change was ${signed(shift.rival160.delta)} BO3 wins across V2, V3 and V3.1. It was ${signed(shift.original.delta)} in Original Rival, ${signed(shift.v2.delta)} in V2, ${signed(shift.v3.delta)} in V3 and ${signed(shift.v31.delta)} in V3.1. Standard 100 changed by ${signed(shift.standard.delta)}. Treat a U241–U360 continuation as an experiment. The checkpoint trend gives little basis for expecting more updates alone to close the gap.`,
    ],
  };
}

export async function report() {
  const result = await build();
  result.verdict = delivery(result);
  await save(out + 'eval-summary.json', result);
  const path = root + 'ppo-macro-v5-report.md';
  await writeFile(path + '.partial', render(result));
  await rename(path + '.partial', path);
  console.log(path, out + 'eval-summary.json');
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (process.argv[2] === 'holdout')
    console.log(JSON.stringify(await verifyHoldout(await read(archive))));
  else await report();
}
