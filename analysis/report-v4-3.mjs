// V4.3 历史评测报告入口。
// 读取已核验的专项结果与取证数据，生成结构化报告和 Markdown。
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { counters } from './forensic-v4-2.mjs';
import { currentAudit } from './forensic-v4-3.mjs';
import { summarize as summarizeNeutral } from './neutral/eval-neutral-benchmark.mjs';
import { spiritSummary } from '../ml/spirit-economy.mjs';
import { MACRO_NAMES } from '../ml/macro-vocabulary.mjs';
import {
  batch,
  cases,
  common,
  hash,
  json,
  legacy,
  matches,
  models,
  original,
  pressureControls,
  prior,
  read,
  v2,
  work,
  write,
} from './run-v4-3-evaluation.mjs';
import { renderReport, renderNeutral } from './render-v4-3-report.mjs';

const root = 'output/analysis/';
export const labels = {
  best: 'V4_3 best U359',
  final: 'V4_3 final U360',
  v42: 'V4_2 final U240',
  'v41-best': 'V4_1 best',
  'v41-final': 'V4_1 final',
  allround1: 'Allround1 final',
  human: 'Human 2500',
};
const ids = ['best', 'final', 'v42'];
const sum = (rows, fn) => rows.reduce((n, row) => n + fn(row), 0);
export const ratio = (n, d) => (d ? n / d : null);
const readAudit = (file) => json(work + 'audit-' + file.split('/').at(-1));
const aggregate = (from, keys) => summarizeCombat(keys.flatMap((k) => from[k].matchResults));

function distribution(counts) {
  const sorted = Object.entries(counts)
    .filter(([, n]) => n > 0)
    .sort((a, b) => b[1] - a[1]);
  const total = sum(sorted, ([, n]) => n);
  return {
    total,
    entropy: total ? sum(sorted, ([, n]) => -(n / total) * Math.log2(n / total)) : null,
    topTwo: sorted.slice(0, 2),
    topTwoShare: ratio(
      sum(sorted.slice(0, 2), ([, n]) => n),
      total,
    ),
    counts,
  };
}

export function summarizeCombat(rows) {
  const attackChoices = Object.fromEntries(
    MACRO_NAMES.slice(28, 51).map((name, i) => [
      name,
      sum(rows, (r) => r.macroCounts[28 + i] ?? 0),
    ]),
  );
  attackChoices.ACTIVATE_TOP_CARD = sum(rows, (r) => r.attackCards);
  const neutral = summarizeNeutral(
    '',
    rows.map((row) => ({ sides: [0], counts: row.neutralCounts })),
  );
  const { frames, blocks, grazes } = neutral.projectile;
  return {
    matches: rows.length,
    wins: sum(rows, (r) => Number(r.win)),
    roundsWon: sum(rows, (r) => r.rounds.at(-1).score[0]),
    roundsLost: sum(rows, (r) => r.rounds.at(-1).score[1]),
    avgDmgDealt: ratio(
      sum(rows, (r) => r.dmgDealt),
      rows.length,
    ),
    avgDmgTaken: ratio(
      sum(rows, (r) => r.dmgTaken),
      rows.length,
    ),
    ...spiritSummary(rows),
    neutral,
    attackMacroDistribution: distribution(attackChoices),
    projectile: {
      frames,
      blocks,
      grazes,
      blocksPer10k: ratio(10000 * blocks, frames),
      grazesPer10k: ratio(10000 * grazes, frames),
      grazeToBlock: ratio(grazes, blocks),
    },
  };
}

export function summarizeForensics(rows) {
  assert.ok(rows.every(currentAudit));
  const sides = rows.flatMap((r) => r.sides),
    extra = rows.flatMap((r) => r.extension);
  assert.equal(sides.length, extra.length);
  const c = counters();
  for (const key of Object.keys(c)) c[key] = sum(sides, (r) => r.counts[key]);
  const attackCounts = {};
  for (const side of extra)
    for (const [id, n] of Object.entries(side.attackCounts))
      attackCounts[id] = (attackCounts[id] ?? 0) + n;
  const attacks = distribution(attackCounts);
  const crushes = extra.flatMap((r) => r.crushes),
    specials = extra.flatMap((r) => r.specials);
  const crushStats = (rows) => {
    const converted = rows.filter((r) => r.first),
      twoC = converted.filter((r) => r.route === 'direct_2c').length;
    const aerial = converted.filter((r) => r.route === 'j2a_2c');
    const damage = sum(converted, (r) => r.damage);
    return {
      count: rows.length,
      converted: converted.length,
      conversionRate: ratio(converted.length, rows.length),
      twoC,
      twoCRate: ratio(twoC, rows.length),
      twoCPerConversion: ratio(twoC, converted.length),
      j2aTwoC: aerial.length,
      meanJ2aTwoCDamage: ratio(
        sum(aerial, (r) => r.damage),
        aerial.length,
      ),
      damage,
      meanDamage: ratio(damage, converted.length),
      meanDamageAllCrushes: ratio(damage, rows.length),
    };
  };
  const specialStats = (id) => {
    const occurrences = specials.filter((r) => r.id === id);
    const cast = occurrences.length,
      gapless = occurrences.filter((r) => r.gapless).length;
    const cancels = occurrences.filter((r) => r.cancel).length,
      blocked = occurrences.filter((r) => r.blocked).length;
    const punished = occurrences.filter((r) => r.punished !== null).length,
      grazed = occurrences.filter((r) => r.grazed !== null).length;
    const either = occurrences.filter((r) => r.punished !== null || r.grazed !== null).length;
    const blockedPunished = occurrences.filter((r) => r.blockedPunish !== null).length;
    return {
      cast,
      cancels,
      gapless,
      gapped: occurrences.filter((r) => r.gapped).length,
      wrongBlockCandidates: occurrences.filter((r) => r.wrongCancel).length,
      other: cast - gapless,
      blocked,
      punished,
      punishedRate: ratio(punished, cast),
      grazed,
      grazedRate: ratio(grazed, cast),
      either,
      eitherRate: ratio(either, cast),
      blockedPunished,
      blockedPunishRate: ratio(blockedPunished, blocked),
    };
  };
  const rem = extra.flatMap((r) => r.remilia),
    clean = rem.filter((r) => r.clean);
  const rebounds = clean.filter((r) => r.rebound !== null),
    punishedRebounds = rebounds.filter((r) => r.punishFromBlock).length;
  const spellStats = (rows) => {
    const whiffs = rows.filter((r) => r.outcome === 'whiff'),
      hit = rows.filter((r) => r.outcome === 'hit');
    const blocks = rows.filter((r) => r.outcome === 'block');
    const unconfirmed = rows.filter((r) => r.after3A && !r.confirm);
    return {
      casts: rows.length,
      hits: hit.length,
      blockOnly: blocks.filter((r) => !r.crushed && !r.chip).length,
      chipOnly: blocks.filter((r) => !r.crushed && r.chip > 0).length,
      chipDamage: sum(rows, (r) => r.chip),
      crushOnly: blocks.filter((r) => r.crushed).length,
      legacyBlockOnly: blocks.length,
      pureWhiffs: whiffs.length,
      techWhiffs: whiffs.filter((r) => r.tech).length,
      techOrKnockdownWhiffs: whiffs.filter((r) => r.tech || r.airOrRecoveryTech || r.knockdown)
        .length,
      farWhiffs: whiffs.filter((r) => r.dx > 500).length,
      confirmedHits: hit.filter((r) => r.confirm).length,
      unconfirmed3ABlocks: unconfirmed.filter((r) => r.outcome === 'block').length,
      unconfirmed3AWhiffs: unconfirmed.filter((r) => r.outcome === 'whiff').length,
      whiffRate: ratio(whiffs.length, rows.length),
    };
  };
  const spells = extra.flatMap((r) => r.spells);
  const spellIds = [...new Set([603, 604, ...spells.map((r) => r.id)])].sort((a, b) => a - b);
  const clones = Object.fromEntries(
    [602, 605].map((id) => [
      id,
      Object.fromEntries(
        ['casts', 'activeFrames', 'damage', 'guardCrushes'].map((key) => [
          key,
          sum(extra, (r) => r.clones[id][key]),
        ]),
      ),
    ]),
  );
  const charged3A = Object.fromEntries(
    ['total', 'covered', 'uncovered'].map((key) => [key, sum(extra, (r) => r.charged3A[key])]),
  );
  charged3A.perBO3 = ratio(charged3A.total, rows.length);
  const airStrings = sum(extra, (r) => r.airStrings),
    farBack = sum(extra, (r) => r.farBack);
  return {
    sets: rows.length,
    perspectives: sides.length,
    counts: c,
    guardCrush: {
      all: crushStats(crushes),
      by22B: crushStats(crushes.filter((r) => r.id === 560)),
      other: crushStats(crushes.filter((r) => r.id !== 560)),
    },
    supers: { '236B': specialStats(510), '236C': specialStats(511) },
    attacks: {
      ...attacks,
      uses623C: specialStats(521),
      share623C: ratio(attackCounts[521] ?? 0, attacks.total),
    },
    remilia22B: {
      uses: rem.length,
      counterHits: sum(rem, (r) => r.counterHits),
      cleanBlocks: clean.length,
      blockedRebounds: rebounds.length,
      punishedRebounds,
      punishRate: ratio(punishedRebounds, rebounds.length),
      punishedFromReboundStart: rebounds.filter((r) => r.punish).length,
    },
    airPressure: {
      strings: c.strings,
      stringsPer10k: ratio(10000 * c.strings, c.fightingFrames),
      meanHits: ratio(c.stringHits, c.strings),
      spiritDrained: c.stringSpirit,
      meanSpirit: ratio(c.stringSpirit, c.strings),
      guardedJ6A: c.j6aGuards,
      followups: c.followups,
      gappedJ6C: c.gappedJ6C,
      gappedJ6CShare: ratio(c.gappedJ6C, c.followups),
      j6cContactGapRate: ratio(c.gappedJ6C, c.gappedJ6C + c.gaplessJ6C),
      gaplessJ6C: c.gaplessJ6C,
      unconnectedJ6C: c.unconnectedJ6C,
      airStrings,
      airStringsPer10k: ratio(10000 * airStrings, c.fightingFrames),
      airborneGuardStrings: sum(extra, (r) => r.airborneGuardStrings),
    },
    spellCards: {
      ...spellStats(spells),
      byId: Object.fromEntries(
        spellIds.map((id) => [id, spellStats(spells.filter((r) => r.id === id))]),
      ),
    },
    clones,
    charged3A,
    bulletDefense: {
      farBack,
      eligibleFarFrames: c.farNoBulletFrames,
      farBackRate: ratio(farBack, c.farNoBulletFrames),
      farBackAll: ratio(farBack, c.fightingFrames),
      legacyFarBackRate: ratio(c.farNoBulletBack, c.farNoBulletFrames),
      blocksPer10k: ratio(10000 * c.bulletBlocks, c.fightingFrames),
      grazesPer10k: ratio(10000 * c.bulletGrazes, c.fightingFrames),
      grazeToBlock: ratio(c.bulletGrazes, c.bulletBlocks),
    },
  };
}

export async function buildReport() {
  const sourceChecks = await json(work + 'holdout.json');
  for (const [file, sha] of Object.entries(sourceChecks.checksums))
    assert.equal(await hash(file), sha, file);
  const verification = await json('output/ml-models/youmu_ppo_macro_v4_3_verification.json');
  assert.deepEqual([verification.selectedUpdate, verification.finalUpdate], [359, 360]);
  const checkpoints = Object.fromEntries(
    await Promise.all(
      ids.map(async (id, i) => [
        id,
        { model: models[id], update: [359, 360, 240][i], sha256: await hash(models[id]) },
      ]),
    ),
  );
  const [p, c, t] = await Promise.all(
    ['pressure', 'combo', 'tech-catch'].map((k) => json(work + k + '-verified.json')),
  );
  const pressureRuns = (report, model) =>
    model.runs
      .filter((r) => ['mid', 'corner'].includes(report.snapshots[r.sample].kind))
      .flatMap((r) => r.trials);
  const benchmarks = {};
  for (const [i, id] of ['best', 'final'].entries()) {
    for (const report of [p, c, t]) assert.equal(report.models[i].sha256, checkpoints[id].sha256);
    const trials = pressureRuns(p, p.models[i]);
    assert.deepEqual(
      [trials.length, c.models[i].summary.n, t.models[i].runs.length],
      [160, 60, 120],
    );
    benchmarks[id] = {
      pressure: {
        ...p.models[i].pressure,
        charged3A: sum(trials, (r) => r.audit.charged[304]),
        starts3A: sum(trials, (r) => r.audit.normals[304]),
        nakedCharged3A: sum(trials, (r) => r.nakedCharged3A),
      },
      combo: c.models[i].summary,
      tech: {
        ...t.models[i].summary,
        clean: t.models[i].runs.filter((r) => r.hit && !r.gotHit).length,
      },
    };
  }
  for (const [id, key] of [
    ['v42', 'final'],
    ['v41-best', 'v41-best'],
    ['v41-final', 'v41-final'],
    ['allround1', 'allround1'],
    ['human', 'human'],
  ])
    benchmarks[id] = prior.benchmarks[key];
  const controls = await json(work + 'pressure-controls-verified.json');
  assert.deepEqual(controls.snapshots, p.snapshots);
  for (const [i, [id, path]] of Object.entries(pressureControls).entries()) {
    assert.equal(controls.models[i].sha256, await hash(path));
    const trials = pressureRuns(controls, controls.models[i]),
      pressure = benchmarks[id].pressure;
    assert.equal(
      sum(trials, (r) => r.audit.normals[304]),
      pressure.starts3A,
      id,
    );
    assert.equal(
      sum(trials, (r) => r.audit.charged[304]),
      pressure.charged3A,
      id,
    );
    benchmarks[id] = {
      ...benchmarks[id],
      pressure: { ...pressure, nakedCharged3A: sum(trials, (r) => r.nakedCharged3A) },
    };
  }

  const combat = Object.fromEntries(
    ids.map((id) => [id, { standard: {}, standard06: {}, rivals: {}, v2: {}, direct: {} }]),
  );
  const configurations = await cases();
  for (const row of configurations) {
    const group = {
      standard: 'standard',
      'standard-06': 'standard06',
      legacy: 'rivals',
      v2: 'v2',
      direct: 'direct',
    }[row.suite];
    const sources = matches(row).map((seed) => batch(row, seed));
    const chunks = await Promise.all(sources.map(json));
    const fields = [
      'mode',
      'model',
      'opponent',
      'p1Char',
      'oppChar',
      'difficulty',
      'deckMode',
      'decks',
      'temp',
      'btnTemp',
      'oppTemp',
      'oppBtnTemp',
      'maxFramesPerRound',
      'matchFrameLimit',
      'featureVersion',
      'macroSchema',
      'myonDeliveryGate',
    ];
    const config = (chunk) => Object.fromEntries(fields.map((key) => [key, chunk[key]]));
    const protocol = config(chunks[0]);
    for (const chunk of chunks) assert.deepEqual(config(chunk), protocol, row.key);
    for (const key of [
      'model',
      'opponent',
      'difficulty',
      'deckMode',
      'decks',
      'temp',
      'btnTemp',
      'oppTemp',
      'oppBtnTemp',
      'maxFramesPerRound',
      'matchFrameLimit',
    ])
      assert.deepEqual(protocol[key], row[key], row.key + '/' + key);
    assert.equal(protocol.p1Char, 5);
    if (row.oppChar !== undefined) assert.equal(protocol.oppChar, row.oppChar);
    assert.deepEqual(
      protocol.decks.map((d) => d.length),
      [20, 20],
      row.key,
    );
    const matchResults = chunks.flatMap((chunk) =>
      chunk.matchResults.map(({ inputPairs, ...result }) => result),
    );
    assert.deepEqual(
      matchResults.map((r) => r.seed),
      Array.from({ length: row.matches }, (_, i) => i + 1),
      row.key,
    );
    assert.ok(
      matchResults.every(
        (r) =>
          r.stop === 'match-complete' &&
          Math.max(...r.rounds.at(-1).score) === 2 &&
          r.win === (r.rounds.at(-1).score[0] === 2) &&
          r.neutralCounts.projectile.frames === r.fightingFrames,
      ),
      row.key,
    );
    combat[row.id][group][row.key] = {
      ...protocol,
      ...summarizeCombat(matchResults),
      sources,
      matchResults,
    };
  }
  for (const id of ids) {
    const r = combat[id];
    r.v2Total = aggregate(r.v2, Object.keys(v2));
    assert.equal(r.v2Total.matches, 60);
    r.rivals['iku-final'] = r.v2['iku-boss'];
    if (id === 'v42') {
      Object.assign(r, {
        standard: prior.combat.final.standard,
        standardTotal: prior.combat.final.standardTotal,
        common: prior.combat.final.common,
        originalRivals: prior.combat.final.originalRivals,
        rivals: { ...prior.combat.final.rivals, 'iku-final': r.v2['iku-boss'] },
      });
    } else {
      for (const [key, matchup] of Object.entries(r.standard))
        if (matchup.difficulty !== null) {
          r.standard06[key] = { ...matchup, equivalentTemperature: true };
        }
      r.standardTotal = aggregate(r.standard, Object.keys(r.standard));
      r.standardTotal06 = aggregate(r.standard06, Object.keys(r.standard06));
      r.common = aggregate(r.standard, common);
      r.common06 = aggregate(r.standard06, common);
      r.originalRivals = aggregate(r.rivals, original);
    }
    assert.deepEqual(
      [r.standardTotal.matches, r.common.matches, r.originalRivals.matches],
      [100, 90, 40],
    );
  }

  const human = await Promise.all(
    Array.from({ length: 40 }, (_, i) => json(work + 'audit-human-' + i + '.json')),
  );
  const forensic = { human: { pooled: summarizeForensics(human) } };
  for (const [key, char] of [
    ['sakuya-final', 2],
    ['remilia-final', 6],
    ['yuyuko-best', 7],
    ['iku-final', 13],
  ]) {
    const subset = human.filter((r) => r.ids.includes(char));
    if (subset.length) forensic.human[key] = summarizeForensics(subset);
  }
  assert.deepEqual(forensic.human.pooled.counts, prior.forensic.human.pooled.counts);
  for (const id of ids) {
    const r = combat[id],
      group = (forensic[id] = { v2: {}, legacy: {} });
    const readRows = async (matchup) => {
      const rows = (await Promise.all(matchup.sources.map(readAudit))).flat();
      assert.deepEqual(
        rows.map((r) => r.seed),
        matchup.matchResults.map((r) => r.seed),
        matchup.opponent,
      );
      return rows;
    };
    const v2Rows = [];
    for (const key of Object.keys(v2)) {
      const rows = await readRows(r.v2[key]);
      group.v2[key] = summarizeForensics(rows);
      v2Rows.push(...rows);
    }
    group.v2.pooled = summarizeForensics(v2Rows);
    const legacyRows = [];
    for (const key of legacy) {
      const source = id === 'v42' ? prior.combat.final.rivals[key] : r.rivals[key];
      const rows = await readRows(source);
      group.legacy[key] = summarizeForensics(rows);
      if (id === 'v42')
        assert.deepEqual(group.legacy[key].counts, prior.forensic.final[key].counts, key);
      legacyRows.push(...rows);
    }
    group.legacy.pooled = summarizeForensics(legacyRows);
  }
  const legacyCrush = forensic.v42.legacy.pooled.guardCrush.by22B;
  assert.deepEqual(
    [legacyCrush.count, legacyCrush.converted, legacyCrush.twoC, legacyCrush.damage],
    [27, 16, 0, 12890],
  );
  const legacyRemilia = forensic.v42.legacy['remilia-final'].remilia22B;
  assert.deepEqual(
    [legacyRemilia.blockedRebounds, legacyRemilia.punishedRebounds, legacyRemilia.counterHits],
    [65, 0, 37],
  );
  const comparison = await read('ppo-macro-v4-1-report');
  const comparisonCombat = {
    'v41-best': comparison.combat.best,
    'v41-final': comparison.combat.final,
    allround1: comparison.combat.allround1,
  };
  const humanNeutral = (await read('neutral-benchmark-v4-2')).groups.find(
    (row) => row.label === 'Human 2500',
  );
  const historical = {
    v42Crush22B: { converted: 16, count: 27, twoC: 0, meanDamage: 805.6 },
    human2300PlusCrush22B: { converted: 5, count: 5, twoC: 3, meanDamage: 1480.8 },
    v42RemiliaRebound: { punished: 0, denominator: 65, counterHits: 37 },
    v42Iku: {
      promptTopTwoMacroShare: 0.973,
      bPer1k: 0,
      archivedBossTopTwoMacroShare: sum(
        prior.combat.final.rivals['iku-final'].top5AttackMacros.slice(0, 2),
        (r) => r.percent / 100,
      ),
      archivedBCTopTwoMacroShare: sum(
        prior.combat.final.rivals['iku-bc'].top5AttackMacros.slice(0, 2),
        (r) => r.percent / 100,
      ),
    },
    source: 'Prompt-supplied historical figures. Recomputed V1 scores use the report observer.',
  };
  const rank = (id) => [
    combat[id].v2Total.wins,
    combat[id].standardTotal06.wins + combat[id].originalRivals.wins,
    combat[id].direct.v42.wins,
    benchmarks[id].combo.limitRate,
    benchmarks[id].tech.clean,
  ];
  const scores = { best: rank('best'), final: rank('final') };
  const criteria = [
    'V2 Rival 60 wins',
    'Standard 100 (0.6) plus Original Rival 40 wins',
    'head-to-head wins against U240',
    'held-out combo Limit 100 rate',
    'clean tech punishes',
  ];
  const index = scores.best.findIndex((n, i) => n !== scores.final[i]);
  const selected =
    index === -1
      ? combat.best.direct.final.wins > 5
        ? 'best'
        : 'final'
      : scores.best[index] > scores.final[index]
        ? 'best'
        : 'final';
  const selection = {
    checkpoint: selected,
    criteria,
    scores,
    decisiveMetric: criteria[index] ?? 'direct U359 vs U360, with U360 on a tie',
  };
  const benchmarkSources = Object.fromEntries(
    [
      ['pressure', p],
      ['combo', c],
      ['tech-catch', t],
    ].map(([id, b]) => [
      id,
      {
        source: work + id + '-verified.json',
        protocol: b.protocol,
        seed: b.seed ?? 7,
        horizon: b.horizon ?? 90,
        ...(id === 'tech-catch' ? { responseSeed: 'anchor frame plus 7', outcomeWindow: 45 } : {}),
        snapshots: b.snapshots,
      },
    ]),
  );
  const battleProtocol = {
    mode: 'BO3',
    youmuSide: 0,
    stageId: 14,
    musicId: 43,
    newSets: sum(configurations, (r) => r.matches),
  };
  const report = {
    checkpoints,
    selection,
    holdout: sourceChecks,
    benchmarks,
    benchmarkSources,
    battleProtocol,
    combat,
    comparisonCombat,
    forensic,
    historical,
    humanNeutral,
    humanEconomy: prior.humanEconomy,
    archivedForensic: { v41: prior.forensic['v41-final'], allround1: prior.forensic.allround1 },
    references: [
      'ppo-macro-v4-2-report.md',
      'ppo-macro-v4-2-report.json',
      'neutral-benchmark-v4-2.md',
      'pressure-benchmark-baseline.json',
      'generic-macro-rivals-v2-coevolution-report.md',
    ],
  };
  const priorNeutral = await readFile(root + 'neutral-benchmark-v4-2.md', 'utf8');
  await writeFile(root + 'neutral-benchmark-v4-3.md', renderNeutral(report, priorNeutral, labels));
  await writeFile(root + 'ppo-macro-v4-3-report.md', renderReport(report, labels));
  await write(root + 'ppo-macro-v4-3-report.json', report);
  console.log('Report complete', selection);
  return report;
}

if (process.argv[1] && resolve(process.argv[1]) === resolve('analysis/report-v4-3.mjs'))
  await buildReport();
