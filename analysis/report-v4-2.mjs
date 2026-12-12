// V4.2 历史评测报告入口。
// 合并按批次保存的对局、行为审计和高手录像统计。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { access, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { promisify } from 'node:util';
import {
  summarize as neutralSummary,
  writeNeutralReport,
} from './neutral/eval-neutral-benchmark.mjs';
import { counters } from './forensic-v4-2.mjs';
import { spiritSummary } from '../ml/spirit-economy.mjs';
import { MACRO_NAMES } from '../ml/macro-vocabulary.mjs';
import { attackConcentration } from '../ml/eval-bot.mjs';
import { parseReplayBinary } from '../ml/replay-io.mjs';
import { renderV42Report } from './render-v4-2-report.mjs';

const root = 'output/analysis/';
const batches = root + 'ppo-macro-v4-2-combat/';
const auditDir = root + 'ppo-macro-v4-2-forensics/';
const dashboard = batches + 'dashboard-bo3/';
const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
const read = (name) =>
  json((name === 'human-elo-tech-bands' ? 'benchmarks/baselines/' : root) + name + '.json');
const write = (file, value) => writeFile(file, JSON.stringify(value, null, 2) + '\n');
const digest = async (file) =>
  createHash('sha256')
    .update(await readFile(file))
    .digest('hex');
const sum = (rows, fn) => rows.reduce((total, row) => total + fn(row), 0);
const div = (n, d) => (d ? n / d : null);
const ids = ['best', 'final'];
const model = Object.fromEntries(
  ids.map((id) => [id, 'youmu_ppo_macro_v4_2' + (id === 'final' ? '_final' : '')]),
);
const labels = {
  best: 'V4_2 best U223',
  final: 'V4_2 final U240',
  'v41-best': 'V4_1 best',
  'v41-final': 'V4_1 final',
  allround1: 'Allround1 final',
  humanopp1: 'Humanopp1 final',
  human: 'Human 2500',
};
const original = ['sakuya-final', 'remilia-best', 'remilia-final', 'allround1-final'];
const highGuard = ['yuyuko-best', 'reimu-final', 'iku-bc', 'iku-final'];
const direct = ['v4-1-final'];
const audited = ['sakuya-final', 'remilia-final', 'yuyuko-best', 'iku-bc', 'iku-final'];
const old = await read('ppo-macro-v4-1-report');
const standard = Object.keys(old.combat.best.standard);
const common = Object.keys(old.combat.humanopp1.standard);
const metrics = await json('output/ml-models/youmu_ppo_macro_v4_2_metrics.json');
assert.deepEqual([metrics.selectedUpdate, metrics.updates.at(-1).update], [223, 240]);
const rivalMetrics = async (id) => json('output/ml-models/' + id + '_ppo_macro_v1_metrics.json');
assert.equal((await rivalMetrics('yuyuko')).selectedUpdate, 79);
assert.equal((await rivalMetrics('reimu')).updates.at(-1).update, 160);
const [p, c, t, t41, tAll, tHuman, tHumanopp, neutralPrior, board, holdout] = await Promise.all(
  [
    'pressure-benchmark-v4-2',
    'combo-benchmark-v4-2',
    'tech-catch-benchmark-v4-2',
    'tech-catch-benchmark-v4-1',
    'tech-catch-benchmark-v3-allround1',
    'human-elo-tech-bands',
    'tech-catch-benchmark-v3-humanopp1',
    'neutral-benchmark-v4-1',
    'model-leaderboard',
    'ppo-macro-v4-2-holdout',
  ].map(read),
);
const hashes = Object.fromEntries(
  await Promise.all(
    ids.map(async (id) => [id, await digest(inferenceModelPath(model[id]))]),
  ),
);
for (const bench of [p, c, t])
  for (const id of ids)
    assert.equal(bench.models.find((r) => r.model === model[id]).sha256, hashes[id]);
const cleanTech = (r) => ({
  ...r.summary,
  teched: r.teched,
  byResponse: r.byResponse,
  clean: r.runs.filter((run) => run.hit && !run.gotHit).length,
});
const benchmarks = Object.fromEntries(
  ids.map((id) => {
    const row = p.models.find((r) => r.model === model[id]);
    const trials = row.runs
      .filter((r) => ['mid', 'corner'].includes(p.snapshots[r.sample].kind))
      .flatMap((r) => r.trials);
    return [
      id,
      {
        pressure: {
          ...row.pressure,
          charged3A: sum(trials, (r) => r.audit.charged[304]),
          starts3A: sum(trials, (r) => r.audit.normals[304]),
        },
        combo: c.models.find((row) => row.model === model[id]).summary,
        tech: cleanTech(t.models.find((row) => row.model === model[id])),
      },
    ];
  }),
);
for (const [id, key] of [
  ['v41-best', 'best'],
  ['v41-final', 'final'],
  ['allround1', 'allround1'],
  ['humanopp1', 'humanopp1'],
]) {
  const source = old.benchmarks[key],
    a = source.pressure.audit;
  const historicalName = id.startsWith('v41')
    ? 'youmu_ppo_macro_v4_1' + (key === 'final' ? '_final' : '')
    : 'youmu_ppo_macro_v3_' + key + '_final';
  const runs = [...t41.models, ...tAll.models, ...tHumanopp.models].find(
    (r) => r.model === historicalName,
  );
  assert.ok(runs, historicalName);
  benchmarks[id] = {
    ...source,
    pressure: { ...source.pressure, charged3A: a.charged[304], starts3A: a.normals[304] },
    tech: cleanTech(runs),
  };
}
const human = board.humans.find((row) => row.elo === 2500);
const techHuman = tHuman.bands.find((row) => row.elo === 2500);
const humanTechTrials = tHuman.events.filter((row) => row.elo === 2500);
assert.equal(humanTechTrials.length, techHuman.n);
benchmarks.human = {
  pressure: human.pressure.pressure,
  combo: human.combo.summary,
  tech: { ...techHuman, clean: humanTechTrials.filter((row) => row.hit && !row.gotHit).length },
};

function summarize(rows) {
  const economy = spiritSummary(rows);
  const guardContacts = [0, 1].map((i) => sum(rows, (r) => r.guardContacts[i]));
  const macroChoices = Object.fromEntries(
    MACRO_NAMES.map((name, i) => [name, sum(rows, (r) => r.macroCounts[i])]),
  );
  const frames = sum(rows, (r) => r.neutralCounts.projectile.frames);
  const blocks = sum(rows, (r) => r.neutralCounts.projectile.blocks);
  const grazes = sum(rows, (r) => r.neutralCounts.projectile.grazes);
  return {
    matches: rows.length,
    wins: sum(rows, (r) => Number(r.win)),
    completeMatches: rows.length,
    avgDmgDealt: sum(rows, (r) => r.dmgDealt) / rows.length,
    avgDmgTaken: sum(rows, (r) => r.dmgTaken) / rows.length,
    ...economy,
    guardContacts,
    guardsPer1kFightingFrames: guardContacts.map((n) => div(1000 * n, economy.fightingFrames)),
    macroChoices,
    ...attackConcentration(
      macroChoices,
      sum(rows, (r) => r.attackCards),
      MACRO_NAMES,
    ),
    neutral: neutralSummary(
      '',
      rows.map((r) => ({ sides: [0], counts: r.neutralCounts })),
    ),
    projectile: {
      frames,
      blocks,
      grazes,
      blocksPer10k: div(10000 * blocks, frames),
      grazesPer10k: div(10000 * grazes, frames),
      grazeToBlock: div(grazes, blocks),
    },
  };
}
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
  'matchFrameLimit',
  'maxFramesPerRound',
  'featureVersion',
  'macroSchema',
  'myonDeliveryGate',
];
const config = (row) => Object.fromEntries(fields.filter((k) => k in row).map((k) => [k, row[k]]));
async function getCase(id, suite, key) {
  const n = suite === 'standard' ? old.combat.best.standard[key].matches : 10;
  const sources = Array.from(
    { length: n / 5 },
    (_, i) => batches + [id, suite, key, i * 5 + 1].join('-') + '.json',
  );
  const chunks = await Promise.all(sources.map(json));
  const protocol = config(chunks[0]);
  for (const chunk of chunks) assert.deepEqual(config(chunk), protocol, key);
  if (model[id]) assert.equal(protocol.model, inferenceModelPath(model[id]));
  assert.deepEqual(
    protocol.decks.map((d) => d.length),
    [20, 20],
  );
  const reference =
    suite === 'standard' ? old.combat.best.standard[key] : old.combat.best.rivals[key];
  if (reference)
    for (const k of fields.filter(
      (k) => !['model', 'featureVersion', 'macroSchema', 'myonDeliveryGate'].includes(k),
    ))
      assert.deepEqual(protocol[k], reference[k], key + '.' + k);
  const matchResults = chunks.flatMap((chunk) =>
    chunk.matchResults.map(({ inputPairs, ...row }) => row),
  );
  assert.deepEqual(
    matchResults.map((r) => r.seed),
    Array.from({ length: n }, (_, i) => i + 1),
  );
  assert.ok(
    matchResults.every(
      (r) =>
        r.stop === 'match-complete' &&
        Math.max(...r.rounds.at(-1).score) === 2 &&
        r.win === (r.rounds.at(-1).score[0] === 2) &&
        r.neutralCounts.projectile.frames === r.fightingFrames,
    ),
    key,
  );
  return { ...protocol, ...summarize(matchResults), sources, matchResults };
}
const cases = async (id, suite, keys) =>
  Object.fromEntries(
    await Promise.all(keys.map(async (key) => [key, await getCase(id, suite, key)])),
  );
const combat = {};
for (const id of ids) {
  const s = await cases(id, 'standard', standard);
  const r = await cases(id, 'rivals', [...original, ...highGuard, ...direct]);
  const aggregate = (from, keys) => summarize(keys.flatMap((k) => from[k].matchResults));
  combat[id] = {
    standard: s,
    rivals: r,
    standardTotal: aggregate(s, standard),
    common: aggregate(s, common),
    originalRivals: aggregate(r, original),
    highGuard: aggregate(r, highGuard),
    direct: r[direct[0]],
  };
}
const comparisons = {
  'v41-best': old.combat.best,
  'v41-final': old.combat.final,
  allround1: old.combat.allround1,
  humanopp1: old.combat.humanopp1,
};
const auditedCombat = {};
for (const id of ['v41-best', 'v41-final', 'allround1']) {
  const keys = id === 'v41-final' ? audited : ['sakuya-final', 'remilia-final'];
  auditedCombat[id] = await cases(id, 'rivals', keys);
  for (const key of keys.filter((k) => comparisons[id].rivals[k])) {
    const scores = (r) => r.matchResults.map((m) => m.rounds.at(-1).score);
    assert.deepEqual(
      scores(auditedCombat[id][key]),
      scores(comparisons[id].rivals[key]),
      id + '/' + key,
    );
  }
}

function forensicSummary(rows) {
  assert.ok(rows.every((row) => row.version === 2));
  const c = counters();
  const sides = rows.flatMap((r) => r.sides);
  for (const key of Object.keys(c)) c[key] = sum(sides, (r) => r.counts[key]);
  const spellById = Object.fromEntries(
    [
      ...Map.groupBy(
        sides.flatMap((r) => r.spells),
        (s) => s.id,
      ),
    ]
      .sort((a, b) => a[0] - b[0])
      .map(([id, casts]) => [
        id,
        {
          casts: casts.length,
          hit: casts.filter((s) => s.outcome === 'hit').length,
          block: casts.filter((s) => s.outcome === 'block').length,
          whiff: casts.filter((s) => s.outcome === 'whiff').length,
          techWhiff: casts.filter((s) => s.outcome === 'whiff' && s.tech).length,
          farWhiff: casts.filter((s) => s.outcome === 'whiff' && s.dx > 500).length,
        },
      ]),
  );
  return {
    sets: rows.length,
    perspectives: sides.length,
    counts: c,
    spellById,
    farBackRate: div(c.farNoBulletBack, c.farNoBulletFrames),
    farBackAll: div(c.farNoBulletBack, c.fightingFrames),
    blocksPer10k: div(10000 * c.bulletBlocks, c.fightingFrames),
    grazesPer10k: div(10000 * c.bulletGrazes, c.fightingFrames),
    grazeToBlock: div(c.bulletGrazes, c.bulletBlocks),
    whiffRate: div(c.spellWhiffs, c.spells),
    stringsPer10k: div(10000 * c.strings, c.fightingFrames),
    meanHits: div(c.stringHits, c.strings),
    meanSpirit: div(c.stringSpirit, c.strings),
    gappedShare: div(c.gappedJ6C, c.followups),
  };
}
const humanRows = await json(auditDir + 'human-2500.json');
const forensic = { human: { pooled: forensicSummary(humanRows) } };
const economySource = await read('spirit-economy-audit');
const humanEconomy = economySource.groups.find((row) => row.group === 'Human 2500');
assert.equal(humanEconomy.fightingFrames, forensic.human.pooled.counts.fightingFrames);
assert.deepEqual(
  economySource.rows
    .filter((r) => r.group === 'Human 2500')
    .map((r) => r.file)
    .sort(),
  humanRows.map((r) => r.file.split('soku-elo-tiers/')[1]).sort(),
);
for (const [key, char] of Object.entries({
  'sakuya-final': 2,
  'remilia-final': 6,
  'yuyuko-best': 7,
  'iku-final': 13,
})) {
  const rows = humanRows.filter((r) => r.ids.includes(char));
  if (rows.length) forensic.human[key] = forensicSummary(rows);
}
for (const id of [30, 31, 32])
  forensic['showcase-' + id] = {
    replay: forensicSummary([await json(auditDir + 'showcase-' + id + '.json')]),
  };
const forensicRows = {};
async function readAudit(id, key, r) {
  const rows = (
    await Promise.all(r.sources.map((file) => json(auditDir + file.split('/').at(-1))))
  ).flat();
  assert.deepEqual(
    rows.map((r) => r.seed),
    r.matchResults.map((r) => r.seed),
  );
  for (const [i, row] of rows.entries()) {
    const a = row.sides[0].counts,
      n = r.matchResults[i].neutralCounts.projectile;
    assert.deepEqual(
      [a.fightingFrames, a.bulletBlocks, a.bulletGrazes],
      [n.frames, n.blocks, n.grazes],
      id + '/' + key + '/' + row.seed,
    );
  }
  return rows;
}
for (const id of [...ids, 'v41-best', 'v41-final', 'allround1']) {
  const r = combat[id]?.rivals ?? auditedCombat[id];
  const keys = audited.filter((k) => k in r),
    rows = (forensicRows[id] = {});
  for (const key of keys) rows[key] = await readAudit(id, key, r[key]);
  forensic[id] = Object.fromEntries(
    Object.entries(rows).map(([key, matches]) => [key, forensicSummary(matches)]),
  );
  forensic[id].common = forensicSummary(['sakuya-final', 'remilia-final'].flatMap((k) => rows[k]));
  if (keys.length === audited.length)
    forensic[id].pooled = forensicSummary(audited.flatMap((key) => rows[key]));
  if (combat[id])
    forensic[id]['sakuya-lua'] = forensicSummary(
      await readAudit(id, 'sakuya-lua', combat[id].standard.sakuya),
    );
}

const rank = (id) => {
  const r = combat[id],
    f = forensic[id].pooled,
    b = benchmarks[id];
  return [
    r.standardTotal.wins + r.originalRivals.wins + r.highGuard.wins + r.direct.wins,
    r.standardTotal.wins,
    b.combo.limitRate,
    b.tech.clean,
    b.pressure.hit,
    -(f.whiffRate ?? 1),
    f.grazeToBlock ?? 0,
    f.stringsPer10k,
  ];
};
const order = [
  'wins across all 190 BO3',
  'standard wins',
  'Limit 100 rate',
  'clean tech punishes',
  'pressure hit rate',
  'lower spell whiff rate',
  'graze/block ratio',
  'gapless strings per 10k',
];
const difference = (a, b) => a.reduce((diff, n, i) => diff || n - b[i], 0);
const selected = [...ids].sort((a, b) => difference(rank(b), rank(a)))[0];
const selection = {
  checkpoint: selected,
  order,
  best: rank('best'),
  final: rank('final'),
  decisiveMetric: order[rank('best').findIndex((n, i) => n !== rank('final')[i])] ?? 'tie',
};

const neutralRows = Object.entries(combat).flatMap(([id, r]) =>
  ['standard', 'rivals'].flatMap((suite) =>
    Object.entries(r[suite]).flatMap(([key, row]) =>
      row.matchResults.map((match) => ({
        label: labels[id] + ' / ' + suite + ' / ' + key,
        file: row.sources[Math.floor((match.seed - 1) / 5)] + ' seed ' + match.seed,
        sides: [0],
        counts: match.neutralCounts,
      })),
    ),
  ),
);
const tierStats = Object.fromEntries(neutralPrior.bands.map((b) => ['elo_' + b.elo, b]));
await writeNeutralReport(
  'neutral-benchmark-v4-2',
  {
    groups: [
      ...neutralPrior.groups,
      ...[...Map.groupBy(neutralRows, (r) => r.label)].map(([label, rows]) =>
        neutralSummary(label, rows),
      ),
      ...ids.flatMap((id) =>
        [
          ['standardTotal', 'standard pooled'],
          ['common', 'common 90'],
        ].map(([key, name]) => ({ ...combat[id][key].neutral, label: labels[id] + ' / ' + name })),
      ),
    ],
    rows: [...neutralPrior.rows, ...neutralRows],
  },
  tierStats,
);
await mkdir(dashboard, { recursive: true });
for (const [id, r] of Object.entries(combat)) {
  for (const [key, row] of Object.entries(r.standard))
    await write(root + 'full-match-v4-2-' + id + '-vs-' + key + '.json', row);
  for (const [suite, rows] of [
    ['standard', r.standard],
    ['rivals', r.rivals],
  ]) {
    for (const [key, row] of Object.entries(rows)) {
      const { matchResults, sources, ...summary } = row;
      await write(dashboard + id + '-' + suite + '-' + key + '.json', summary);
    }
  }
}

const exec = promisify(execFile);
const replayDir = 'showcases/';
const gameDir = '【完整包】非想天则整合包2026-10-18/th123/replay/【AI对战Rep】/';
const ikuCompetitive = combat[selected].rivals['iku-final'].matchResults.some(
  (r) => r.rounds.at(-1).score[0] >= 1,
);
const ikuKey = ikuCompetitive ? 'iku-final' : 'iku-bc';
const targets = [
  [33, 'sakuya-final', 'sakuya_macro_v1_final'],
  [34, 'yuyuko-best', 'yuyuko_macro_v1'],
  [35, ikuKey, 'iku_macro_v1'],
  [36, 'remilia-final', 'remilia_macro_v1_final'],
];
async function showcase([id, key, slug]) {
  const entry = combat[selected].rivals[key];
  const evidence = new Map(forensicRows[selected][key].map((row) => [row.seed, row.sides[0]]));
  const quality = (match) => {
    const { counts: m } = evidence.get(match.seed),
      [p1] = match.rounds.at(-1).score;
    return [
      Number(match.win),
      Number(p1 > 0),
      Number(m.bulletGrazes > 0) + Number(m.strings > 0) + Number(m.confirmHits > 0),
      match.rounds.length,
      key === 'sakuya-final' ? m.uniqueGrazes : 0,
      4 * m.confirmHits + 2 * m.strings + Math.min(8, m.uniqueGrazes) * 0.5,
      Math.min(match.dmgDealt, match.dmgTaken) / Math.max(1, match.dmgDealt, match.dmgTaken),
    ];
  };
  const pick = [...entry.matchResults].sort((a, b) => difference(quality(b), quality(a)))[0];
  const filename = id + '_ppo_macro_v4_2_vs_' + slug + '_bo3_deck20.rep';
  const out = replayDir + filename,
    game = gameDir + filename,
    proofPath = out + '.verify.json';
  for (const path of [replayDir, gameDir]) {
    await access(path);
    assert.ok(
      (await readdir(path)).every(
        (file) =>
          !file.startsWith(id + '_') || file === filename || file === filename + '.verify.json',
      ),
      filename,
    );
  }
  let proof;
  try {
    proof = await json(proofPath);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  if (proof && proof.checkpoint !== selected) {
    assert.ok(
      process.argv.includes('--replace-showcases'),
      'Existing showcase uses a different checkpoint',
    );
    proof = null;
  }
  if (!proof?.copies) {
    const args = [
      'ml/export-replay.mjs',
      '--model',
      entry.model,
      '--opponent',
      entry.opponent,
      '--mode',
      'full-match',
      '--seed',
      pick.seed,
      '--temp',
      entry.temp,
      '--btn-temp',
      entry.btnTemp,
      '--opp-temp',
      entry.oppTemp,
      '--opp-btn-temp',
      entry.oppBtnTemp,
      '--max-frames',
      entry.maxFramesPerRound,
      '--match-frame-limit',
      entry.matchFrameLimit,
      '--p1-deck',
      entry.decks[0].join(','),
      '--p2-deck',
      entry.decks[1].join(','),
      '--out',
      out,
      '--verify',
      '--copy-to-game',
    ];
    const result = JSON.parse(
      (await exec(process.execPath, args.map(String), { windowsHide: true })).stdout.trim(),
    );
    const { out: exported, gameCopy, ...rest } = result;
    const sha256 = await digest(exported);
    assert.equal(await digest(gameCopy), sha256);
    const { counts, spells, strings } = evidence.get(pick.seed);
    proof = {
      id,
      filename,
      checkpoint: selected,
      opponent: entry.opponent,
      ...rest,
      out,
      gameCopy: game,
      sha256,
      errors: 0,
      behavior: counts,
      behaviorFrames: {
        confirmedSpells: spells.filter((s) => s.confirm && s.hit),
        longestStrings: [...strings].sort((a, b) => b.hits - a.hits).slice(0, 3),
      },
      candidateSeeds: entry.matchResults.map((r) => r.seed),
    };
    await write(proofPath, proof);
    proof.copies = JSON.parse(
      (
        await exec(process.execPath, [root + 'verify-rival-replays.mjs', proofPath], {
          windowsHide: true,
        })
      ).stdout.trim(),
    );
    await write(proofPath, proof);
  }
  assert.equal(proof.checkpoint, selected);
  assert.equal(proof.seed, pick.seed);
  assert.deepEqual(proof.rounds, pick.rounds);
  assert.deepEqual(proof.deckSizes, [20, 20]);
  assert.equal(proof.verifiedFrames, pick.finalFrame + 1);
  assert.equal(proof.errors, 0);
  assert.equal(proof.copies.length, 2);
  assert.equal(proof.copies[0].frameTraceSha256, proof.copies[1].frameTraceSha256);
  assert.ok(
    proof.copies.every(
      (copy) => copy.verifiedFrames === proof.verifiedFrames && copy.sha256 === proof.sha256,
    ),
  );
  for (const file of [out, game]) assert.equal(await digest(file), proof.sha256);
  const encoded = parseReplayBinary(await readFile(out));
  const original = await json(entry.sources[Math.floor((pick.seed - 1) / 5)]);
  const inputPairs = original.matchResults.find((row) => row.seed === pick.seed).inputPairs;
  assert.equal(encoded.frameCount, inputPairs.length);
  assert.deepEqual([encoded.player1.deck, encoded.player2.deck], entry.decks);
  for (const [i, [p1, p2]] of inputPairs.entries()) {
    assert.equal(encoded.player1.inputWords[i], p1, filename + ' P1 input ' + i);
    assert.equal(encoded.player2.inputWords[i], p2, filename + ' P2 input ' + i);
  }
  console.log('Verified', filename, proof.verifiedFrames);
  return proof;
}
const replayProofs = await Promise.all(targets.map(showcase));
const report = {
  checkpoints: {
    best: { update: 223, sha256: hashes.best },
    final: { update: 240, sha256: hashes.final },
  },
  selection,
  holdout,
  benchmarks,
  combat,
  controlSource: 'ppo-macro-v4-1-report.json',
  forensic,
  humanEconomy,
  matchedV41FinalNewRivals: Object.fromEntries(
    highGuard
      .filter((k) => k in auditedCombat['v41-final'])
      .map((k) => {
        const { matchResults, ...summary } = auditedCombat['v41-final'][k];
        return [k, { ...summary, roundScores: matchResults.map((r) => r.rounds.at(-1).score) }];
      }),
  ),
  historicalForensicQuotes: {
    v41SakuyaFarBackPercent: 6.3,
    humanFarBackPercent: 0.5,
    v41BulletBlocksPer10k: 51.3,
    humanBulletBlocksPer10k: 34.9,
  },
  historicalIku: {
    source: 'generic-macro-rivals-iku-reimu/bo3/iku_ppo_macro_v1_final-vs-v4_1.json',
    v41FinalWins: 0,
    matches: 10,
    ikuOnP1: true,
  },
  replayProofs,
};
await write(root + 'ppo-macro-v4-2-report.json', report);
await renderV42Report({
  root,
  report,
  labels,
  standard,
  original,
  highGuard,
  direct,
  comparisons,
  auditedCombat,
  neutralPrior,
  gameDir,
});
console.log('Report complete', selection);
