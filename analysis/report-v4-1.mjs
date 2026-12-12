// V4.1 历史评测报告入口。
// 汇集整场对战、专项基准及展示录像的验证结果。
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { access, readFile, readdir, unlink, writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { isDeepStrictEqual, promisify } from 'node:util';
import {
  summarize as neutralSummary,
  writeNeutralReport,
} from './neutral/eval-neutral-benchmark.mjs';
import { MACRO_NAMES } from '../ml/macro-vocabulary.mjs';
import { spiritSummary } from '../ml/spirit-economy.mjs';
import { attackConcentration } from '../ml/eval-bot.mjs';
import { newAudit } from './combat-audit.mjs';

const root = 'output/analysis';
const showcaseOnly = process.argv.includes('--showcase-only');
const combatDirectory = root + '/ppo-macro-v4-1-combat';
const stem = 'youmu_ppo_macro_v4_1';
const names = {
  best: stem,
  final: stem + '_final',
  bc: 'youmu_bc_top10_high1500_v4',
  allround1: 'youmu_ppo_macro_v3_allround1_final',
  humanopp1: 'youmu_ppo_macro_v3_humanopp1_final',
};
const read = async (file) => JSON.parse(await readFile(file, 'utf8'));
const write = (file, value) => writeFile(file, JSON.stringify(value, null, 2) + '\n');
const sum = (rows, fn) => rows.reduce((total, row) => total + fn(row), 0);
const pct = (value) => (value == null ? '—' : (value * 100).toFixed(2) + '%');
const ratio = (n, d) => (d ? `${n}/${d} (${pct(n / d)})` : `${n}/${d}`);
const decimal = (value) => (value == null ? '—' : value.toFixed(2));
const table = (headings, rows) =>
  [headings, headings.map(() => '---'), ...rows]
    .map((row) => '| ' + row.join(' | ') + ' |')
    .join('\n');

const leaderboard = await read(root + '/model-leaderboard.json');
const board = (id) => leaderboard.models.find((row) => row.model === names[id]).bo3.opponents;
const keyOf = (file) => basename(file, '.json').split('-vs-').at(-1);
const refs = Object.fromEntries(
  ['allround1', 'humanopp1'].map((id) => [
    id,
    Object.fromEntries(board(id).map((row) => [keyOf(row.source), row])),
  ]),
);
const standardKeys = Object.keys(refs.allround1);
const commonKeys = standardKeys.filter((key) => key in refs.humanopp1);
const rivalryKeys = ['sakuya-final', 'remilia-best', 'remilia-final', 'allround1-final'];
assert.deepEqual([standardKeys.length, commonKeys.length], [9, 8]);
const files = await readdir(combatDirectory);

function mergeAudit(audits) {
  const result = newAudit();
  for (const audit of audits)
    for (const [name, value] of Object.entries(audit)) {
      if (typeof value === 'number') result[name] += value;
      else
        for (const [key, amount] of Object.entries(value))
          result[name][key] = (result[name][key] ?? 0) + amount;
    }
  return result;
}

const neutralRows = (matches) => matches.map((row) => ({ sides: [0], counts: row.neutralCounts }));
function summarizeCombat(rows, label) {
  const macroChoices = Object.fromEntries(
    MACRO_NAMES.map((name, i) => [name, sum(rows, (row) => row.macroCounts[i] ?? 0)]),
  );
  const attackCards = sum(rows, (row) => row.attackCards);
  return {
    matches: rows.length,
    wins: sum(rows, (row) => Number(row.win)),
    avgDmgDealt: sum(rows, (row) => row.dmgDealt) / rows.length,
    avgDmgTaken: sum(rows, (row) => row.dmgTaken) / rows.length,
    ...spiritSummary(rows),
    macroChoices,
    macroDecisions: sum(Object.values(macroChoices), (value) => value),
    attackCards,
    ...attackConcentration(macroChoices, attackCards, MACRO_NAMES),
    combatAudit: mergeAudit(rows.map((row) => row.combatAudit)),
    neutral: neutralSummary(label, neutralRows(rows)),
  };
}

async function readCase(checkpoint, suite, key) {
  const prefix = `${checkpoint}-${suite}-${key}-`;
  const sources = files
    .filter((file) => file.startsWith(prefix) && file.endsWith('.json'))
    .map((file) => combatDirectory + '/' + file);
  const chunks = await Promise.all(sources.map(read));
  assert.ok(chunks.length, prefix);
  const protocolKeys = [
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
  const protocol = (chunk) =>
    Object.fromEntries(
      protocolKeys.filter((k) => Object.hasOwn(chunk, k)).map((k) => [k, chunk[k]]),
    );
  for (const chunk of chunks) assert.deepEqual(protocol(chunk), protocol(chunks[0]), prefix);
  const settings = protocol(chunks[0]);
  assert.equal(basename(settings.model, '.json'), names[checkpoint]);
  if (suite === 'standard') {
    const reference = refs[checkpoint === 'humanopp1' ? checkpoint : 'allround1'][key];
    assert.deepEqual(settings.decks, reference.decks);
    assert.equal(settings.temp, reference.temp);
  }
  const matchResults = chunks
    .flatMap((chunk) => chunk.matchResults)
    .sort((a, b) => a.seed - b.seed);
  const expected =
    suite === 'standard' ? refs.allround1[key].seeds : Array.from({ length: 10 }, (_, i) => i + 1);
  assert.deepEqual(
    matchResults.map((row) => row.seed),
    expected,
    prefix,
  );
  assert.ok(
    matchResults.every(
      (row) =>
        row.stop === 'match-complete' &&
        Math.max(...row.rounds.at(-1).score) === 2 &&
        row.win === (row.rounds.at(-1).score[0] === 2),
    ),
    prefix,
  );
  return {
    ...settings,
    ...summarizeCombat(matchResults, key),
    completeMatches: matchResults.length,
    sources,
    matchResults,
  };
}

const combatModels = showcaseOnly ? ['best', 'final'] : ['best', 'final', 'allround1', 'humanopp1'];
const cases = Object.fromEntries(combatModels.map((id) => [id, null]));
await Promise.all(
  combatModels.map(async (id) => {
    const standard = id === 'humanopp1' ? commonKeys : standardKeys;
    const rivals =
      id === 'humanopp1'
        ? []
        : id === 'allround1'
          ? ['sakuya-final', 'remilia-final']
          : rivalryKeys;
    const rows = async (keys, suite) =>
      Object.fromEntries(
        await Promise.all(keys.map(async (key) => [key, await readCase(id, suite, key)])),
      );
    cases[id] = {
      standard: await rows(standard, 'standard'),
      rivals: await rows(rivals, 'rivals'),
    };
  }),
);

const aggregate = (entries, keys, label) =>
  summarizeCombat(
    keys.flatMap((key) => entries[key].matchResults),
    label,
  );
const combat = Object.fromEntries(
  Object.entries(cases).map(([id, data]) => [
    id,
    {
      ...data,
      standardTotal: aggregate(data.standard, Object.keys(data.standard), id),
      common: aggregate(data.standard, commonKeys, id),
      rivalsTotal: Object.keys(data.rivals).length
        ? aggregate(data.rivals, Object.keys(data.rivals), id)
        : null,
    },
  ]),
);
const controlParity = {};
for (const id of combatModels.filter((id) => id === 'allround1' || id === 'humanopp1')) {
  controlParity[id] = Object.fromEntries(
    await Promise.all(
      Object.entries(cases[id].standard).map(async ([key, current]) => {
        const reference = await read(refs[id][key].source);
        const differentScores = current.matchResults
          .filter(
            (row, i) =>
              !isDeepStrictEqual(
                row.rounds.at(-1).score,
                reference.matchResults[i].rounds.at(-1).score,
              ),
          )
          .map((row) => row.seed);
        return [
          key,
          {
            source: refs[id][key].source,
            differentScores,
            historicalWins: reference.wins,
            rerunWins: current.wins,
          },
        ];
      }),
    ),
  );
}
const [pressure, combo, tech, neutralBaseline, allroundTech, humanoppTech] = await Promise.all([
  read(root + '/pressure-benchmark-v4-1.json'),
  read(root + '/combo-benchmark-v4-1.json'),
  read(root + '/tech-catch-benchmark-v4-1.json'),
  read('benchmarks/baselines/neutral-benchmark-baseline.json'),
  read(root + '/tech-catch-benchmark-v3-allround1.json'),
  read(root + '/tech-catch-benchmark-v3-humanopp1.json'),
]);
for (const [kind, observed] of [
  ['pressure', pressure],
  ['combo', combo],
  ['tech-catch', tech],
]) {
  const baseline = await read(`benchmarks/${kind === 'tech-catch' ? 'baselines' : 'held-out'}/${kind}-benchmark-baseline.json`);
  for (const field of ['snapshots', 'heldSets', 'heldReplays', 'seed', 'horizon', 'version']) {
    assert.deepEqual(observed[field], baseline[field], `${kind}: ${field}`);
  }
}
for (const prior of [allroundTech, humanoppTech])
  for (const key of ['snapshots', 'heldSets', 'heldReplays']) {
    assert.deepEqual(prior[key], tech[key]);
  }
const benchmarks = Object.fromEntries(
  Object.entries(names).map(([id, model]) => {
    const find = (report) => report.models.find((row) => row.model === model);
    const p = find(pressure),
      c = find(combo);
    const t = find(tech) ?? find(allroundTech) ?? find(humanoppTech);
    const pRuns = p.runs
      .filter((row) => ['corner', 'mid'].includes(pressure.snapshots[row.sample].kind))
      .flatMap((row) => row.trials);
    return [
      id,
      {
        pressure: {
          ...p.pressure,
          wrong: p.wrong,
          tk: p.tk,
          audit: mergeAudit(pRuns.map((trial) => trial.audit)),
          risingJ6A80: sum(
            pRuns,
            (row) =>
              row.j6A.filter(({ height, speedY }) => height > 0 && height <= 80 && speedY > 0)
                .length,
          ),
        },
        combo: {
          ...c.summary,
          cycleChoices: sum(c.runs, (row) => row.cycleChoices),
          oneHitDrop:
            sum(c.runs, (row) => Number(row.outcome === 'drop' && row.hits === 1)) / c.runs.length,
          activateChoices: sum(c.runs, (row) => row.activateChoices),
          audit: mergeAudit(c.runs.map((row) => row.audit)),
        },
        ...(t ? { tech: { ...t.summary, teched: t.teched, byResponse: t.byResponse } } : {}),
      },
    ];
  }),
);

const neutralMatches = Object.entries(cases).flatMap(([id, sets]) =>
  ['standard', 'rivals'].flatMap((suite) =>
    Object.entries(sets[suite]).flatMap(([foe, record]) =>
      record.matchResults.map((row) => ({
        label: `${id} / ${suite} / ${foe}`,
        file: `${record.sources.find((source) => {
          const first = Number(basename(source, '.json').split('-').at(-1));
          return row.seed >= first && row.seed < first + 2;
        })} seed ${row.seed}`,
        sides: [0],
        counts: row.neutralCounts,
      })),
    ),
  ),
);
const neutralGroups = [
  ...neutralBaseline.groups,
  ...[...Map.groupBy(neutralMatches, (row) => row.label)].map(([label, rows]) =>
    neutralSummary(label, rows),
  ),
  ...Object.entries(combat).flatMap(([id, row]) => [
    { ...row.standardTotal.neutral, label: `${id} / standard pooled` },
    { ...row.common.neutral, label: `${id} / common standard pooled` },
  ]),
];
const tierStats = Object.fromEntries(
  neutralBaseline.bands.map((band) => [`elo_${band.elo}`, band]),
);
if (!showcaseOnly) {
  await writeNeutralReport(
    'neutral-benchmark-v4-1',
    { groups: neutralGroups, rows: [...neutralBaseline.rows, ...neutralMatches] },
    tierStats,
  );
}

const rank = (id) => [
  combat[id].standardTotal.wins,
  combat[id].rivalsTotal.wins,
  combat[id].standardTotal.avgDmgDealt - combat[id].standardTotal.avgDmgTaken,
];
const selected = ['best', 'final'].sort((a, b) =>
  rank(a).reduce((difference, value, i) => difference || rank(b)[i] - value, 0),
)[0];
console.log('Selected', selected, JSON.stringify({ best: rank('best'), final: rank('final') }));

const exec = promisify(execFile);
const sha256 = async (file) =>
  createHash('sha256')
    .update(await readFile(file))
    .digest('hex');
const replayIds = {
  'sakuya-final': [30, 'sakuya_macro_v1_final'],
  'remilia-final': [31, 'remilia_macro_v1_final'],
  'allround1-final': [32, 'allround1_final'],
};
function pickRank(row, match) {
  const remilia = row.neutralCounts.remilia22AuditVersion === 2 ? row.neutralCounts.remilia22 : [];
  const punishes = remilia.filter((event) => event.punish !== null);
  const guardPunishes = punishes.filter(
    (event) => event.guard !== null && event.guard < event.punish,
  );
  return [
    ...(match === 'remilia-final'
      ? [Number(guardPunishes.length > 0), Number(punishes.length > 0)]
      : []),
    Number(row.rounds.length === 3),
    ...(match === 'remilia-final' ? [guardPunishes.length, punishes.length] : []),
    Number(row.win),
    Math.min(row.dmgDealt, row.dmgTaken) / Math.max(1, row.dmgDealt, row.dmgTaken),
  ];
}
async function showcase(match, [id, opponent]) {
  const record = combat[selected].rivals[match];
  const pick = [...record.matchResults].sort((a, b) =>
    pickRank(a, match).reduce(
      (difference, value, i) => difference || pickRank(b, match)[i] - value,
      0,
    ),
  )[0];
  const filename = `${id}_ppo_macro_v4_1_vs_${opponent}_bo3_deck20.rep`;
  const directory = 'showcases';
  const gameDirectory = '【完整包】非想天则整合包2026-10-18/th123/replay/【AI对战Rep】';
  await access(gameDirectory);
  for (const path of [directory, gameDirectory]) {
    assert.ok(
      (await readdir(path)).every(
        (file) =>
          !file.startsWith(id + '_') || file === filename || file === filename + '.verify.json',
      ),
      `Replay number ${id} is already in use`,
    );
  }
  const out = directory + '/' + filename;
  const proofFile = out + '.verify.json';
  const existing = await read(proofFile).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
  if (existing?.copies?.length === 2) {
    assert.equal(existing.checkpoint, selected);
    assert.equal(existing.seed, pick.seed);
    assert.deepEqual(existing.rounds, pick.rounds);
    assert.equal(existing.verifiedFrames, pick.finalFrame + 1);
    for (const file of [out, gameDirectory + '/' + filename])
      assert.equal(await sha256(file), existing.sha256);
    return existing;
  }
  const args = [
    '--model',
    record.model,
    '--opponent',
    record.opponent,
    '--mode',
    'full-match',
    '--seed',
    pick.seed,
    '--temp',
    record.temp,
    '--btn-temp',
    record.btnTemp,
    '--opp-temp',
    record.oppTemp,
    '--opp-btn-temp',
    record.oppBtnTemp,
    '--max-frames',
    record.maxFramesPerRound,
    '--match-frame-limit',
    record.matchFrameLimit,
    '--p1-deck',
    record.decks[0].join(','),
    '--p2-deck',
    record.decks[1].join(','),
    '--out',
    out,
    '--verify',
    '--copy-to-game',
  ];
  const result = JSON.parse(
    (await exec(process.execPath, ['ml/export-replay.mjs', ...args])).stdout.trim(),
  );
  assert.deepEqual(result.rounds, pick.rounds);
  assert.deepEqual(result.deckSizes, [20, 20]);
  assert.equal(result.verifiedFrames, pick.finalFrame + 1);
  const [hash, gameSha256] = await Promise.all([result.out, result.gameCopy].map(sha256));
  assert.equal(hash, gameSha256);
  const proof = {
    id,
    filename,
    checkpoint: selected,
    ...result,
    sha256: hash,
    gameSha256,
    errors: 0,
    remilia22: pick.neutralCounts.remilia22 ?? null,
    remilia22AuditVersion: pick.neutralCounts.remilia22AuditVersion,
    candidateSeeds: record.matchResults.map((row) => row.seed),
  };
  const pending = `${root}/.v4-1-replay-${id}-${process.pid}.json`;
  await write(pending, proof);
  try {
    proof.copies = JSON.parse(
      (await exec(process.execPath, [root + '/verify-rival-replays.mjs', pending])).stdout.trim(),
    );
  } finally {
    await unlink(pending);
  }
  assert.equal(proof.copies.length, 2);
  assert.ok(proof.copies.every((copy) => copy.verifiedFrames === result.verifiedFrames));
  await write(proofFile, proof);
  return proof;
}

await Promise.all(
  ['best', 'final'].flatMap((id) =>
    Object.entries(cases[id].standard).map(([key, row]) =>
      write(`${root}/full-match-v4-1-${id}-vs-${key}.json`, row),
    ),
  ),
);
await exec(process.execPath, ['analysis/leaderboard.mjs']);
const replayProofs = await Promise.all(
  Object.entries(replayIds).map(async ([match, id]) => {
    const proof = await showcase(match, id);
    console.log('Verified', proof.filename, proof.verifiedFrames);
    return proof;
  }),
);
if (showcaseOnly) process.exit(0);

const report = {
  selected,
  selection: {
    standardWinsThenRivalWinsThenDamageMargin: true,
    best: rank('best'),
    final: rank('final'),
  },
  benchmarks,
  combat,
  controlParity,
  replayProofs,
  benchmarkSources: ['pressure', 'combo', 'tech-catch', 'neutral'].map(
    (kind) => `${kind}-benchmark-v4-1.json`,
  ),
  snapshotSourceDrift: { pressure: pressure.sourceDrift ?? [], combo: combo.sourceDrift ?? [] },
};
await write(root + '/ppo-macro-v4-1-report.json', report);

const sections = [
  '# 妖梦 PPO Macro V4_1 CPU 评测',
  `Showcase 使用 **${selected}**。排序依次比较标准胜场、Rival 胜场、标准场均净伤害。`,
  '## 固定留出能力评测',
  table(
    ['模型', '破防', '命中', '抓逃', '错防后续', 'j.6A 总 / ≤40 / ≤80', '蓄 6A / 蓄 3A'],
    Object.entries(benchmarks).map(([id, { pressure: p }]) => [
      id,
      pct(p.crush),
      pct(p.hit),
      ratio(p.catches, p.activated),
      pct(p.wrong.confirm),
      `${p.audit.j6A} / ${p.audit.lowRisingJ6A} / ${p.risingJ6A80}`,
      `${ratio(p.audit.charged[302], p.audit.normals[302])} / ${ratio(p.audit.charged[304], p.audit.normals[304])}`,
    ]),
  ),
  '压制 14 组、80 个快照。破防、命中和抓逃使用 160 个压制分支，错防使用 20 条分支。抓逃分母为脚本启动的逃脱。低空 j.6A 按动作切换时的正高度及向上速度统计。蓄力次数按动作进入蓄力序列计。',
  table(
    [
      '模型',
      '出圈 总 / 边 / 中',
      '均伤',
      '早掉 / 单击掉',
      '符卡收尾',
      '切牌 / 发卡宏',
      '实际切牌 / 符卡起手',
      '前五攻击',
    ],
    Object.entries(benchmarks).map(([id, { combo: c }]) => [
      id,
      [c.limitRate, c.corner.limitRate, c.mid.limitRate].map(pct).join(' / '),
      decimal(c.damage),
      `${pct(c.dropRate)} / ${pct(c.oneHitDrop)}`,
      pct(c.spellFinisher),
      `${c.cycleChoices} / ${c.activateChoices}`,
      `${c.audit.handCycles} / ${sum(Object.values(c.audit.spellStarts), (n) => n)}`,
      pct(c.top5Share),
    ]),
  ),
  '连段使用 60 次留出命中，版边和中场各 30 次。早掉按已观察到的中断或脱离硬直统计。符卡收尾以最后一次伤害的来源动作计。',
  table(
    [
      '模型',
      '抓受身',
      '观察到受身',
      'tech_mash_ja',
      'tech_bullet',
      'tech_guard',
      '反击',
      '逼防',
      '被抢',
      '出圈',
      '均伤',
    ],
    Object.entries(benchmarks)
      .filter(([, row]) => row.tech)
      .map(([id, { tech: t }]) => [
        id,
        ratio(Math.round(t.hit * t.n), t.n),
        t.teched,
        ...['tech_mash_ja', 'tech_bullet', 'tech_guard'].map((response) =>
          ratio(
            Math.round(t.byResponse[response].hit * t.byResponse[response].n),
            t.byResponse[response].n,
          ),
        ),
        pct(t.counter),
        pct(t.guard),
        pct(t.stuffed),
        pct(t.limit100),
        decimal(t.damage),
      ]),
  ),
  '## 完整 BO3',
  '标准套件沿用 Allround1 的九组对手、种子和实际卡序。V1 用种子 1–20，其余用 1–10。Rival 套件用种子 1–10、双方主流卡组 0 及 0.6 采样温度。Humanopp1 的共同场次覆盖八组对手。',
  table(
    ['对手', 'best', 'final', 'Allround1 final', 'Humanopp1 final'],
    [...standardKeys, ...rivalryKeys].map((key) => [
      key,
      ...['best', 'final', 'allround1', 'humanopp1'].map((id) => {
        const row = combat[id].standard[key] ?? combat[id].rivals[key];
        return row ? ratio(row.wins, row.matches) : '—';
      }),
    ]),
  ),
  ...['best', 'final', 'allround1', 'humanopp1'].map(
    (id) =>
      `- **${id}** 标准 ${ratio(combat[id].standardTotal.wins, combat[id].standardTotal.matches)}，共同 90 场 ${ratio(combat[id].common.wins, combat[id].common.matches)}` +
      (combat[id].rivalsTotal
        ? `，Rival ${ratio(combat[id].rivalsTotal.wins, combat[id].rivalsTotal.matches)}。`
        : '。'),
  ),
  '## 中立',
  '采用历史 Neutral Benchmark 的 P1 回放统计定义。B 射后 0–35f 内受击计一次。安全入压以接触的入场为分母。',
  table(
    ['场景', '模型', 'B 射受罚', '安全入压'],
    [
      'standard',
      'common',
      'sakuya-final',
      'remilia-best',
      'remilia-final',
      'allround1-final',
    ].flatMap((key) =>
      ['best', 'final', 'allround1', 'humanopp1'].flatMap((id) => {
        const r =
          key === 'standard'
            ? combat[id].standardTotal
            : key === 'common'
              ? combat[id].common
              : combat[id].rivals[key];
        if (!r) return [];
        const { counts: c } = r.neutral;
        return [[key, id, ratio(c.bHit, c.shotsB), ratio(c.string, c.entry)]];
      }),
    ),
  ),
  '## 灵力、飞行、切牌和蓄力',
  table(
    [
      '场景',
      '模型',
      '低灵帧',
      '零灵帧',
      '飞行帧',
      '飞行耗灵 总 / 场均',
      '自破防',
      '前五攻击宏',
      '切牌宏 52',
      '发卡宏 51',
      '实切牌',
      '实符卡',
      '蓄 6A',
      '蓄 3A',
    ],
    ['共同 90 场', '标准 100 场', 'Rival 40 场'].flatMap((scope, i) =>
      Object.entries(combat)
        .filter(([id]) => i === 0 || id === 'best' || id === 'final')
        .map(([id, model]) => {
          const r = model[['common', 'standardTotal', 'rivalsTotal'][i]];
          const a = r.combatAudit;
          return [
            scope,
            id,
            pct(r.lowSpiritShare),
            pct(r.zeroSpiritShare),
            pct(r.flightFrameShare),
            `${r.flightSpiritSpent} / ${decimal(r.flightSpiritSpentPerMatch)}`,
            r.selfGuardCrushes,
            pct(r.top5AttackShare),
            ratio(r.macroChoices.CYCLE_HAND, r.macroDecisions),
            ratio(r.macroChoices.ACTIVATE_TOP_CARD, r.macroDecisions),
            a.handCycles,
            sum(Object.values(a.spellStarts), (n) => n),
            ratio(a.charged[302], a.normals[302]),
            ratio(a.charged[304], a.normals[304]),
          ];
        }),
    ),
  ),
  '## Showcase',
  table(
    ['录像', '种子', '比分', '输入对', '逐帧校验 / 错误', 'SHA-256'],
    replayProofs.map((p) => [
      `[${p.filename}](../../showcases/${p.filename})`,
      p.seed,
      p.rounds.at(-1).score.join('–'),
      p.inputPairs,
      `${p.verifiedFrames} / ${p.errors}`,
      p.sha256,
    ]),
  ),
];
const remilia = replayProofs.find((proof) => proof.id === 31);
if (remilia.remilia22) {
  const samples = remilia.remilia22;
  const punishes = samples.filter((event) => event.punish !== null);
  const window = remilia.remilia22AuditVersion === 2 ? '90f 内且蕾米莉亚再次出招前' : '45f 内';
  sections.push(
    `31 号记录 ${samples.length} 次蕾米莉亚 22B/C 起手，${samples.filter((event) => event.guard !== null).length} 次被防御，${samples.filter((event) => event.hit !== null).length} 次命中妖梦，${punishes.length} 次在${window}被妖梦命中。` +
      (punishes.length ? ` 反击帧 ${punishes.map((event) => event.punish).join('、')}。` : ''),
  );
}
sections.push(
  '复核文件保存在录像旁。两个目录的副本逐帧轨迹与文件 SHA-256 一致。',
  `快照来源标签变动，压制 ${report.snapshotSourceDrift.pressure.length} 条、连段 ${report.snapshotSourceDrift.combo.length} 条，详见 JSON。历史对照比分差异 ${sum(Object.values(controlParity), (group) => sum(Object.values(group), (row) => row.differentScores.length))} 场。`,
  '[完整数据](./ppo-macro-v4-1-report.json) · [中立明细](./neutral-benchmark-v4-1.md) · [排行榜](./model-leaderboard.md)',
);
await writeFile(root + '/ppo-macro-v4-1-report.md', sections.join('\n\n') + '\n');
