// 历史排行榜生成器，模型覆盖范围仅到 V4.3。
// 运行会覆盖当前 V5.3 的 output/analysis/model-leaderboard.md。
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

const root = new URL('../', import.meta.url);
const analysis = 'output/analysis/';
const modelReports = 'output/ml-models/';
const models = [
  'ppo_gru_v3',
  'ppo_gru_scheme1_final',
  'ppo_macro_v1_final',
  'bc_top10_high_v3',
  'bc_top10_high550_v3',
  'bc_top10_high1000_v3',
  'ppo_macro_v3_trial1_final',
  'ppo_macro_v3_press1_final',
  'ppo_macro_v3_combo1',
  'ppo_macro_v3_combo1_final',
  'ppo_macro_v3_allround1',
  'ppo_macro_v3_allround1_final',
  'ppo_macro_v3_humanopp1',
  'ppo_macro_v3_humanopp1_final',
  'bc_top10_high1500_v4',
  'ppo_macro_v4_1',
  'ppo_macro_v4_1_final',
  'ppo_macro_v4_2',
  'ppo_macro_v4_2_final',
].map((name) => 'youmu_' + name);
const elos = [1800, 2000, 2300, 2500];

const readJson = async (source) => JSON.parse(await readFile(new URL(source, root), 'utf8'));
const findReports = async (dir, pattern) =>
  (await readdir(new URL(dir, root)))
    .filter((name) => pattern.test(name))
    .sort()
    .map((name) => dir + name);
const modelId = (path) =>
  path
    .split(/[\\/]/)
    .at(-1)
    .replace(/\.json$/i, '');
const short = (name) => name.replace(/^youmu_/, '');
const pct = (value) => (value == null ? '—' : (value * 100).toFixed(1) + '%');
const decimal = (value, digits = 1) => (value == null ? '—' : value.toFixed(digits));

async function readBenchmark(kind, skippedReports) {
  const baselineSource = 'benchmarks/held-out/' + kind + '-benchmark-baseline.json';
  const baseline = await readJson(baselineSource);
  const fields = ['version', 'horizon', 'seed', 'snapshots', 'heldReplays'];
  const sources = await findReports(
    analysis,
    new RegExp('^' + kind + '-benchmark(?:-.*)?\\.json$'),
  );
  const byModel = new Map();
  for (const source of [baselineSource, ...sources]) {
    const report = source === baselineSource ? baseline : await readJson(source);
    if (!fields.every((key) => isDeepStrictEqual(report[key], baseline[key]))) {
      skippedReports.push({
        source,
        reason: 'Snapshot or protocol mismatch with ' + baselineSource,
      });
      continue;
    }
    for (const { model, runs, ...result } of report.models) {
      const key = modelId(model);
      if (!models.includes(key)) continue;
      const previous = byModel.get(key);
      if (previous && !isDeepStrictEqual(previous, { ...result, source: previous.source })) {
        throw Error(
          'Conflicting ' +
            kind +
            ' results for ' +
            key +
            ' in ' +
            previous.source +
            ' and ' +
            source,
        );
      }
      if (!previous) byModel.set(key, { ...result, source });
    }
  }
  return {
    byModel,
    protocol: {
      source: baselineSource,
      description: baseline.protocol,
      seed: baseline.seed,
      horizon: baseline.horizon,
      snapshots: baseline.snapshots.length,
      heldSets: new Set(baseline.snapshots.map((snapshot) => String(snapshot.set))).size,
    },
  };
}

function opponentLabel({ opponent, difficulty }) {
  if (opponent === 'lua') return 'Youmu ' + difficulty;
  if (opponent === 'youmu_ppo_macro_v1_final') return 'V1 final';
  const character = /^\d+_(.+)_main$/.exec(opponent)?.[1];
  return character && difficulty === 'normal'
    ? character[0].toUpperCase() + character.slice(1)
    : [character ?? opponent, difficulty].filter(Boolean).join(' ');
}

async function readBo3() {
  const sources = [
    ...(await findReports(analysis, /^(?:full-match-|.*bo3).*\.json$/i)),
    ...(await findReports(modelReports, /^(?:full-match-|.*bo3).*\.json$/i)),
  ];
  const byModel = new Map();
  for (const source of sources) {
    const report = await readJson(source);
    if (report.mode !== 'bo3') continue;
    const model = modelId(report.model);
    if (!models.includes(model)) continue;
    const opponent = modelId(report.opponent);
    const {
      difficulty,
      wins,
      matches,
      completeMatches,
      matchFrameLimit,
      temp,
      deckMode,
      decks,
      avgDmgDealt,
      avgDmgTaken,
      totalDistinctActions,
      distinctMacros,
      top5AttackShare,
      top5AttackMacros,
      effectiveAttackMacros,
    } = report;
    const entry = {
      source,
      opponent,
      difficulty,
      wins,
      matches,
      completeMatches,
      matchFrameLimit,
      temp,
      deckMode,
      decks,
      seeds: report.matchResults?.map((match) => match.seed),
      avgDmgDealt,
      avgDmgTaken,
      totalDistinctActions,
      distinctMacros,
      top5AttackShare,
      top5AttackMacros,
      effectiveAttackMacros,
    };
    const opponents = byModel.get(model) ?? new Map();
    const key = JSON.stringify([opponent, difficulty]);
    const previous = opponents.get(key);
    if (previous && !isDeepStrictEqual(previous, { ...entry, source: previous.source })) {
      throw Error('Conflicting BO3 reports for ' + model + ' vs ' + opponentLabel(entry));
    }
    if (!previous) opponents.set(key, entry);
    byModel.set(model, opponents);
  }
  return new Map(
    [...byModel].map(([model, reports]) => {
      const opponents = [...reports.values()];
      const wins = opponents.reduce((sum, row) => sum + row.wins, 0);
      const matches = opponents.reduce((sum, row) => sum + row.matches, 0);
      return [model, { wins, matches, winRate: matches ? wins / matches : null, opponents }];
    }),
  );
}

async function readTechCatch() {
  const sources = await findReports(analysis, /^tech[-_]catch[-_]benchmark(?:[-_].*)?\.json$/i);
  const rows = new Map();
  const humans = new Map();
  const add = (map, key, entry) => {
    const results = map.get(key) ?? [];
    const duplicate = results.findIndex((result) =>
      isDeepStrictEqual(result.summary, entry.summary),
    );
    if (duplicate === -1) results.push(entry);
    else results[duplicate] = entry;
    map.set(key, results);
  };
  for (const source of sources) {
    const report = await readJson(source);
    for (const entry of report.models ?? []) {
      const model = modelId(entry.model);
      if (!models.includes(model)) continue;
      const { model: name, runs, trials, summary, ...metrics } = entry;
      add(rows, model, { source, summary: summary ?? metrics });
    }
    for (const { elo, ...summary } of report.humanBands?.bands ?? []) {
      add(humans, elo, { source, summary });
    }
  }
  return { byModel: rows, humans };
}

function bo3Cell(report) {
  return report ? `${report.wins}/${report.matches} (${pct(report.winRate)})` : '—';
}

function markdown({ models, humans, skippedReports, v4_2, v4_3 }) {
  const hasTech = models.some((row) => row.techCatch.length);
  const headings = [
    '模型 / 人类 Elo',
    '压制 n',
    '命中',
    '破防',
    '均削灵',
    '抓逃',
    '挥空',
    '连段 n',
    '出圈',
    '版边 / 中场',
    '连段均伤',
    '连段前五攻击占比',
    'BO3 胜场',
  ];
  if (hasTech) headings.push('抓受身');
  const tableRow = (cells) => '| ' + cells.join(' | ') + ' |';
  const lines = [
    '# 妖梦模型能力总榜',
    '',
    '模型在固定留出快照上对脚本评测。人类 Elo 行取实战窗口，连段取可确认的打击与技能起手。',
    '',
    tableRow(headings),
    tableRow(headings.map((_, i) => (i ? '---:' : '---'))),
  ];
  for (const row of [...models, ...humans]) {
    const { pressure, combo, bo3, elo } = row;
    const p = pressure?.pressure,
      c = combo?.summary;
    const label =
      row.update == null ? '' : ' · U' + row.update + (row.showcase ? ' Showcase' : ' best');
    const cells = [
      elo ? 'Human ' + elo : '`' + short(row.model) + '`' + label,
      p?.n ?? '—',
      pct(p?.hit),
      pct(p?.crush),
      decimal(p?.spiritDamage),
      pct(p?.catchRate),
      pct(p?.whiffRate),
      c?.n ?? '—',
      pct(c?.limitRate),
      c ? pct(c.corner.limitRate) + ' / ' + pct(c.mid.limitRate) : '—',
      decimal(c?.damage),
      pct(c?.top5Share),
      bo3Cell(bo3),
    ];
    if (hasTech)
      cells.push(
        row.techCatch
          ?.map(({ summary, source }) => {
            const rate =
              summary.catchRate ?? summary.techCatchRate ?? summary.successRate ?? summary.hit;
            const link = source.slice(analysis.length).split('/').map(encodeURIComponent).join('/');
            return `[${rate == null ? '报告' : pct(rate)}](./${link})`;
          })
          .join(' / ') || '—',
      );
    lines.push(tableRow(cells));
  }
  const matches = models.filter((row) => row.bo3);
  if (matches.length) {
    const opponents = [...new Set(matches.flatMap((row) => row.bo3.opponents.map(opponentLabel)))];
    lines.push(
      '',
      '## BO3 对手明细',
      '',
      tableRow(['模型', ...opponents]),
      tableRow(['---', ...opponents.map(() => '---:')]),
    );
    for (const { model, bo3 } of matches) {
      const byOpponent = new Map(bo3.opponents.map((row) => [opponentLabel(row), row]));
      lines.push(
        tableRow([
          short(model),
          ...opponents.map((name) => {
            const result = byOpponent.get(name);
            return result ? result.wins + '/' + result.matches : '—';
          }),
        ]),
      );
    }
  }
  if (v4_2) {
    const columns = [
      '模型',
      '原 Rival 40',
      '新增 Rival 40',
      '直战 V4_1 final',
      ...Object.keys(v4_2.checkpoints.best.opponents),
    ];
    lines.push(
      '',
      '## V4_2 Rival 与直战',
      '',
      tableRow(columns),
      tableRow(columns.map(() => '---')),
    );
    for (const [id, row] of Object.entries(v4_2.checkpoints)) {
      lines.push(
        tableRow([
          id,
          row.original,
          row.newRivals,
          row.headToHead,
          ...Object.values(row.opponents),
        ]),
      );
    }
    lines.push('', '总榜的 V4_2 BO3 主列为标准 100 场。[完整评测](./ppo-macro-v4-2-report.md)');
  }
  if (v4_3) {
    const opponents = Object.keys(v4_3.opponents);
    const headers = [
      '检查点',
      '标准 100',
      '标准 100（0.6）',
      '原 Rival 40',
      'V2 Rival 60',
      '直战 U240',
      ...Object.values(v4_3.opponents).map((model) => '`' + model + '`'),
    ];
    lines.push(
      '',
      '## V4_3 Rival 与直战',
      '',
      tableRow(headers),
      tableRow(headers.map(() => '---')),
    );
    for (const [id, row] of Object.entries(v4_3.checkpoints)) {
      lines.push(
        tableRow([
          id + ' U' + row.update + (id === v4_3.selected ? ' Showcase' : ''),
          row.standard,
          row.standard06,
          row.original,
          row.v2Rivals,
          row.headToHead,
          ...opponents.map((key) => cell(row.opponents[key])),
        ]),
      );
    }
    lines.push(
      '',
      '总榜 BO3 主列沿用历史温度的标准 100 场。V2 Rival 包含五个 V2 陪练和 V1 Boss 衣玖。' +
        '[完整评测](./ppo-macro-v4-3-report.md)',
    );
  }
  lines.push(
    '',
    '— 表示缺少报告或分母。BO3 汇总按报告覆盖的对手和场次计数，卡表与帧上限见 JSON 明细。',
  );
  if (skippedReports.length) {
    lines.push('', '以下报告使用了不同的快照或评测配置，已从总榜排除。');
    for (const { source } of skippedReports) lines.push('- `' + source + '`');
  }
  return lines.join('\n') + '\n';
}

const cell = (row) => row.wins + '/' + row.matches;

async function optionalReport(source) {
  return readJson(source).catch((error) => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
}

function v43Leaderboard(report, source) {
  const { checkpoints, combat, selection, benchmarks, benchmarkSources } = report;
  const entries = ['best', 'final'];
  const rivalRows = (suite) =>
    Object.fromEntries(
      Object.entries(suite.v2).map(([key, row]) => [
        key,
        {
          wins: row.wins,
          matches: row.matches,
          roundsWon: row.roundsWon,
          roundsLost: row.roundsLost,
          avgDmgDealt: row.avgDmgDealt,
          avgDmgTaken: row.avgDmgTaken,
        },
      ]),
    );
  const v4_3 = {
    source,
    selected: selection.checkpoint,
    decisiveMetric: selection.decisiveMetric,
    opponents: Object.fromEntries(
      Object.entries(combat.final.v2).map(([key, row]) => [key, modelId(row.opponent)]),
    ),
    checkpoints: Object.fromEntries(
      entries.map((id) => {
        const row = combat[id];
        return [
          id,
          {
            model: modelId(checkpoints[id].model),
            update: checkpoints[id].update,
            modelSha256: checkpoints[id].sha256,
            standard: cell(row.standardTotal),
            standard06: cell(row.standardTotal06),
            common: cell(row.common),
            common06: cell(row.common06),
            original: cell(row.originalRivals),
            v2Rivals: cell(row.v2Total),
            headToHead: cell(row.direct.v42),
            opponents: rivalRows(row),
          },
        ];
      }),
    ),
    v4_2_control: { v2Rivals: cell(combat.v42.v2Total), opponents: rivalRows(combat.v42) },
  };
  const rows = entries.map((id) => {
    const { model, update, sha256 } = checkpoints[id];
    const { pressure, combo, tech } = benchmarks[id];
    const {
      standard,
      standardTotal: { wins, matches },
    } = combat[id];
    return {
      model: modelId(model),
      update,
      showcase: id === selection.checkpoint,
      pressure: { sha256, pressure, source: benchmarkSources.pressure.source },
      combo: { sha256, summary: combo, source: benchmarkSources.combo.source },
      techCatch: [{ summary: tech, source: benchmarkSources['tech-catch'].source }],
      bo3: {
        wins,
        matches,
        winRate: wins / matches,
        opponents: Object.values(standard).map((row) => {
          const {
            difficulty,
            decks,
            deckMode,
            temp,
            btnTemp,
            oppTemp,
            oppBtnTemp,
            maxFramesPerRound,
            matchFrameLimit,
            wins,
            matches,
            avgDmgDealt,
            avgDmgTaken,
            matchResults,
          } = row;
          return {
            source,
            opponent: modelId(row.opponent),
            difficulty,
            decks,
            deckMode,
            temp,
            btnTemp,
            oppTemp,
            oppBtnTemp,
            maxFramesPerRound,
            matchFrameLimit,
            wins,
            matches,
            completeMatches: matchResults.filter((match) => match.stop === 'match-complete').length,
            avgDmgDealt,
            avgDmgTaken,
            seeds: matchResults.map((match) => match.seed),
          };
        }),
      },
    };
  });
  return { v4_3, rows };
}

async function main() {
  const skippedReports = [];
  const humanPressureSource = 'benchmarks/baselines/human-elo-pressure-bands.json';
  const humanComboSource = 'benchmarks/baselines/human-elo-combo-bands.json';
  const [pressure, combo, bo3, techCatch, humanPressure, humanCombo] = await Promise.all([
    readBenchmark('pressure', skippedReports),
    readBenchmark('combo', skippedReports),
    readBo3(),
    readTechCatch(),
    readJson(humanPressureSource),
    readJson(humanComboSource),
  ]);
  const v43Source = analysis + 'ppo-macro-v4-3-report.json';
  const [v42, v43] = await Promise.all([
    optionalReport(analysis + 'ppo-macro-v4-2-report.json'),
    optionalReport(v43Source),
  ]);
  const latest = v43 && v43Leaderboard(v43, v43Source);
  const v4_2 = v42 && {
    selected: v42.selection.checkpoint,
    checkpoints: Object.fromEntries(
      Object.entries(v42.combat).map(([id, r]) => [
        id,
        {
          update: v42.checkpoints[id].update,
          modelSha256: v42.checkpoints[id].sha256,
          standard: cell(r.standardTotal),
          common: cell(r.common),
          original: cell(r.originalRivals),
          newRivals: cell(r.highGuard),
          headToHead: cell(r.direct),
          opponents: Object.fromEntries(
            Object.entries(r.rivals).map(([key, row]) => [key, cell(row)]),
          ),
        },
      ]),
    ),
  };
  const report = {
    version: 1,
    ...(v4_2 ? { v4_2 } : {}),
    ...(latest ? { v4_3: latest.v4_3 } : {}),
    protocols: {
      pressure: pressure.protocol,
      combo: combo.protocol,
      humanPressure: humanPressure.protocol,
      humanCombo: humanCombo.protocol,
    },
    skippedReports: skippedReports.sort((a, b) => a.source.localeCompare(b.source)),
    models: [
      ...models.map((model) => ({
        model,
        pressure: pressure.byModel.get(model) ?? null,
        combo: combo.byModel.get(model) ?? null,
        bo3: bo3.get(model) ?? null,
        techCatch: techCatch.byModel.get(model) ?? [],
      })),
      ...(latest?.rows ?? []),
    ],
    humans: elos.map((elo) => {
      const {
        pressure,
        replays: pressureReplays,
        perspectives: pressurePerspectives,
      } = humanPressure.bands.find((band) => band.elo === elo);
      const { all, confirmable, replays, perspectives, bounds } = humanCombo.bands.find(
        (band) => band.elo === elo,
      );
      return {
        elo,
        bounds,
        pressure: {
          source: humanPressureSource,
          pressure,
          replays: pressureReplays,
          perspectives: pressurePerspectives,
        },
        combo: { source: humanComboSource, summary: confirmable, all, replays, perspectives },
        bo3: null,
        techCatch: techCatch.humans.get(elo) ?? [],
      };
    }),
  };
  const path = new URL(analysis + 'model-leaderboard', root).href;
  await Promise.all([
    writeFile(new URL(path + '.json'), JSON.stringify(report, null, 2) + '\n'),
    writeFile(new URL(path + '.md'), markdown(report)),
  ]);
  console.log(fileURLToPath(path) + '.{md,json}');
}

await main();
