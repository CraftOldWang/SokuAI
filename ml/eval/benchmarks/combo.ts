import { advanceWithEvents } from '../../../battle/events.ts';
import { hitHistory } from '../../../battle/queries/index.ts';
import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
import type { BattleState, Side, BattleData } from '../../../battle/types.ts';
// 链路六 · 从连段快照运行策略和固定陪练，在 200 帧窗口内统计出圈、伤害和出招分布。
import { inferenceModelPath } from '../model-paths.ts';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, basename } from 'node:path';
import { pathToFileURL } from 'node:url';
import { advance, fighting, loadMatchData } from './pressure-engine.ts';
import { forkObserver } from './pressure-branches.ts';
import { top10 } from '../../datasets/snapshots/training-snapshot-pool.ts';
import { collect, collectPinned, unpack } from '../../datasets/combo/extract-combo-snapshots.ts';
import { humanPath, humanTable, run as measureHumans } from './eval-human-combo-bands.ts';
import { source, observeTrades, hitstun, spell, pct, mean } from '../../datasets/combo/openings.ts';
import { readSplit, output, readJson, sha256 } from '../../datasets/combo/split.ts';
const { auditStep, newAudit } = await import('../audits/combat-audit.ts');

const { createAgent, loadModel, makeRng } = await import('../../../agents/neural/policy.ts');
export const horizon = 200;
export const models = [
  'youmu_bc_top10_high_v3',
  'youmu_bc_top10_high550_v3',
  'youmu_ppo_macro_v1_final',
  'youmu_ppo_macro_v3_trial1_final',
  'youmu_ppo_macro_v3_press1_final',
];

export function dummyWord(state: BattleState, side: Side, t: number) {
  const q = state.players[side],
    p = state.players[1 - side];
  const back =
    q.positionX === p.positionX ? (q.direction === 1 ? 4 : 8) : q.positionX < p.positionX ? 4 : 8;
  if (!hitstun(q.actionId)) return back;
  const forward = back === 4 ? 8 : 4;
  return t % 2 === 0 ? back | 16 : forward | 32;
}

export interface ComboTrial {
  frames: number;
  zone: string;
  damage: number;
  hits: number;
  limit: number;
  finisher: number;
  attacks: number[];
  outcome: 'timeout' | 'ko' | 'drop' | 'roundEnd' | 'limit';
  escapeAction: number | null;
  audit?: ReturnType<typeof newAudit>;
  cycleChoices?: number;
  activateChoices?: number;
}
export function trial(
  sample: Record<string, any>,
  policy: Record<string, any>,
  data: BattleData,
  { audit = false } = {},
) {
  const { key, meta } = sample,
    { side } = key;
  let { state } = unpack(sample.record);
  const obs = observeTrades(forkObserver(sample.history, data, state)),
    history = obs.sides[side];
  const agent = createAgent(policy, {
    side,
    data,
    temp: 0,
    delayTemp: 0,
    btnTemp: 1,
    sampleBtns: false,
    rng: makeRng(7),
  });
  const r: ComboTrial = {
    frames: 0,
    zone: meta.zone,
    damage: meta.damage,
    hits: meta.hits,
    limit: meta.limit,
    finisher: meta.finisher,
    attacks: [],
    outcome: 'timeout',
    escapeAction: null,
  };
  if (audit) r.audit = newAudit();
  let reset = false;
  let hits = hitHistory(state);
  const stats = {
    event(e: import('../../../battle/types.ts').EngineEvent) {
      obs.stats.event(e);
      if (e.side !== side) return;
      if (e.kind === 'comboReset') reset = true;
      if (e.kind === 'comboHit' && !reset) {
        r.hits += e.hits ?? 1;
        r.damage += e.amount;
        if (e.amount > 0) r.finisher = source(e, history, state.frame + 1);
      }
    },
  };
  try {
    for (let t = 0; t < horizon; t++) {
      globalThis.pressureTap = null;
      const word = agent.word(state, t, hits),
        defend = dummyWord(state, side ? 0 : 1, t);
      obs.setState(state);
      globalThis.pressureTap = obs.tap;
      const before = history.actions.length;
      // Macro execution caches by frame identity, so each live step needs a new state.
      const player = state.players[side];
      const tick = advanceWithEvents(
        advance,
        state,
        side ? defend : word,
        side ? word : defend,
        data,
        stats,
      );
      state = tick.state;
      hits = hitHistory(state, hits, tick.events);
      if (r.audit) auditStep(r.audit, player, state.players[side]);
      r.frames++;
      if (r.limit < 100) {
        for (const a of history.actions.slice(before))
          if (a.id >= 300 && a.id < 690) r.attacks.push(a.id);
      }
      const q = state.players[1 - side];
      if (!reset) r.limit = Math.max(r.limit, q.realLimit);
      if (reset || !hitstun(q.actionId)) r.escapeAction = q.actionId;
      if (
        (!reset && q.hp <= 0) ||
        r.escapeAction !== null ||
        state.currentRound !== key.round ||
        state.matchState !== fighting
      ) {
        if (!reset && q.hp <= 0) r.outcome = 'ko';
        else if (r.escapeAction !== null) r.outcome = 'drop';
        else r.outcome = 'roundEnd';
        break;
      }
    }
  } finally {
    globalThis.pressureTap = null;
  }
  if (r.limit >= 100) r.outcome = 'limit';
  if (audit) {
    r.cycleChoices = agent.macroCounts?.[52] ?? 0;
    r.activateChoices = agent.macroCounts?.[51] ?? 0;
  }
  return r;
}

export function summarize(runs: ComboTrial[]) {
  const count: Record<string, any> = {};
  for (const r of runs) for (const id of r.attacks) count[id] = (count[id] ?? 0) + 1;
  const ranked = Object.entries(count).sort((a, b) => b[1] - a[1] || Number(a[0]) - Number(b[0]));
  const attempts = ranked.reduce((n, [, v]) => n + v, 0);
  // 出圈率按试验结局计数；出招频率另按整批试验中记录的动作次数统计。
  const limited = (r: Record<string, any>) => r.outcome === 'limit',
    rate = (k: any) => mean(runs, (r) => r.outcome === k);
  const cells = Object.fromEntries(
    ['mid', 'corner'].map((z) => {
      const cell = runs.filter((r) => r.zone === z);
      return [z, { n: cell.length, limitRate: mean(cell, limited) }];
    }),
  );
  return {
    n: runs.length,
    ...cells,
    limitRate: mean(runs, limited),
    koRate: rate('ko'),
    successRate: mean(runs, (r) => limited(r) || r.outcome === 'ko'),
    dropRate: rate('drop'),
    timeouts: runs.filter((r) => r.outcome === 'timeout').length,
    roundEnds: runs.filter((r) => r.outcome === 'roundEnd').length,
    damage: mean(runs, (r) => r.damage),
    hits: mean(runs, (r) => r.hits),
    spellFinisher: mean(runs, (r) => spell(r.finisher)),
    distinctAttacks: ranked.length,
    attacks: attempts,
    attackCounts: count,
    top5: ranked.slice(0, 5).map(([k]) => Number(k)),
    top5Share: attempts ? ranked.slice(0, 5).reduce((sum, [, v]) => sum + v, 0) / attempts : null,
  };
}

export function markdown(report: Record<string, any>) {
  return [
    '# Youmu combo benchmark',
    '',
    report.protocol,
    '',
    '| Model | Trials | 出圈 | Corner | Mid | Mean damage | Mean max hits | Early drop | KO before limit | 出圈或击杀 | Spell finish | Attack IDs | Top-5 share | Timeout / round end |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...report.models.map(
      ({ model, summary: s }: Record<string, any>) =>
        '| ' +
        [
          model,
          s.n,
          pct(s.limitRate),
          pct(s.corner.limitRate),
          pct(s.mid.limitRate),
          s.damage.toFixed(1),
          s.hits.toFixed(2),
          pct(s.dropRate),
          pct(s.koRate),
          pct(s.successRate),
          pct(s.spellFinisher),
          s.distinctAttacks,
          pct(s.top5Share),
          s.timeouts + ' / ' + s.roundEnds,
        ].join(' | ') +
        ' |',
    ),
    '',
    humanTable(report.humanBands),
    '',
  ].join('\n');
}

export async function run(
  paths: string[] = [],
  {
    save = true,
    pinned,
    audit = Boolean(pinned),
  }: { save?: boolean; pinned?: Record<string, any>[]; audit?: boolean } = {},
) {
  const [split, data] = await Promise.all([readSplit(), loadMatchData(top10)]);
  const pins =
    pinned ??
    (
      await readJson(partition('combo-benchmark-baseline.json')).catch((error) => {
        if (error.code === 'ENOENT') return null;
        throw error;
      })
    )?.snapshots;
  const samples = pins ? await collectPinned(split, data, pins) : await collect(split, data, true);
  assert.equal(samples.length, 60);
  const humanBands = await readJson(humanPath + '.json').catch((e) => {
    if (e.code === 'ENOENT') return measureHumans();
    throw e;
  });
  const report: Record<string, any> = {
    version: 1,
    horizon,
    seed: 7,
    protocol:
      '60 held-out hit confirms, three corner and three midscreen per matchup. Same snapshots for every model. Cold greedy policy, seed 7, up to 200 frames after the starter. The defender alternates direction and A/B during hitstun, then holds back. Damage and max hits include the starter and follow the original combo through KO, escape, round end or timeout. KO counts kills before limit. Drop requires a reset or observed exit from hitstun below limit. Timeout and round-end counts are unresolved trials. Attack diversity counts policy attack starts after the anchor through first reaching limit or the end of the trial, including misses. Human bands use natural positions and human defense.',
    heldSets: [...split.sets].sort(),
    heldReplays: split.benchmark.map(({ id, set, sha256 }: Record<string, any>) => ({
      id,
      set,
      sha256,
    })),
    snapshots: samples.map(({ key, meta }: Record<string, any>) => ({ ...key, ...meta })),
    models: [] as Record<string, any>[],
    humanBands,
  };
  if (audit)
    report.sourceDrift = samples.flatMap(({ key, sourceDrift }: Record<string, any>) =>
      sourceDrift ? [{ ...key, ...sourceDrift }] : [],
    );
  const custom = paths.length > 0;
  if (!custom) paths = models.map((m) => resolve(output, '../..', inferenceModelPath(m)));
  for (const path of paths) {
    const policy = await loadModel(path);
    const runs = samples.map((s: Record<string, any>) => trial(s, policy, data, { audit }));
    report.models.push({
      model: basename(path, '.json'),
      sha256: sha256(await readFile(path)),
      summary: summarize(runs),
      runs,
    });
    console.log(basename(path), runs.length, 'trials');
  }
  const out = resolve(output, 'combo-benchmark' + (custom ? '' : '-baseline'));
  if (save) {
    await writeFile(out + '.json', JSON.stringify(report, null, 2) + '\n');
    await writeFile(out + '.md', markdown(report));
  }
  return report;
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run(process.argv.slice(2));
