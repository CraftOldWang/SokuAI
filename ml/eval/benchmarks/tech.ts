import { advanceWithEvents } from '../../../battle/events.ts';
import { hitHistory } from '../../../battle/queries/index.ts';
import type { BattleData, PlayerState } from '../../../battle/types.ts';
// 链路五 · 从受身快照运行模型与脚本对手，按首次受身后的响应和伤害生成专项报告。
import { inferenceModelPath } from '../model-paths.ts';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { advance, fighting, loadMatchData, ids } from './pressure-engine.ts';
import { output, readJson, readSplit, sha256 } from '../../datasets/combo/split.ts';
import { unpack } from '../../datasets/combo/extract-combo-snapshots.ts';
import { pct } from '../../datasets/combo/openings.ts';
import { collect } from '../../datasets/snapshots/extract-specialist-snapshots.ts';
import { techObserver, summarize } from './tech-windows.ts';
import { responses, techDefense } from '../../../scenarios/drills/specialist-drill.ts';
import { humanTable, humanPath, run as measureHumans } from './eval-human-tech-bands.ts';
const { createAgent, loadModel, makeRng } = await import('../../../agents/neural/policy.ts');

const models = [
  'youmu_bc_top10_high1000_v3',
  'youmu_ppo_macro_v1_final',
  'youmu_ppo_macro_v3_press1_final',
  'youmu_ppo_macro_v3_combo1_final',
];
export function trial(
  record: Record<string, any>,
  policy: Record<string, any>,
  data: BattleData,
  response: (typeof responses)[number],
  forward: boolean,
) {
  let {
    state,
    key: { side, round },
  } = unpack(record);
  const agent = createAgent(policy, {
    side,
    data,
    temp: 0,
    delayTemp: 0,
    btnTemp: 1,
    sampleBtns: false,
    rng: makeRng(7),
  });
  const defend = techDefense({ rng: makeRng(record.frame + 7), response, forward });
  const obs = techObserver([side]);
  const anchor = state.frame;
  let hits = hitHistory(state);
  // 受身前已被续段打中的机会也纳入总试验数，计算均伤时保留零值。
  let denied = false;
  const stats = {
    event(e: import('../../../battle/types.ts').EngineEvent) {
      if (e.side === side && e.kind === 'comboHit' && e.amount > 0 && !obs.rows.length)
        denied = true;
      obs.stats.event(e);
    },
  };
  try {
    while (
      state.frame - anchor < 90 &&
      state.matchState === fighting &&
      state.currentRound === round &&
      state.players.every((p: PlayerState) => p.hp > 0)
    ) {
      globalThis.pressureTap = null;
      const a = agent.word(state, state.frame - anchor, hits),
        b = defend(state, side ? 0 : 1);
      obs.setState(state);
      globalThis.pressureTap = obs.tap;
      const tick = advanceWithEvents(advance, state, side ? b : a, side ? a : b, data, stats);
      state = tick.state;
      hits = hitHistory(state, hits, tick.events);
      obs.finalizeFrame(state);
      if (obs.rows[0]?.frames === 45) break;
      // A second combo can lead to another tech. Only score the anchored opportunity.
      if (
        !obs.rows.length &&
        (denied ||
          state.players[1 - side].actionId < 50 ||
          state.players[1 - side].actionId >= 150 ||
          state.players[1 - side].realLimit >= 100)
      )
        break;
    }
  } finally {
    globalThis.pressureTap = null;
  }
  const event = obs.rows[0];
  return {
    anchor,
    replay: record.replay,
    opponent: record.opponent,
    response,
    forward,
    elapsed: state.frame - anchor,
    observedTech: !!event,
    ...(event ?? {
      side,
      hit: false,
      counter: false,
      guard: false,
      gotHit: false,
      stuffed: false,
      limit100: false,
      damage: 0,
      attacks: [] as number[],
      behavior: null,
    }),
  };
}
export function markdown(r: Record<string, any>) {
  return [
    '# Held-out tech-catch benchmark',
    '',
    r.protocol,
    '',
    '| Model | Trials | Teched | Catch | CH | Forced guard | Stuffed | Limit 100 | Mean hit damage | Attack IDs |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...r.models.map(
      ({ model, summary: s, teched }: Record<string, any>) =>
        '| ' +
        [
          model,
          s.n,
          teched,
          ...['hit', 'counter', 'guard', 'stuffed', 'limit100'].map((k) => pct(s[k])),
          s.damage.toFixed(1),
          s.distinctAttackIds.length,
        ].join(' | ') +
        ' |',
    ),
    '',
    humanTable(r.humanBands),
  ].join('\n');
}
export async function run({
  modelPaths = models.map((model) => resolve(output, '../..', inferenceModelPath(model))),
  out = resolve(output, 'tech-catch-benchmark-baseline'),
} = {}) {
  const [split, data] = await Promise.all([readSplit(), loadMatchData(ids)]);
  const pool = await collect(split, data, true);
  const report: Record<string, any> = {
    protocol:
      'Three scripted responses per anchor. Tech direction alternates between anchors within each matchup and stays fixed across responses and policies. The defender techs on the first legal frame, then pulses neutral air A, B/C or holds back. The policy starts cold and greedy. Score the first observed tech over the next 45 frames, within 90 frames of reset. Rates and mean hit damage use all trials, including zero for denied techs. Attack IDs count observed post-tech Youmu attack starts, including misses.',
    heldSets: [...split.sets].sort(),
    heldReplays: split.benchmark.map(({ id, set, sha256 }: Record<string, any>) => ({
      id,
      set,
      sha256,
    })),
    snapshots: pool.snapshots.map((r) => {
      const { key, state } = unpack(r),
        q = state.players[1 - key.side];
      return {
        ...key,
        untech: q.untech,
        realLimit: q.realLimit,
        action: q.actionId,
        y: q.positionY,
      };
    }),
    models: [] as Record<string, any>[],
  };
  for (const path of modelPaths) {
    const model = basename(path, '.json'),
      policy = await loadModel(path);
    const runs = [...Map.groupBy(pool.snapshots, (r) => r.opponent).values()].flatMap((cell) =>
      cell.flatMap((r, i) =>
        responses.map((response) => trial(r, policy, data, response, i % 2 === 0)),
      ),
    );
    assert.ok(runs.length >= 90 && runs.length <= 120);
    report.models.push({
      model,
      sha256: sha256(await readFile(path)),
      summary: summarize(runs),
      teched: runs.filter((r) => r.observedTech).length,
      byResponse: Object.fromEntries(
        responses.map((k) => [k, summarize(runs.filter((r) => r.response === k))]),
      ),
      runs,
    });
    console.log(basename(path), runs.length, 'trials');
  }
  report.humanBands = await readJson(humanPath + '.json').catch((e) => {
    if (e.code === 'ENOENT') return measureHumans();
    throw e;
  });
  await writeFile(out + '.json', JSON.stringify(report) + '\n');
  await writeFile(out + '.md', markdown(report));
  return report;
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run();
