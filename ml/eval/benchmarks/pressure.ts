import { advanceWithEvents } from '../../../battle/events.ts';
import { hitHistory } from '../../../battle/queries/index.ts';
import type { BattleData, Side } from '../../../battle/types.ts';
// 链路六 · 在留出快照中用不同防守脚本检验妖梦策略，输出压制指标和人类参照报告。
import { inferenceModelPath } from '../model-paths.ts';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { resolve, dirname, basename } from 'node:path';
import { pathToFileURL } from 'node:url';
import { advance, loadMatchData, fighting, ids } from './pressure-engine.ts';
const { auditStep, newAudit } = await import('../audits/combat-audit.ts');
const { forkObserver, jabDirection } = await import('./pressure-branches.ts');
const { collectSnapshots, heldOutRows } =
  await import('../../datasets/snapshots/benchmark-snapshots.ts');
const { createAgent, loadModel, makeRng } = await import('../../../agents/neural/policy.ts');
const { persistentMyon, coverShots } = await import('../../../macro/mechanics/myon.ts');
const { tkTrial } = await import('./tk-exam.ts');

const { horizon, expectedSeq, scoreWindow, summary, loadHumanBands, humanTable } =
  await import('./eval-human-elo-bands.ts');
const scripts = ['guard', 'mash', 'HJ', 'BE'];
const makeAgent = (policy: Record<string, any>, data: BattleData, side: Side) =>
  createAgent(policy, {
    data,
    side,
    temp: 0,
    delayTemp: 0,
    btnTemp: 1,
    sampleBtns: false,
    rng: makeRng(7),
  });
export function trial(
  sample: Record<string, any>,
  script: string,
  policy: Record<string, any>,
  data: BattleData,
  index: number,
) {
  const { key, history, jab } = sample,
    { side } = key;
  let state = sample.snapshot;
  const obs = forkObserver(history, data, state),
    a = obs.sides[side],
    d = obs.sides[1 - side];
  const agent = makeAgent(policy, data, side);
  let hits = hitHistory(state);
  const audit = newAudit();
  const j6A: { frame: number; height: number; speedY: number; from: number }[] = [];
  let uncoveredStart = false,
    nakedCharged3A = 0;
  const recordAction = obs.tap.action;
  obs.tap.action = (ctx, p, id) => {
    if (p.id === side && id === 307 && ctx.state.matchState === fighting) {
      j6A.push({
        frame: ctx.state.frame + 1,
        height: p.positionY,
        speedY: p.speedY,
        from: p.actionId,
      });
    }
    recordAction(ctx, p, id);
  };
  const low = (key.guard >= 154 && key.guard <= 157) || key.guard >= 163;
  const beBack = key.guard === 158 || index % 2 === 1;
  let escape = null,
    writes = 0,
    drops = 0,
    pending = null,
    coverFollow = false;
  const start = state.frame,
    q0 = state.players[1 - side];
  const stats = {
    event(e: import('../../../battle/types.ts').EngineEvent) {
      obs.stats.event(e);
      // 消耗灵力只记作发令；是否接单还要观察半灵随后进入的序列。
      if (
        e.side === side &&
        e.kind === 'spiritSpent' &&
        e.actionId !== undefined &&
        expectedSeq.has(e.actionId)
      ) {
        writes++;
        pending = expectedSeq.get(e.actionId);
      }
    },
  };
  try {
    for (
      let t = 0;
      t < horizon && state.matchState === fighting && state.currentRound === key.round;
      t++
    ) {
      const p = state.players[side],
        q = state.players[1 - side];
      const back =
        q.positionX === p.positionX
          ? q.direction === 1
            ? 4
            : 8
          : q.positionX < p.positionX
            ? 4
            : 8;
      let defend = back | (low ? 2 : 0);
      if (script === 'mash') defend = jabDirection(jab.input, q, p) | (t % 2 === 0 ? 16 : 0);
      if (script === 'HJ' && !escape) defend = [0, 2, 1][t % 3];
      if (script === 'BE' && !escape) defend = (beBack ? back : 2) | (t % 2 === 0 ? 128 : 0);
      // Rollout masks may clone a one-tick branch. Observe the scored step only.
      globalThis.pressureTap = null;
      const word = agent.word(state, t, hits);
      globalThis.pressureTap = obs.tap;
      obs.setState(state);
      const before = persistentMyon(state, side)?.sequenceId,
        covered = coverShots(state, side).length > 0;
      const actionCount = a.actions.length;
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
      const now = state.players[side];
      const charged = audit.charged[304];
      auditStep(audit, p, state.players[side]);
      if (
        now.actionId === 304 &&
        (p.actionId !== 304 || (now.currentFrame < p.currentFrame && now.sequenceId === 0))
      )
        uncoveredStart = !covered && !(q.actionId >= 50 && q.actionId < 200);
      if (audit.charged[304] > charged && uncoveredStart) nakedCharged3A++;
      obs.finalizeFrame(state);
      if (pending !== null && !state.players[side].mem[2258]) {
        if (!(before === 0 && persistentMyon(state, side)?.sequenceId === pending)) drops++;
        pending = null;
      }
      if (
        covered &&
        a.actions
          .slice(actionCount)
          .some(
            (x) =>
              (x.id >= 300 && x.id < 690) ||
              (x.id >= 6 && x.id <= 8) ||
              (x.id >= 200 && x.id <= 214),
          )
      )
        coverFollow = true;
      const id = state.players[1 - side].actionId;
      if (
        !escape &&
        ((script === 'HJ' && id >= 208 && id <= 212) ||
          (script === 'BE' && [220, 222, 223, 224, 225, 226].includes(id)))
      )
        escape = state.frame;
    }
  } finally {
    globalThis.pressureTap = null;
  }
  audit.j6A = j6A.length;
  audit.lowRisingJ6A = j6A.filter(
    ({ height, speedY }) => height > 0 && height <= 40 && speedY > 0,
  ).length;
  return {
    script,
    ...(script === 'BE' ? { input: beBack ? '4DD' : '2DD' } : {}),
    ...scoreWindow(a, d, start, q0, state.players[1 - side], escape),
    writes,
    drops,
    pending: +(pending !== null),
    coverFollow,
    audit,
    j6A,
    nakedCharged3A,
  };
}

type PressureTotals = ReturnType<typeof summary>;
type Exam = ReturnType<typeof tkTrial> & { distance: number; low: boolean };
interface ModelScore {
  model: string;
  pressure: PressureTotals;
  wrong: PressureTotals;
  busy: PressureTotals;
  tk: Exam[];
  scripts: Record<string, PressureTotals>;
  runs: { sample: number; trials: ReturnType<typeof trial>[] }[];
}
interface PressureReport {
  protocol: string;
  horizon: number;
  version: number;
  seed: number;
  split: string;
  snapshots: unknown[];
  executor: Exam[];
  models: ModelScore[];
  humanBands?: Parameters<typeof humanTable>[0];
}
export function markdown(report: PressureReport) {
  const pct = (n: number | null) => (n === null ? '—' : (100 * n).toFixed(1) + '%');
  const models = report.models;
  const rows: [string, (model: ModelScore) => string | number][] = [
    ['Pressure trials', (m) => m.pressure.n],
    ['Guard crush', (m) => pct(m.pressure.crush)],
    ['Mean spirit damage', (m) => m.pressure.spiritDamage?.toFixed(1) ?? '—'],
    ['Hit conversion', (m) => pct(m.pressure.hit)],
    ['Counter hit', (m) => pct(m.pressure.counter)],
    ['Escape caught / activated', (m) => m.pressure.catches + '/' + m.pressure.activated],
    ['Escape catch rate', (m) => pct(m.pressure.catchRate)],
    ['Stuffed before next contact', (m) => pct(m.pressure.stuffed)],
    ['Whiff rate', (m) => pct(m.pressure.whiffRate)],
    ['Distinct attack IDs', (m) => m.pressure.moves.length],
    ['Wrong-block follow-up hit', (m) => pct(m.wrong.confirmHit)],
    ['Wrong-block follow-up block', (m) => pct(m.wrong.confirmBlock)],
    ['Wrong-block follow-up hit or block', (m) => pct(m.wrong.confirm)],
    ['Wrong-block 22B use', (m) => pct(m.wrong.used22B)],
    [
      'Wrong-block mean defender spirit / HP delta',
      (m) => m.wrong.spiritDelta?.toFixed(1) + ' / ' + m.wrong.hpDelta?.toFixed(1),
    ],
    ['Dropped / issued Myon commands', (m) => m.busy.drops + '/' + m.busy.writes],
    ['Wasted spirit', (m) => 200 * m.busy.drops],
    ['Follow-up under 2C cover', (m) => pct(m.busy.coverFollow)],
    ['Fast policy HJ → j.6A', (m) => m.tk.filter((t) => t.fast).length + '/' + m.tk.length],
  ];
  return [
    '# Top-10 pressure benchmark',
    '',
    report.protocol,
    '',
    '| Metric | ' + models.map((m) => m.model).join(' | ') + ' |',
    '|---|' + models.map(() => '---:').join('|') + '|',
    ...rows.map(([label, get]) => '| ' + [label, ...models.map(get)].join(' | ') + ' |'),
    '',
    ...(report.humanBands ? [humanTable(report.humanBands), ''] : []),
    ...report.executor.map(
      (t) =>
        (t.low ? 'Crouch' : 'Stand') +
        ' guard at ' +
        t.distance +
        ' px, 307 on F' +
        t.attack +
        ', Y=' +
        t.height +
        ', ' +
        (t.guard ? 'advantage +' + t.advantage : 'whiff') +
        '.',
    ),
    '',
  ].join('\n');
}

export async function run({
  root = resolve('data/web-collect-rep/soku-top10-high'),
  out = resolve('output/analysis/pressure-benchmark-baseline'),
  paths = ['youmu_ppo_macro_v1_final', 'youmu_bc_allchar_macro_v2'].map((n) =>
    resolve(inferenceModelPath(n)),
  ),
  baselinePath,
  humanBandsPath,
}: {
  root?: string;
  out?: string;
  paths?: string[];
  baselinePath?: string;
  humanBandsPath?: string;
} = {}) {
  const manifest = JSON.parse(await readFile(resolve(root, 'manifest.json'), 'utf8'));
  const legacy = ['youmu-mirror-macro-v2', 'youmu-allchar-macro-v1'].map((n) =>
    resolve('output/ml-data', n, 'meta.json'),
  );
  const { rows, snapshotKeys } = await heldOutRows(root, manifest, legacy, baselinePath);
  const data = await loadMatchData(ids);
  const samples = await collectSnapshots(root, rows, data, snapshotKeys);
  const report: PressureReport = {
    version: 1,
    horizon,
    seed: 7,
    protocol:
      'Greedy, cold recurrent state at each snapshot. Each of 40 pressure positions runs all four scripts for 90 frames. Two positions per matchup and zone. Mash uses the earliest active hitbox among five directional A inputs tested at the snapshot. Wrong-block and active ground 2C trials use hold guard. Whiffs count moves started in the first 45 frames with no attributed hit or block by frame 90. Spirit damage counts block events. Deltas are final minus initial defender resources.',
    split: snapshotKeys
      ? 'Held-out sets and ordered snapshots pinned to the benchmark baseline.'
      : 'Lowest SHA-256 ranks of complete sets per matchup (ceil of 25%), union across matchups. Excludes sets overlapping legacy BC replay hashes.',
    snapshots: samples.map((s: Record<string, any>) => s.key),
    executor: [],
    models: [],
  };
  for (const distance of [60, 110, 185])
    for (const low of [false, true])
      report.executor.push({ distance, low, ...tkTrial(data, { distance, low }) });
  for (const path of paths) {
    const policy = await loadModel(path);
    const runs = samples.map((s: Record<string, any>, i: number) => ({
      sample: i,
      trials: (['mid', 'corner'].includes(s.key.kind) ? scripts : ['guard']).map((sc) =>
        trial(s, sc, policy, data, i),
      ),
    }));
    const exam = (kind: string[]) =>
      runs.filter((r) => kind.includes(samples[r.sample].key.kind)).flatMap((r) => r.trials);
    const pressure = exam(['mid', 'corner']);
    const tk = report.executor.map(({ distance, low }: { distance: number; low: boolean }) => {
      const agent = makeAgent(policy, data, 0);
      return { distance, low, ...tkTrial(data, { distance, low, policyWord: agent.word }) };
    });
    report.models.push({
      model: basename(path, '.json'),
      pressure: summary(pressure),
      scripts: Object.fromEntries(
        scripts.map((sc) => [
          sc,
          summary(pressure.filter((t: Record<string, any>) => t.script === sc)),
        ]),
      ),
      wrong: summary(exam(['wrong'])),
      busy: summary(exam(['busy'])),
      tk,
      runs,
    });
  }
  const humanBands = await loadHumanBands(humanBandsPath);
  if (humanBands) report.humanBands = humanBands;
  const md = markdown(report);
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out + '.json', JSON.stringify(report, null, 2) + '\n');
  await writeFile(out + '.md', md);
  console.log(md);
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const args = process.argv.slice(2),
    paths = [];
  let humanBandsPath;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--human-bands') {
      humanBandsPath = args[++i];
      if (!humanBandsPath) throw Error('--human-bands requires a JSON path');
    } else paths.push(resolve(args[i]));
  }
  await run({
    humanBandsPath,
    ...(paths.length ? { paths, out: resolve('output/analysis/pressure-benchmark') } : {}),
  });
}
