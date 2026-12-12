// 链路五 · 回放人类与模型对局，按组统计妖梦的灵力和飞行消耗，输出 JSON 明细与 Markdown 对照表。
import assert from 'node:assert/strict';
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ids,
  initialize,
  loadMatchData,
  readReplay,
  stepper,
} from './pressure/pressure-engine.mjs';
import { eligibleSides } from './pressure/eval-human-elo-bands.mjs';
import { parseReplayBinary } from '../ml/replay-io.mjs';
import { spiritObserver, spiritSummary } from '../ml/spirit-economy.mjs';

const output = fileURLToPath(new URL('../output/', import.meta.url));
const corpus = resolve(output, '../data/web-collect-rep/soku-elo-tiers');
const manifest = JSON.parse(await readFile(resolve(corpus, 'manifest.json'), 'utf8'));
const data = await loadMatchData(ids);
const rows = [],
  groups = [];

function measure(group, file, replay, sides) {
  assert.ok(
    sides.length && sides.every((i) => [replay.player1, replay.player2][i].character.id === 5),
  );
  const obs = spiritObserver(sides);
  const state = initialize(replay, data, {});
  const step = stepper(state, data, obs);
  while (state.inputIndex < replay.frameCount && state.matchState !== 5) {
    if (state.frame > replay.frameCount + 10000) throw Error('Stalled replay: ' + file);
    obs.before(state);
    step(replay.player1.inputWords[state.inputIndex], replay.player2.inputWords[state.inputIndex]);
    obs.after(state);
  }
  assert.ok(obs.counts.fightingFrames, file);
  rows.push({ group, file, sides, ...spiritSummary([obs.counts]) });
}

function summarize(group, matches) {
  groups.push({ group, matches: matches.length, ...spiritSummary(matches) });
  console.log(group, matches.length);
}

// 人类录像只取该分段内的妖梦视角，镜像可计双方；模型展示录像固定取一号位。
const seen = new Set();
for (const elo of [1800, 2000, 2300, 2500]) {
  const tier = 'elo_' + elo,
    group = 'Human ' + elo;
  const entries = manifest.replays.filter((r) => r.tier === tier);
  assert.equal(entries.length, 40);
  for (const r of entries) {
    assert.ok(!seen.has(r.id));
    seen.add(r.id);
    measure(
      group,
      r.file,
      await readReplay(resolve(corpus, r.file), r),
      eligibleSides(r, manifest.tierStats[tier]),
    );
  }
  summarize(
    group,
    rows.filter((r) => r.group === group),
  );
}
summarize('Human all', rows);
const files = await readdir(resolve(output, '../showcases'));
for (const id of [15, 17, 19, 20, 21, 22]) {
  const found = files.filter((f) => f.startsWith(id + '_') && f.endsWith('.rep'));
  assert.equal(found.length, 1);
  const group = 'AI ' + id;
  measure(
    group,
    found[0],
    parseReplayBinary(await readFile(resolve(output, '../showcases', found[0]))),
    [0],
  );
  summarize(group, rows.slice(-1));
}
summarize(
  'AI showcase',
  rows.filter((r) => r.group.startsWith('AI ')),
);
const protocol =
  '每场录像为一场比赛。真人只取档内妖梦（镜像若双方符合则合计），AI 只取 P1。按战斗帧开始时的状态计数，比例按总角色帧加权。低灵 ≤200，空灵 ≤0，飞行 actionId=214。飞行耗灵累计进入、持续及离开飞行的帧内正向灵力降幅。自身破防按引擎 guardCrush 受害侧事件计数。';
const report = { protocol, groups, rows };
const headers = [
  '组别',
  '场数',
  '战斗角色帧',
  '低灵',
  '空灵',
  '飞行',
  '飞行耗灵',
  '场均飞行耗灵',
  '自身破防',
];
const table = groups.map((r) => [
  r.group,
  r.matches,
  r.fightingFrames,
  ...[r.lowSpiritShare, r.zeroSpiritShare, r.flightFrameShare].map(
    (x) => (100 * x).toFixed(3) + '%',
  ),
  r.flightSpiritSpent,
  r.flightSpiritSpentPerMatch.toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
    useGrouping: false,
  }),
  r.selfGuardCrushes,
]);
const md = [
  '# 妖梦灵力与飞行经济',
  '',
  protocol,
  '',
  ...[headers, headers.map(() => '---'), ...table].map((row) => '| ' + row.join(' | ') + ' |'),
  '',
].join('\n');
const base = resolve(output, 'analysis', 'spirit-economy-audit');
await mkdir(resolve(output, 'analysis'), { recursive: true });
await writeFile(base + '.json', JSON.stringify(report, null, 2) + '\n');
await writeFile(base + '.md', md);
