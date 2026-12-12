// 链路五 · 按 Elo 段回放人类妖梦对局，统计受身窗口的首个反应及后续结果。
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { readReplay, walk, loadMatchData, ids } from './pressure-engine.ts';
import { eligibleSides } from './eval-human-elo-bands.ts';
import { output, readJson, readSplit, sha256 } from '../../datasets/combo/split.ts';
import { pct } from '../../datasets/combo/openings.ts';
import { techObserver, summarize, behaviors } from './tech-windows.ts';

export const humanPath = resolve(output, '../../benchmarks/baselines/human-elo-tech-bands');
const root = fileURLToPath(
  new URL('../../../data/web-collect-rep/soku-elo-tiers/', import.meta.url),
);
export function humanTable(report: Record<string, any>) {
  return [
    '## Human air-tech reference',
    '',
    report.protocol,
    '',
    '| Elo | Replays | Techs | Catch | CH | Forced guard | Got hit (any) | Stuffed by air attack | Mean hit damage |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...report.bands.map(
      (s: Record<string, any>) =>
        '| ' +
        [
          s.elo,
          s.replays,
          s.n,
          ...['hit', 'counter', 'guard', 'gotHit', 'stuffed'].map((k) => pct(s[k])),
          s.damage?.toFixed(1),
        ].join(' | ') +
        ' |',
    ),
    '',
    '| Elo | Air A | Air B/C or skill | Air guard | Air dash/flight | Passive landing | Interrupted | Unresolved |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...report.bands.map(
      (s: Record<string, any>) =>
        '| ' +
        [s.elo, ...behaviors.map((k) => pct(s.n ? s.behaviors[k] / s.n : null))].join(' | ') +
        ' |',
    ),
    '',
  ].join('\n');
}
export async function run() {
  const [manifest, split, data] = await Promise.all([
    readJson(resolve(root, 'manifest.json')),
    readSplit(),
    loadMatchData(ids),
  ]);
  const report = {
    protocol:
      'In-band Youmu perspectives. One observation per airborne hitstun → 180/181 transition below 100 limit. First observed response and independent outcomes over the next 45 game frames, truncated at round end. Air A includes directional air melee. Passive landing requires an observed landing. Stuffed requires damage from a post-tech air melee, shot or skill. Damage is summed hit damage, averaged over all techs including misses.',
    bands: [] as Record<string, any>[],
    events: [] as Record<string, any>[],
  };
  const seen = new Set();
  for (const elo of [1800, 2000, 2300, 2500]) {
    const tier = 'elo_' + elo,
      rows = [];
    const entries = manifest.replays.filter(
      (r: Record<string, any>) => r.verified?.ok && r.tier === tier,
    );
    assert.equal(entries.length, 40);
    let excluded = 0;
    for (const r of entries) {
      assert.ok(!seen.has(r.id));
      seen.add(r.id);
      const path = resolve(root, r.file);
      if (split.overlaps({ ...r, sha256: sha256(await readFile(path)) })) {
        excluded++;
        continue;
      }
      const sides = eligibleSides(r, manifest.tierStats[tier]);
      assert.ok(sides.length);
      const obs = techObserver(sides);
      try {
        walk(await readReplay(path, r), data, obs);
      } finally {
        globalThis.pressureTap = null;
      }
      rows.push(
        ...obs.rows.map((event) => ({
          ...event,
          behavior: event.behavior ?? 'unresolved',
          replay: r.id,
          elo,
        })),
      );
    }
    // 均伤以全部受身机会为分母，包含未造成伤害的窗口。
    report.bands.push({ elo, replays: entries.length - excluded, excluded, ...summarize(rows) });
    report.events.push(...rows);
    console.log(elo, rows.length, 'techs');
  }
  await writeFile(resolve(output, 'human-elo-tech-bands.json'), JSON.stringify(report) + '\n');
  await writeFile(resolve(output, 'human-elo-tech-bands.md'), humanTable(report));
  return report;
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run();
