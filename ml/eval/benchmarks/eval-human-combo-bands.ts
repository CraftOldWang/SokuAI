// 链路六 · 按 Elo 分段统计妖梦录像中的起手、连段伤害和出圈率，作为模型评测的人类参照。
import assert from 'node:assert/strict';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { loadMatchData, ids } from './pressure-engine.ts';
import { eligibleSides } from './eval-human-elo-bands.ts';
import { scan, spell, confirmable, mean, pct, label } from '../../datasets/combo/openings.ts';
import { output, readJson, readSplit, sha256 } from '../../datasets/combo/split.ts';

export const humanPath = resolve(output, '../../benchmarks/baselines/human-elo-combo-bands');
const root = fileURLToPath(
  new URL('../../../data/web-collect-rep/soku-elo-tiers/', import.meta.url),
);
export function summarize(rows: Record<string, any>[]) {
  // 伤害和段数包含起手；出圈取防守方在这套连段中的最高 realLimit。
  const limited = (c: Record<string, any>) => c.limit >= 100;
  const cells = Object.fromEntries(
    ['corner', 'mid'].map((z) => {
      const cell = rows.filter((c) => c.zone === z);
      return [z, { n: cell.length, limitRate: mean(cell, limited) }];
    }),
  );
  return {
    n: rows.length,
    limitRate: mean(rows, limited),
    ...cells,
    damage: mean(rows, (c) => c.damage),
    hits: mean(rows, (c) => c.hits),
    oneHitDrop: mean(rows, (c) => c.hits === 1 && !limited(c)),
    spellFinisher: mean(rows, (c) => spell(c.finisher)),
  };
}

function table(title: string, first: string, rows: [string, Record<string, any>][]) {
  return [
    title,
    '',
    '| ' +
      first +
      ' | Openings | 出圈 | Corner (n) | Mid (n) | Mean damage | Mean hits | 1-hit drop | Spell finish |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...rows.map(
      ([key, s]) =>
        '| ' +
        [
          key,
          s.n,
          pct(s.limitRate),
          ...[s.corner, s.mid].map((z) => pct(z.limitRate) + ' (' + z.n + ')'),
          s.damage?.toFixed(1) ?? '—',
          s.hits?.toFixed(2) ?? '—',
          pct(s.oneHitDrop),
          pct(s.spellFinisher),
        ].join(' | ') +
        ' |',
    ),
    '',
  ].join('\n');
}
export function humanTable(report: Record<string, any>) {
  return [
    '## Human Elo combo reference bands',
    '',
    report.protocol,
    '',
    ...[
      ['all', 'All damaging hit openings'],
      ['confirmable', 'Confirmable melee and skill starters'],
    ].map(([k, title]) =>
      table(
        '### ' + title,
        'Elo',
        report.bands.map((b: Record<string, any>) => [b.elo, b[k]]),
      ),
    ),
    table(
      '### 2500 Elo starter breakdown',
      'Starter (action ID)',
      report.starters.map((s: Record<string, any>) => [label(s.id) + ' (' + s.id + ')', s]),
    ),
  ].join('\n');
}

export async function run({ save = true } = {}) {
  const [manifest, split, data] = await Promise.all([
    readJson(resolve(root, 'manifest.json')),
    readSplit(),
    loadMatchData(ids),
  ]);
  const report = {
    protocol:
      'Observed human matches. Each in-band Youmu side contributes its own openings. 出圈 uses peak defender realLimit ≥100. Corner uses defender X ≤120 or ≥1160 on the opening hit. Damage and hits include the starter. A 1-hit drop is any single hit below limit, including a round-ending hit. Spell finish uses the last damaging hit’s originating action (600–689).',
    bands: [] as Record<string, any>[],
    starters: [] as Record<string, any>[],
  };
  const seen = new Set();
  for (const elo of [1800, 2000, 2300, 2500]) {
    const tier = 'elo_' + elo,
      bounds = manifest.tierStats[tier];
    const entries = manifest.replays.filter(
      (r: Record<string, any>) => r.verified?.ok === true && r.tier === tier,
    );
    assert.equal(entries.length, 40);
    const rows = [];
    let perspectives = 0,
      excluded = 0;
    for (const r of entries) {
      assert.ok(!seen.has(r.id), r.id);
      seen.add(r.id);
      const path = resolve(root, r.file);
      if (split.overlaps(r) || split.overlaps({ bytes: (await stat(path)).size })) {
        excluded++;
        continue;
      }
      const hash = sha256(await readFile(path));
      if (split.overlaps({ ...r, sha256: hash })) {
        excluded++;
        continue;
      }
      const sides = eligibleSides(r, bounds);
      assert.ok(sides.length, r.id);
      perspectives += sides.length;
      rows.push(...(await scan(root, r, sides, data)));
    }
    const confirmed = rows.filter((c) => confirmable.has(c.starter));
    assert.ok(confirmed.length && confirmed.length <= rows.length);
    report.bands.push({
      elo,
      bounds: [bounds.rmin, bounds.rmax],
      replays: entries.length - excluded,
      excluded,
      perspectives,
      all: summarize(rows),
      confirmable: summarize(confirmed),
    });
    if (elo === 2500)
      report.starters = [...Map.groupBy(rows, (c) => c.starter)]
        .map(([id, c]) => ({ id, confirmable: confirmable.has(id), ...summarize(c) }))
        .sort((a, b) => b.n - a.n || a.id - b.id);
    console.log(elo, rows.length, 'openings;', confirmed.length, 'confirmable');
  }
  if (save) {
    await writeFile(
      resolve(output, 'human-elo-combo-bands.json'),
      JSON.stringify(report, null, 2) + '\n',
    );
    await writeFile(resolve(output, 'human-elo-combo-bands.md'), humanTable(report) + '\n');
  }
  return report;
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run();
