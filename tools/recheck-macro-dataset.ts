/** 按当前检查逻辑读取既有宏数据，结果另存，保留原导出记录。 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { createLayout } from '../features/index.ts';
import { inspectDatasetHealth } from '../ml/datasets/health.ts';

const { values: v } = parseArgs({
  options: { dataset: { type: 'string' }, out: { type: 'string' } },
});
if (!v.dataset || !v.out) throw Error('Expected --dataset folder --out new-report.json');
const m = JSON.parse(readFileSync(join(v.dataset, 'meta.json'), 'utf8'));
const layout = createLayout(m.blockIds, m.layoutFingerprint);
const report = await inspectDatasetHealth(
  v.dataset,
  layout,
  m.totalMacroSteps,
  m.reachability,
  m.compact ? undefined : { self: m.selfDim, env: m.envDim },
  m.rawNonfiniteBeforeSanitization,
  new Set<number>(m.episodes.map((ep: { oppChar: number }) => ep.oppChar)),
  {
    characterId: m.charId ?? 5,
    selectionManifestSha256: m.selectionManifestSha256,
    totalReplays: m.totalReplays,
  },
);
writeFileSync(v.out, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
console.log(v.dataset, report.rows, report.max_abs_dense, report.passed);
if (!report.passed) process.exitCode = 1;
