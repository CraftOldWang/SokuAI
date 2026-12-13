import { exclusionPath as partition } from '../../../scenarios/snapshots/provenance.ts';
import type { BattleData } from '../../../battle/types.ts';
// 链路五 · 从现代和经典高手录像构建分角色基线，保存逐场分位数、合并指标及来源摘要。
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile, rename } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  loadFence,
  candidates,
  stratified,
  names,
  out,
  excluded,
  sha,
  root,
} from './replay-selection.ts';
import { withWorkers } from './worker-pool.ts';
import { baseline } from './statistics.ts';
export async function save(path: string, data: string) {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path + '.partial', data);
  await rename(path + '.partial', path);
}
export const show = (x: number | null | undefined) =>
  x == null ? '—' : x.toFixed(x !== 0 && Math.abs(x) < 0.1 ? 4 : 2);
export async function extract() {
  return withWorkers(async (map) => {
    const fence = await loadFence(),
      pool = await candidates(fence),
      selected: Record<string, any> = {},
      rejected = [],
      seen = new Map(),
      cache = new Map(),
      queues = [];
    for (const c of Object.keys(names).map(Number)) {
      selected[c] = [];
      for (const type of ['modern', 'classic'] as const) {
        queues.push({
          type,
          c,
          goal: c === 5 ? 150 : 50,
          ok: 0,
          rows: stratified(pool[type], c),
          next: 0,
        });
      }
    }
    while (queues.some((q) => q.ok < q.goal && q.next < q.rows.length)) {
      const tasks: Record<string, any>[] = [],
        pending = [];
      for (const q of queues) {
        const needed = Math.min(4, q.goal - q.ok);
        for (let n = 0; n < needed && q.next < q.rows.length; n++) {
          const { row, side, opp } = q.rows[q.next++];
          pending.push({ q, row, side, opp });
          if (!cache.has(row.file) && !tasks.some((t) => t.row.file === row.file))
            tasks.push({ type: 'human', row });
        }
      }
      const results = await map(tasks);
      tasks.forEach((t, i) => cache.set(t.row.file, results[i]));
      for (const { q, row, side, opp } of pending) {
        const { result, digest, reject } = cache.get(row.file);
        const reason =
          reject ||
          ((seen.has(digest) && seen.get(digest) !== row.file) ||
          selected[q.c].some((r: Record<string, any>) => r.sha256 === digest)
            ? 'duplicate'
            : null);
        if (reason) {
          rejected.push({ id: row.id, file: row.file, reason, sha256: digest });
          continue;
        }
        assert.ok(digest && !excluded({ ...row, sha256: digest }, fence));
        seen.set(digest, row.file);
        q.ok++;
        selected[q.c].push({
          id: row.id,
          file: row.file,
          source: row.source,
          set: row.set ?? null,
          rating: row.ratings?.[side] ?? null,
          bytes: row.bytes,
          sha256: digest,
          side,
          opponent: opp,
          score: result.score,
          frameCount: result.consumed,
          metrics: result.sides[side],
        });
      }
      console.log('accepted', queues.map((q) => q.ok).join('/'));
    }
    const characters: Record<string, any> = {},
      provenance: Record<string, any> = {};
    for (const [char, rows] of Object.entries(selected)) {
      assert.equal(rows.length, +char === 5 ? 300 : 100);
      characters[char] = baseline(rows.map((x: Record<string, any>) => x.metrics));
      provenance[char] = rows.map(({ metrics, ...p }: Record<string, any>) => p);
    }
    const inputs = [
      'ml/eval/coach/combat-metrics.ts',
      'ml/eval/coach/combo-opportunities.ts',
      'battle/queries/combo-opportunities.ts',
      'ml/eval/coach/combo-statistics.ts',
      'ml/eval/coach/statistics.ts',
      'battle/events.ts',
      'battle/queries/tech.ts',
      'ml/eval/coach/replay-selection.ts',
      'ml/datasets/snapshots/replay-filter.ts',
      'battle/instrumentation.ts',
      partition('held-out-replays.json'),
      partition('pressure-benchmark-baseline.json'),
      partition('combo-benchmark-baseline.json'),
      ...new Set(fence.modern.map((r) => 'data/web-collect-rep/' + r.source + '/manifest.json')),
    ];
    // 固定来源清单的内容摘要，便于回查本次基线对应的录像选择。
    const metadataSHA256 = Object.fromEntries(
      await Promise.all(
        inputs.map(async (path) => [path, sha(await readFile(resolve(root, path)))]),
      ),
    );
    const result = {
      version: 1,
      protocol:
        'Per replay quantiles exclude zero denominators. Pooled rates are opportunity weighted. Combo buckets use completed opportunities with separate censor counts and 95% Wilson intervals for rates. Modern and classic supply half of each character sample. Classic ratings are unknown. One file may supply different characters, once per character.',
      characters,
      audit: {
        heldOutOverlap: Object.values(provenance)
          .flat()
          .filter((p) => excluded(p, fence)).length,
        pinnedSets: [...fence.sets],
        pinnedIds: [...fence.ids],
        pinnedSizes: [...fence.sizes],
        pinnedSHA256: [...fence.hashes],
        metadataSHA256,
        screening: pool.screening,
        archiveFiles: pool.archiveFiles,
        tutorialExcluded: pool.tutorialExcluded,
        modernCandidates: pool.modern.length,
        classicHeaderCandidates: pool.classic.length,
        uniquePayloads: seen.size,
        rejected,
        selection:
          'Fixed SHA-256 filename order. Classic probes first 12000 eligible filenames. Alternate opponent strata and prefer distinct sets/folders. Modern verified perspective Elo >=2300. Parser pass, both sides have attacks and varied inputs, engine score reaches two.',
        provenance,
      },
    };
    assert.equal(result.audit.heldOutOverlap, 0);
    await save(join(out, 'human-pro-baseline.json'), JSON.stringify(result) + '\n');
    await save(join(out, 'human-pro-baseline.md'), humanMarkdown(result));
    return result;
  });
}
export function humanMarkdown(result: Record<string, any>) {
  const { characters, audit } = result;
  const md = [
    '# Human pro baseline',
    '',
    result.protocol,
    '',
    audit.uniquePayloads +
      ' distinct payloads. Held-out overlap ' +
      audit.heldOutOverlap +
      '. Excluded all ' +
      audit.tutorialExcluded +
      ' replay paths in the wiki/tutorial subtree.',
    '',
    '| Character | Replays | 2DD / 100 guards | Post-guard 28 % | Single-hit % | Standoff % |',
    '|---|---:|---:|---:|---:|---:|',
  ];
  for (const [id, r] of Object.entries<Record<string, any>>(characters))
    md.push(
      '| ' +
        [
          names[Number(id)],
          r.matches,
          ...['BE', 'hj28', 'singles', 'standoff'].map((k) => show(r.pooled[k].value)),
        ].join(' | ') +
        ' |',
    );
  md.push(
    '',
    'Standoff counts an entire uninterrupted interval of at least 90 fighting frames at 200–600px without hit or block by either side. Blockstring gaps count frames after guard release. Post-guard HJ uses a gap of at least eight frames, with a high-jump entry in its first 30 frames. The 28 column additionally requires a down-to-up motion without D on the jump frame.',
    '',
    'The charge, cast and crush frequency rows use events per 1,000 fighting frames. Spell outcomes and combo conversions use percentages. Clone duration and net HP use frames and HP per cast. Starter damage uses HP per opening. A dash denotes zero opportunities.',
    '',
  );
  for (const [id, b] of Object.entries<Record<string, any>>(characters)) {
    const rows = audit.provenance[id];
    md.push(
      '## ' + names[Number(id)],
      '',
      rows.length +
        ' replays, ' +
        b.frames +
        ' fighting frames and ' +
        new Set(rows.map((r: Record<string, any>) => r.opponent)).size +
        ' opponents.',
      '',
      '| Metric | Pooled (n/d) | Mean | P10 | P25 | P50 | P75 | P90 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|',
    );
    for (const [k, v] of Object.entries<Record<string, any>>(b.pooled)) {
      md.push(
        '| ' +
          k +
          ' | ' +
          show(v.value) +
          ' (' +
          v.n +
          '/' +
          v.d +
          ') | ' +
          ['mean', 'P10', 'P25', 'P50', 'P75', 'P90']
            .map((q) => show(b.bands[k]?.[q]))
            .join(' | ') +
          ' |',
      );
    }
    md.push('');
  }
  return md.join('\n');
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  await extract();
