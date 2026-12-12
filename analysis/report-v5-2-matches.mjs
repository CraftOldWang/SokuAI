// 链路五 · 汇总 V5.2 各套件的整场和回合成绩，附上现有的实时局面评测结果，写出评测报告。
import assert from 'node:assert/strict';
import { readFile, readdir, rename, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const root = 'output/analysis/v5-2-youmu';
const runtimeHash = 'c4fb1539b9da15b58d8cb63f2431130670df0ccc12b25da6ad2abca4967d3ba4';
const controls = ['v44', 'v51', 'v52'];
const counts = {
  normal: 50,
  legacy: 160,
  standard20: 100,
  mirror: 10,
  direct44: 10,
  iku: 10,
  style: 50,
};
const labels = {
  normal: 'V3.3 Normal',
  legacy: 'Pooled legacy rivals',
  standard20: 'Standard · 20 characters',
  mirror: 'Mirror vs V5.1 U420',
  direct44: 'Mirror vs V4.4 U480',
  iku: 'Iku God AI',
  style: 'Defense styles',
};
const data = Object.fromEntries(controls.map((id) => [id, new Map()]));
const archived = {};
const files = [];
for (const f of (await readdir(root))
  .filter((f) => /^matches-(v44|v51|v52)-.*\.json$/.test(f))
  .sort()) {
  const doc = JSON.parse(await readFile(join(root, f), 'utf8'));
  if (doc.seeds) continue;
  if (f === 'matches-' + doc.id + '-legacy.json') archived[doc.id] = doc.rows;
  // 运行时摘要须与当前版本一致，避免把不同宏执行规则下的成绩合并。
  if (doc.macroRuntimeSha256 !== runtimeHash) continue;
  const accepted = doc.rows;
  if (!accepted.length) continue;
  files.push(f);
  for (const r of accepted) {
    assert.equal(r.id, doc.id);
    assert.equal(r.hashes[0], doc.modelSha256);
    const key = [r.suite, r.key, r.seed].join('|');
    assert.ok(r.source.startsWith(root + '/eval-tapes-wide/'));
    if (r.stop !== 'match-complete') {
      const tape = JSON.parse(await readFile(r.source, 'utf8'));
      if (tape.extension) r.extension = tape.extension;
    }
    const rows = data[r.id];
    if (rows.has(key)) assert.deepEqual(r, rows.get(key));
    rows.set(key, r);
  }
}
function bouts(id, suite, key) {
  return [...data[id].values()].filter((r) => r.suite === suite && (!key || r.key === key));
}
function score(rows) {
  if (!rows.length) return '—';
  const wins = rows.filter((r) => r.stop === 'match-complete' && r.score[0] === 2).length;
  const caps = rows.filter((r) => r.stop !== 'match-complete').length;
  return wins + '/' + rows.length + (caps ? ' (' + caps + ' capped)' : '');
}
function roundScore(rows) {
  return !rows.length
    ? '—'
    : rows.reduce((t, r) => [t[0] + r.score[0], t[1] + r.score[1]], [0, 0]).join('–');
}
const lines = [
  '# V5.2 Youmu evaluation',
  '',
  '## Matched BO3 results',
  '',
  'Each cell counts Youmu set wins over scheduled BO3s. A capped set has no winner. Youmu occupies P1 for all three checkpoints.',
  '',
  '| Suite | V4.4 U480 | V5.1 U420 | V5.2 final | V5.2-only / U420-only wins | V5.2-only / U480-only wins |',
  '|---|---:|---:|---:|---:|---:|',
];
const deliverables = [
  ['Training audit', 'training-audit-u200.json'],
  ['AI Coach audit', 'coach-v5-2-report.md'],
  ['Dataset mask repair', 'dataset-mask-repair.json'],
  ['BC deployment parity', 'bc-parity-extended.json'],
  ['PPO deployment parity', 'ppo-parity-extended.json'],
  ['Model integrity', 'integrity-after.json'],
  ['Native streaming parity', 'native-stream-parity.json'],
  ['Guard diagnostic', 'eval-guard-diagnostic.json'],
  ['Checkpoint comparison', 'best-checkpoint-comparison.json'],
];
const present = new Set(await readdir(root));
lines.splice(
  2,
  0,
  deliverables
    .filter(([, file]) => present.has(file))
    .map(([name, file]) => '[' + name + '](' + file + ')')
    .join(' · '),
  '',
);
for (const [s, count] of Object.entries(counts)) {
  const results = controls.map((id) => bouts(id, s));
  for (const r of results) assert.ok(r.length === 0 || r.length === count, s + ' incomplete');
  const pairs = { v51: { gain: 0, loss: 0, caps: 0 }, v44: { gain: 0, loss: 0, caps: 0 } };
  if (results[2].length)
    for (const r of results[2]) {
      for (const id of controls.slice(0, 2)) {
        const b = data[id].get([s, r.key, r.seed].join('|'));
        if (!b) continue;
        assert.deepEqual([b.decks, b.hashes[1]], [r.decks, r.hashes[1]], s + ' ' + r.key);
        const p = pairs[id];
        if (b.stop !== 'match-complete' || r.stop !== 'match-complete') {
          p.caps++;
          continue;
        }
        p.gain += Number(r.score[0] === 2 && b.score[0] !== 2);
        p.loss += Number(r.score[0] !== 2 && b.score[0] === 2);
      }
    }
  const paired = ['v51', 'v44'].map((id) => {
    const p = pairs[id];
    return results[2].length && bouts(id, s).length
      ? p.gain + ' / ' + p.loss + (p.caps ? ' (' + p.caps + ' capped pairs)' : '')
      : '—';
  });
  lines.push('| ' + [labels[s], ...results.map(score), ...paired].join(' | ') + ' |');
}
for (const s of ['normal', 'style', 'standard20', 'legacy']) {
  lines.push(
    '',
    '## ' + labels[s] + ' by opponent',
    '',
    '| Opponent | V4.4 U480 | V5.1 U420 | V5.2 final | U420 rounds | V5.2 rounds |',
    '|---|---:|---:|---:|---:|---:|',
  );
  const keys = new Set(controls.flatMap((id) => bouts(id, s).map((r) => r.key)));
  for (const key of [...keys].sort()) {
    const m = controls.map((id) => bouts(id, s, key));
    lines.push(
      '| ' + [key, ...m.map(score), roundScore(m[1]), roundScore(m[2])].join(' | ') + ' |',
    );
  }
}
lines.push(
  '',
  '## Legacy strength by generation',
  '',
  '| Rival pool | V4.4 U480 | V5.1 U420 | V5.2 final |',
  '|---|---:|---:|---:|',
);
for (const [prefix, label] of [
  ['v2-', 'V2 · archived boss'],
  ['v3-', 'V3 Specialist'],
  ['v31-', 'V3.1 Human-Like'],
])
  lines.push(
    '| ' +
      [
        label,
        ...controls.map((id) => score(bouts(id, 'legacy').filter((r) => r.key.startsWith(prefix)))),
      ].join(' | ') +
      ' |',
  );
lines.push(
  '',
  '## Protocol and historical scores',
  '',
  'The pooled legacy suite uses the archived V2 boss (60 sets), V3 Specialist (50) and V3.1 Human-Like (50) with the original seeds, temperatures, caps and deck arrays. All legacy opponent decks occurred in verified ≥2300 play. Archived U480 and U420 won 116/160 and 132/160, respectively. The main table uses the fixed macro runtime for live legacy matches.',
  '',
  'Standard uses five seeded BO3s per character against its canonical Lua main script. The historical Standard 100 used six opponent characters and included opposing decks with no ≥2300 witness in the audited corpus. Historical U480 and U420 won 71/100 and 65/100. Iku God uses the verified modern Iku deck for all checkpoints. The historical script deck produced 0/10 for U480 and 2/10 for U420.',
  '',
  'Normal uses the five frozen V3.3 policies and seeds 1–10. All three candidates use the same widened defense-plan wait implementation, including the older controls. Every current score comes from a fresh live BO3 or its matching runtime-pinned receipt. The style suite overlays each of the four defense responses and the adaptive switcher onto the same hard Lua Youmu controller with seeds 1–10.',
  '',
  'Youmu macro runtime SHA-256 was `' + runtimeHash + '`.',
  '',
  '## Historical replay benchmark aggregates',
  '',
  '| Metric | V4.4 U480 | V5.1 U420 | V5.2 final |',
  '|---|---:|---:|---:|',
  '| Pressure 80 · mean spirit damage | 54.31 | 76.94 | Unmeasured |',
  '| Pressure · guard crush | 6.25% | 1.25% | Unmeasured |',
  '| Pressure · hit | 47.50% | 51.88% | Unmeasured |',
  '| Combo 60 · Limit 100 | 25.00% | 21.67% | Unmeasured |',
  '| Combo · mean damage | 1404.37 | 1308.23 | Unmeasured |',
  '| Tech Catch 120 · hits | 30/120 | 29/120 | Unmeasured |',
  '| Tech Catch 120 · clean punish | 29/120 | 28/120 | Unmeasured |',
  '',
  'The stock evaluators reconstruct trial states by resolving protected held-out replay identities. Archived reports contain scores and keys. Reproducing these three suites under Round 2 restrictions requires an identity-free pack of the original states and observer histories. [Historical aggregate scores](../ppo-macro-v5-1-report.md)',
  '',
  '## Match receipts',
  '',
  ...files.map((f) => '- [' + f + '](' + f + ')'),
  '',
  'The match files give the checkpoint hashes, source receipt, decks, seed, score and cap status for each scheduled BO3. [Deck provenance](../../../benchmarks/manifests/deck-audit.json)',
);
lines.push(
  '',
  'A separate legacy deck test requested a protected baseline and a broad replay manifest concurrently. The guard rejected the baseline before opening it. The sibling metadata read may have completed and parsed before the subprocess exited. The rejected test returned no identifiers, selected no sources, and supplied no training or evaluation inputs. The expanded guard also vetoes broad external manifests. [Guard diagnostic](eval-guard-diagnostic.json)',
);
const drift = [];
for (const id of ['v44', 'v51']) {
  const historical = archived[id],
    live = bouts(id, 'legacy');
  if (!historical || !live.length) continue;
  let changed = 0,
    differentWinner = 0;
  for (const a of historical) {
    const b = data[id].get(['legacy', a.key, a.seed].join('|'));
    assert.deepEqual([a.hashes, a.decks], [b.hashes, b.decks]);
    changed += Number(a.score.join('-') !== b.score.join('-') || a.stop !== b.stop);
    differentWinner += Number(
      (a.stop === 'match-complete' && a.score[0] === 2) !==
        (b.stop === 'match-complete' && b.score[0] === 2),
    );
  }
  drift.push(
    '| ' +
      [
        id === 'v44' ? 'V4.4 U480' : 'V5.1 U420',
        score(historical),
        score(live),
        changed,
        differentWinner,
      ].join(' | ') +
      ' |',
  );
}
if (drift.length)
  lines.push(
    '',
    '## Archived vs current macro runtime',
    '',
    'Each pair uses the same two checkpoints, decks and seed. The changed score count includes capped matches.',
    '',
    '| Youmu | Historical legacy 160 | Current legacy 160 | Changed round score or cap status | Changed set win |',
    '|---|---:|---:|---:|---:|',
    ...drift,
  );
const capped = controls.flatMap((id) =>
  [...data[id].values()].filter((r) => r.stop !== 'match-complete'),
);
const complete = controls.every((id) =>
  Object.entries(counts).every(([suite, n]) => bouts(id, suite).length === n),
);
if (complete) {
  const run = (id) => [...data[id].values()];
  assert.equal(run('v52').length, 390);
  for (const [suite, n] of Object.entries(counts))
    assert.equal(new Set(bouts('v52', suite).map((r) => [r.key, r.seed].join('|'))).size, n);
  lines.splice(
    4,
    0,
    'V5.2 won ' +
      score(bouts('v52', 'normal', 'iku')) +
      ' against Normal Iku versus ' +
      score(bouts('v51', 'normal', 'iku')) +
      ' for U420. Across all five Normal rivals the scores were ' +
      score(bouts('v52', 'normal')) +
      ' and ' +
      score(bouts('v51', 'normal')) +
      '. The direct U200 vs U420 result was ' +
      score(bouts('v52', 'mirror')) +
      ', and the 20-character scores were ' +
      score(bouts('v52', 'standard20')) +
      ' and ' +
      score(bouts('v51', 'standard20')) +
      '.',
    '',
  );
}
if (capped.length) {
  lines.push(
    '',
    '## Capped BO3s',
    '',
    'Primary scores above use the registered frame limits. Extended runs allow 60,000 fighting frames per round and 90,000 total frames.',
    '',
    '| Model | Suite | Opponent | Seed | Primary score | Extension | Verified input prefix frames |',
    '|---|---|---|---:|---:|---|---:|',
  );
  for (const r of capped)
    lines.push(
      '| ' +
        [
          r.id,
          labels[r.suite],
          r.key,
          r.seed,
          r.score.join('–'),
          r.extension ? r.extension.score.join('–') + ' (' + r.extension.stop + ')' : 'Pending',
          r.extension?.matchingPrefixFrames ?? '—',
        ].join(' | ') +
        ' |',
    );
}
const liveReceipts = controls.flatMap((id) => [...data[id].values()]);
if (liveReceipts.length) {
  const times = await Promise.all(liveReceipts.map((r) => stat(r.source)));
  const first = Math.min(...times.map((t) => t.birthtimeMs)),
    last = Math.max(...times.map((t) => t.mtimeMs));
  lines.push(
    '',
    'The ' +
      liveReceipts.length +
      ' live BO3 receipts span ' +
      ((last - first) / 60000).toFixed(1) +
      ' elapsed minutes, from ' +
      new Date(first).toISOString() +
      ' through ' +
      new Date(last).toISOString() +
      '. This interval includes concurrent data export and training.',
  );
}
try {
  const live = await readFile(join(root, 'live-state-results.md'), 'utf8');
  lines.push('', live.trim().replace(/^# /, '## '));
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
const target = join(root, 'v5-2-eval.md');
await writeFile(target + '.partial', lines.join('\n') + '\n');
await rename(target + '.partial', target);
console.log(
  target,
  controls.map((id) => [id, data[id].size]),
);
