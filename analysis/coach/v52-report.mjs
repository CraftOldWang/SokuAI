// 链路五 · 配对比较 V5.2 候选模型与参照模型的对局，结合人类校准数据生成诊断及报告。
import assert from 'node:assert/strict';
import { openSync, readSync, closeSync } from 'node:fs';
import { access, readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { atomic, cachePath, ensureCache, matchList, output } from './v52-tapes.mjs';
import { diagnose, severity } from './ai-coach-audit.mjs';
import { pool, values } from './statistics.mjs';

const read = async (path) => JSON.parse(await readFile(path, 'utf8'));
const sum = (rows, fn) => rows.reduce((n, r) => n + (fn(r) ?? 0), 0);
const fmt = (n, digits = 2) => (Number.isFinite(n) ? n.toFixed(digits) : '—');
const icon = { GREEN: '🟢', YELLOW: '🟡', RED: '🔴' };
const row = (...fields) => '| ' + fields.join(' | ') + ' |';
const rate = (n, d, scale = 100) => ({ n, d, value: d ? (n * scale) / d : null });
const measure = (r, unit) =>
  (r.value == null ? '—' : fmt(r.value, unit === '‰' ? 3 : 2) + unit) +
  ' (' +
  r.n +
  '/' +
  r.d +
  ')';
const humanFile = resolve(output, '../../../benchmarks/baselines/human-pro-baseline.json');

// This minified artifact stores character aggregates before its source and exclusion metadata.
// Read just the Youmu aggregate. Each read after the first character-row header is one byte-group;
// the next object is Remilia's aggregate, several characters before any provenance.
export function humanYoumu() {
  const fd = openSync(humanFile, 'r'),
    block = Buffer.alloc(512);
  let source = '';
  try {
    for (let n; (n = readSync(fd, block, 0, block.length, null));) {
      source += block.subarray(0, n).toString('latin1');
      const start = source.indexOf('"5":{"matches":300,"frames":'),
        end = source.indexOf(',"6":{"matches":100,"frames":', start);
      if (start >= 0 && end > start) {
        const pro = JSON.parse(
          Buffer.from(source.slice(start + 4, end), 'latin1').toString('utf8'),
        );
        assert.equal(pro.matches, 300);
        assert.ok(pro.bands.guard && pro.hist.defense);
        return pro;
      }
      assert.ok(
        !source.includes('"audit":') && source.length < 200000,
        'Unexpected human aggregate layout',
      );
    }
    throw Error('Missing aggregate for Youmu');
  } finally {
    closeSync(fd);
  }
}

export function group(rows, pro, previous, withCoach = true) {
  const side = pool(
      rows.map((r) => r.youmu),
      true,
    ),
    metrics = values(side),
    c = side.counts;
  const opp = (key) => sum(rows, (r) => r.opponentCounts[key]);
  const n = (k) => c[k] ?? 0;
  const starts = Object.values(side.hist).reduce((s, h) => s + (h[521] ?? 0), 0);
  const dp = opp('blocked623CWindows'),
    cancel = opp('blocked623CCancelled');
  const x = {
    uncancelled623C: rate(dp, dp + cancel),
    uncancelledPerCast: rate(dp, starts),
    punished623C: rate(opp('blocked623CHits'), dp),
    uncancelled623CFrames: rate(dp, side.frames, 1000),
    raw603Whiff: rate(side.spellTables[603]?.rawWhiff ?? 0, n('spell603Raw')),
    raw604Whiff: rate(side.spellTables[604]?.rawWhiff ?? 0, n('spell604Raw')),
    '3[A]Uncovered': rate(n('3[A]Uncovered'), n('3[A]')),
    '6[A]Uncovered': rate(n('6[A]Uncovered'), n('6[A]')),
    loopStarts: rate(opp('loopSequences'), side.frames, 1000),
    loopRepeats: rate(opp('loopRepeats'), opp('loopSequences')),
    loopEscapedByFoe: rate(opp('loopEscaped'), opp('loopOpportunities')),
    allLoopAttempts: rate(n('sequence2A5A22B'), side.frames, 1000),
    consecutiveLoops: rate(n('consecutive2A5A22B'), n('sequence2A5A22B')),
    selected54: rate(
      sum(rows, (r) => r.macros?.[54]),
      n('policyDecisions'),
    ),
  };
  assert.equal(opp('loopSequences'), opp('loopOpportunities') + opp('loopRepeats'));
  const complete = rows.filter((r) => r.stop === 'match-complete');
  const g = { side, matches: rows.length, wins: complete.filter((r) => r.score[0] === 2).length };
  const profile = withCoach ? diagnose(rows[0].candidate, g, pro, previous) : null;
  const foe = {
    initiative: rate(opp('initiations'), opp('neutralExchanges')),
    recoveryPunish: rate(opp('bigRecoveryHits'), opp('bigRecoveryWindows')),
    escape2dd: rate(opp('escape2ddSuccess'), opp('escape2ddEligible')),
    escape28: rate(opp('escape28Success'), opp('escape28Eligible')),
    multihitConversion: rate(opp('normalMulti'), opp('normalCombos')),
  };
  return {
    scheduled: rows.length,
    complete: complete.length,
    wins: g.wins,
    rounds: [sum(rows, (r) => r.score[0]), sum(rows, (r) => r.score[1])],
    frames: side.frames,
    censored623C: opp('blocked623CCensored'),
    metrics: { ...metrics, ...x },
    foe,
    profile,
  };
}

const fields = [
  ['uncancelled623C', 'Uncancelled / resolved blocked noncombo 623C'],
  ['uncancelledPerCast', 'Uncancelled blocked noncombo 623C / all 623C starts'],
  ['punished623C', 'Punished by defender / uncancelled blocked 623C'],
  ['uncancelled623CFrames', 'Uncancelled blocked 623C / 1,000 fighting frames', '‰'],
  ['spell603Confirm', '603 confirmed / casts'],
  ['spell603Hit', '603 true hits / casts'],
  ['raw603Whiff', '603 raw whiffs / raw casts'],
  ['spell604Confirm', '604 confirmed / casts'],
  ['spell604Hit', '604 true hits / casts'],
  ['raw604Whiff', '604 raw whiffs / raw casts'],
  ['3[A]', 'Charged 3[A] / 1,000 fighting frames', '‰'],
  ['3[A]Uncovered', '3[A] without cover / charged 3[A]'],
  ['3[A]Miss', 'Uncovered 3[A] whiffs / charged 3[A]'],
  ['6[A]', 'Charged 6[A] / 1,000 fighting frames', '‰'],
  ['6[A]Uncovered', '6[A] without cover / charged 6[A]'],
  ['6[A]Miss', 'Uncovered 6[A] whiffs / charged 6[A]'],
  ['allLoopAttempts', '2A 5A 22B starts, all outcomes / 1,000 fighting frames', '‰'],
  ['consecutiveLoops', 'Back-to-back triples / 2A 5A 22B starts'],
  ['loopStarts', 'Blocked 2A 5A into 22B / 1,000 fighting frames', '‰'],
  ['loopRepeats', 'Repeated 2A 5A 22B within pressure / qualifying starts'],
  ['loopEscapedByFoe', 'Defender escapes / loop pressure episodes'],
  ['BE', 'Own 2dd / guard strings'],
  ['hj28', 'Own post-guard 28 / qualifying gaps'],
  ['escape2dd', 'Own successful 2dd / executable episodes'],
  ['escape28', 'Own successful 28 / executable episodes'],
  ['skill54', 'Successful #54 declarations / 1,000 fighting frames', '‰'],
  ['selected54', 'Selected #54 / macro choices'],
  ['guard', 'Guard contacts / incoming contacts'],
];
const ranks = (profile) => Object.fromEntries(profile.findings.map((f) => [f.key, icon[f.status]]));
const directions = {
  uncancelled623C: 'high',
  uncancelledPerCast: 'high',
  uncancelled623CFrames: 'high',
  punished623C: 'high',
  raw603Whiff: 'high',
  raw604Whiff: 'high',
  '3[A]Uncovered': 'high',
  '6[A]Uncovered': 'high',
  loopStarts: 'both',
  allLoopAttempts: 'both',
  consecutiveLoops: 'high',
  loopRepeats: 'high',
  loopEscapedByFoe: 'high',
  escape2dd: 'both',
  escape28: 'both',
};
export function extraGate(key, x, h) {
  // 仅在双方机会数及人类分布的样本数均足够时，才据此指标给出判断。
  if (x.d < 30 || h.d < 30 || !h.band || h.band.samples < 10) return null;
  if (
    ['uncancelled623CFrames', 'allLoopAttempts', 'loopStarts'].includes(key) &&
    (h.n < 5 || (x.d * h.n) / h.d < 5)
  )
    return null;
  const band = {
    ...h.band,
    P10: Math.min(h.band.P10, h.value),
    P25: Math.min(h.band.P25, h.value),
    P75: Math.max(h.band.P75, h.value),
    P90: Math.max(h.band.P90, h.value),
  };
  return severity(x.value, band, directions[key]);
}

function paired(before, after) {
  assert.equal(before.length, after.length);
  for (let i = 0; i < before.length; i++) {
    const a = before[i],
      b = after[i];
    for (const k of ['suite', 'key', 'seed']) assert.equal(a[k], b[k]);
    for (const k of ['chars', 'seed', 'decks', 'settings'])
      assert.deepEqual(a.keyInfo[k], b.keyInfo[k], k);
    assert.match(a.keyInfo.macroRuntimeSha256, /^[a-f0-9]{64}$/);
    assert.equal(a.keyInfo.macroRuntimeSha256, b.keyInfo.macroRuntimeSha256);
    assert.equal(a.keyInfo.hashes[1], b.keyInfo.hashes[1]);
    assert.equal(a.keyInfo.paths[1], b.keyInfo.paths[1]);
    assert.equal(a.keyInfo.style ?? null, b.keyInfo.style ?? null);
    assert.equal(a.revision, b.revision, 'Coach measurements changed; regenerate tape summaries');
    if (a.suite === 'style') assert.equal(a.keyInfo.style, a.key);
  }
}

function round3(cohort) {
  const { before, after, opponents } = cohort,
    notes = [],
    m = after.metrics;
  const names = Object.entries(opponents);
  const low = names
    .filter(([, p]) => p[1].complete)
    .sort(
      ([, a], [, b]) =>
        a[1].wins / a[1].complete - b[1].wins / b[1].complete || a[1].rounds[0] - b[1].rounds[0],
    )[0];
  if (low) {
    const [name, [old, cur]] = low;
    notes.push(
      'Retain ' +
        name +
        ' as a fixed Round 3 opponent for Youmu. V5.2 won ' +
        cur.wins +
        '/' +
        cur.complete +
        ' completed BO3s against it, compared with ' +
        old.wins +
        '/' +
        old.complete +
        ' for U420.',
    );
  }
  const vulnerable = names.filter(
    ([, p]) => p[1].complete >= 5 && p[1].wins / p[1].complete >= 0.8,
  );
  if (vulnerable.length) {
    notes.push(
      'Prioritize rival retraining for ' +
        vulnerable
          .map(([name, [, v]]) => name + ' (Youmu ' + v.wins + '/' + v.complete + ')')
          .join(', ') +
        '. Retest the same seeds and new seeds after training.',
    );
    const missed = vulnerable
      .map(([name, [, v]]) => ({ name, r: v.metrics.punished623C }))
      .filter((o) => o.r.d >= 3)
      .sort((a, b) => b.r.d - b.r.n - (a.r.d - a.r.n))[0];
    if (missed && missed.r.n < missed.r.d)
      notes.push(
        'Give ' +
          missed.name +
          ' recovery-punish practice against blocked 623C. It converted ' +
          missed.r.n +
          '/' +
          missed.r.d +
          ' resolved uncancelled windows into damaging hits.',
      );
  }
  const spells = ['raw603Whiff', 'raw604Whiff'];
  const raw = (g) =>
    rate(
      sum(spells, (k) => g.metrics[k].n),
      sum(spells, (k) => g.metrics[k].d),
    );
  const prevRaw = raw(before),
    nextRaw = raw(after);
  if (prevRaw.d >= 10 && nextRaw.d >= 10 && nextRaw.value - prevRaw.value >= 20) {
    notes.push(
      'Replay card-ready positions against Normal rivals with a hit-confirm branch and a neutral branch. Unconfirmed 603/604 casts whiffed ' +
        measure(nextRaw, '%') +
        ' at V5.2 and ' +
        measure(prevRaw, '%') +
        ' at U420. Retest each spell on fresh seeds before changing its reward.',
    );
  }
  if (m.uncancelled623C.d >= 10 && m.uncancelled623C.value >= 75) {
    notes.push(
      'Drill the direct 602/605 cancel on blocked noncombo 623C when a card payment is available. V5.2 left ' +
        m.uncancelled623C.n +
        '/' +
        m.uncancelled623C.d +
        ' resolved blocked casts uncancelled at ' +
        fmt(m.uncancelled623CFrames.value, 3) +
        ' incidents per 1,000 frames. Log card availability alongside the next evaluation.',
    );
  }
  for (const k of ['BE', 'hj28', 'skill54']) {
    const f = after.profile.findings.find((x) => x.key === k);
    if (f?.status === 'RED' && m[k].value < f.target.pro.value) {
      const action = {
        BE: '2dd from guard',
        hj28: '28 after guard release',
        skill54: 'skill-card declarations',
      }[k];
      notes.push(
        'Practice ' +
          action +
          ' from matched human opportunity states. The normal suite measured ' +
          measure(m[k], k === 'skill54' ? '‰' : '%') +
          ' against the human pooled rate of ' +
          fmt(f.target.pro.value, k === 'skill54' ? 3 : 2) +
          (k === 'skill54' ? '‰' : '%') +
          '.',
      );
    }
  }
  for (const id of [603, 604]) {
    const k = 'spell' + id + 'Confirm',
      f = after.profile.findings.find((x) => x.key === k);
    if (f?.status === 'RED' && m[k].value < f.target.pro.value && m[k].d >= 5)
      notes.push(
        'Train ' +
          id +
          ' from matched confirmed and neutral card states. Its hitstun-confirm rate was ' +
          measure(m[k], '%') +
          ' at V5.2 and ' +
          measure(before.metrics[k], '%') +
          ' at U420.',
      );
  }
  return notes;
}

export async function ledger(last) {
  const report = await read(resolve(output, '../../ml-models/youmu_ppo_macro_v5_2_metrics.json'));
  const table = await read(resolve(import.meta.dirname, '../../ml/normal-reward-table.json'));
  const keys = Object.keys(table),
    rows = report.updates.filter((r) => r.update <= last);
  assert.equal(report.rewardProfile, 'clean_v2');
  assert.equal(rows.length, last);
  assert.equal(keys.length, 10);
  let error = 0,
    zeroRewards = 0,
    unmappedAbsolute = 0;
  const curriculum = {};
  for (const [i, r] of rows.entries()) {
    assert.equal(r.update, i + 1);
    assert.equal(r.rewardProfile, 'clean_v2');
    assert.equal(r.behavior.unmappedRewardAbsolute, 0, 'Unmapped legacy-channel reward present');
    unmappedAbsolute += r.behavior.unmappedRewardAbsolute;
    assert.ok(
      Number.isFinite(r.behavior.absoluteRewardTotal) && r.behavior.absoluteRewardTotal >= 0,
    );
    for (const [opponent, values] of Object.entries(r.curriculumOutcomes)) {
      const cell = (curriculum[opponent] ??= {});
      for (const [key, value] of Object.entries(values)) cell[key] = (cell[key] ?? 0) + value;
    }
    const s = r.behavior.rewardShares;
    assert.deepEqual(Object.keys(s).sort(), keys.toSorted());
    const amount = sum(keys, (k) => s[k].absoluteShare);
    assert.ok(keys.every((k) => Number.isFinite(s[k].signedMean) && s[k].absoluteShare >= 0));
    if (amount === 0) {
      assert.equal(r.behavior.absoluteRewardTotal, 0);
      zeroRewards++;
      continue;
    }
    error = Math.max(error, Math.abs(amount - 1));
  }
  assert.ok(error < 1e-8, 'Reward share outside the ten clean channels');
  const absoluteTotal = sum(rows, (r) => r.behavior.absoluteRewardTotal);
  assert.ok(absoluteTotal > 0);
  return {
    last,
    zeroRewardUpdates: zeroRewards,
    maxShareClosureError: error,
    unmappedAbsolute,
    curriculum,
    rows: Object.fromEntries(
      keys.map((k) => [
        k,
        {
          coefficient: table[k].coefficient,
          last: rows.at(-1).behavior.rewardShares[k],
          absoluteShare:
            sum(
              rows,
              (r) => r.behavior.rewardShares[k].absoluteShare * r.behavior.absoluteRewardTotal,
            ) / absoluteTotal,
        },
      ]),
    ),
  };
}

export async function makeReport(candidate, suites, seeds, last, { write = true } = {}) {
  if (write) assert.ok(['v52', 'u60'].includes(candidate));
  const controlId = candidate === 'v52' ? 'v44' : candidate === 'u60' ? 'bc' : null;
  const controlName = controlId === 'v44' ? 'V4.4 U480' : 'Frozen V5.2 BC';
  const ordered = [...new Set([...(controlId ? [controlId] : []), 'v51', candidate])];
  if (controlId === 'bc') {
    // Two training-time workers collect this frozen reference concurrently with PPO.
    const files = matchList(controlId, suites, seeds).map((j) => j.tape),
      end = Date.now() + 10 * 60 * 1000;
    while (true) {
      try {
        await Promise.all(files.map((f) => access(f)));
        break;
      } catch (e) {
        if (e.code !== 'ENOENT' || Date.now() >= end) throw e;
        await delay(2000);
      }
    }
  }
  await ensureCache(
    ordered.flatMap((id) => matchList(id, suites, seeds)),
    2,
  );
  const load = async (id) =>
    Promise.all(matchList(id, suites, seeds).map((j) => read(cachePath(j.id))));
  const [before, after] = await Promise.all([load('v51'), load(candidate)]);
  const historical = controlId ? await load(controlId) : null;
  if (historical) paired(before, historical);
  paired(before, after);
  const pro = humanYoumu();
  const calibration = await read(join(output, 'coach-human-calibration.json'));
  assert.equal(calibration.matches, 100);
  assert.deepEqual(
    [
      calibration.audit.heldOutOverlap,
      calibration.audit.trainingIdOverlap,
      calibration.audit.trainingPayloadOverlap,
      calibration.audit.trainingSetOverlap,
    ],
    [0, 0, 0, 0],
  );
  const title = candidate === 'u60' ? 'U60' : 'final';
  const md = [
    '# Youmu V5.2 ' + title + ' coach audit',
    '',
    'Youmu occupied P1 for each paired seed. Models faced identical opponents, decks, temperatures and frame limits. Engine playback reproduced the score, consumed input frames and fighting-frame count of every tape. Incomplete matches contribute observed behavior and completed rounds. BO3 wins use completed matches.',
    '',
    'All model controls were generated with the widened wait counter for guard-held forecasts during spell stop. The U420 and U480 columns use this same runtime.',
    '',
    'The original gates use the historical 300-replay human aggregate. Supplemental gates use ' +
      calibration.matches +
      ' human perspectives from the classic master archive, with unrecorded ratings, spanning ' +
      calibration.audit.distinctSets +
      ' sets and ' +
      calibration.audit.selectedByOpponent.filter(Boolean).length +
      ' matchups. Their replay IDs, content hashes and sets were disjoint from the two BC datasets, the Youmu demo and the GRPO pool. The Yukari stratum had zero eligible tapes. Human rates describe this historical reference sample. Every model evaluation used registered modern decks. Counts in parentheses give the numerator and denominator.',
    '',
    'Supplemental gates use adverse human P10/P90 tails for red and P25/P75 tails for yellow, with the pooled human rate inside the band. A model and human each need 30 denominator units and the reference needs ten eligible replay estimates. Frame-frequency gates also need five human events and at least five expected events in the model exposure. An em dash marks unavailable gates or insufficient opportunities.',
    '',
  ];
  const result = {
    candidate,
    seeds,
    suites,
    cohorts: {},
    referenceMatches: pro.matches,
    sources: after.map((r, i) => ({
      stratum: [r.suite, r.key, r.seed],
      decks: r.keyInfo.decks,
      opponentHash: r.keyInfo.hashes[1],
      beforeTape: before[i].tapeSha256,
      afterTape: r.tapeSha256,
      controlTape: historical?.[i].tapeSha256,
    })),
    hashes: [before[0].keyInfo.hashes[0], after[0].keyInfo.hashes[0]],
    controlId,
    controlHash: historical?.[0].keyInfo.hashes[0],
    macroRuntimeSha256: after[0].keyInfo.macroRuntimeSha256,
    coachRevision: after[0].revision,
    calibration,
  };
  for (const suite of suites) {
    const a = before.filter((r) => r.suite === suite),
      b = after.filter((r) => r.suite === suite);
    const old = group(a, pro),
      now = group(b, pro, old.profile),
      og = ranks(old.profile),
      ng = ranks(now.profile);
    const control = historical
      ? group(
          historical.filter((r) => r.suite === suite),
          pro,
        )
      : null;
    const split = {},
      supplemental = {};
    for (const [k, h] of Object.entries(calibration.metrics)) {
      const before = extraGate(k, old.metrics[k], h),
        after = extraGate(k, now.metrics[k], h);
      supplemental[k] = { before, after, reference: h };
      og[k] = icon[before] ?? '—';
      ng[k] = icon[after] ?? '—';
    }
    md.push(
      '## ' + (suite === 'normal' ? 'Normal V3.3 rivals' : 'Defense and escape profiles'),
      '',
      row(
        'Youmu checkpoint',
        'BO3 won / complete',
        'Capped / scheduled',
        'Rounds W–L',
        'Original 🔴',
        'Original 🟡',
        'Original 🟢',
      ),
      '|---|---:|---:|---:|---:|---:|---:|',
    );
    for (const [name, g] of [
      ...(control ? [[controlName, control]] : []),
      ['V5.1 U420', old],
      ['V5.2 ' + title, now],
    ])
      md.push(
        row(
          name,
          g.wins + '/' + g.complete,
          g.scheduled - g.complete + '/' + g.scheduled,
          g.rounds.join('–'),
          ...['RED', 'YELLOW', 'GREEN'].map((k) => g.profile.counts[k]),
        ),
      );
    const oldCodes = new Map(old.profile.findings.map((f) => [f.key, f.status])),
      newCodes = new Map(now.profile.findings.map((f) => [f.key, f.status]));
    const transitions = {};
    md.push(
      '',
      row('Same named coach gate, U420 → V5.2', 'To 🔴', 'To 🟡', 'To 🟢'),
      '|---|---:|---:|---:|',
    );
    for (const color of ['RED', 'YELLOW', 'GREEN']) {
      const counts = Object.fromEntries(
        ['RED', 'YELLOW', 'GREEN'].map((to) => [
          to,
          [...oldCodes].filter(([k, v]) => v === color && newCodes.get(k) === to).length,
        ]),
      );
      transitions[color] = counts;
      md.push(row('From ' + icon[color], ...Object.values(counts)));
    }
    const shared = [...oldCodes.keys()].filter((k) => newCodes.has(k)).length;
    md.push(
      '',
      'The models share ' +
        shared +
        ' named gates. U420 has ' +
        (oldCodes.size - shared) +
        ' additional gates and V5.2 has ' +
        (newCodes.size - shared) +
        '. The coach selects its ranked action anomalies and whiff clusters separately for each model.',
      '',
    );
    md.push(
      '',
      row('Supplemental gates', '🔴', '🟡', '🟢', 'Insufficient'),
      '|---|---:|---:|---:|---:|',
    );
    for (const [label, key] of [
      ['V5.1 U420', 'before'],
      ['V5.2 ' + title, 'after'],
    ])
      md.push(
        row(
          label,
          ...['RED', 'YELLOW', 'GREEN', null].map(
            (color) => Object.values(supplemental).filter((x) => x[key] === color).length,
          ),
        ),
      );
    md.push(
      '',
      row(
        'Measure',
        ...(control ? [controlName] : []),
        'V5.1 U420',
        'V5.2 ' + title,
        'Pooled human reference',
        'Human gate, U420 → V5.2',
      ),
      control ? '|---|---:|---:|---:|---:|---|' : '|---|---:|---:|---:|---|',
    );
    for (const [k, label, u = '%'] of fields) {
      const h = calibration.metrics[k] ?? pro.pooled[k];
      md.push(
        row(
          label,
          ...(control ? [measure(control.metrics[k], u)] : []),
          measure(old.metrics[k], u),
          measure(now.metrics[k], u),
          h ? measure(h, u) : '—',
          og[k] ? og[k] + ' → ' + ng[k] : '—',
        ),
      );
    }
    md.push(
      '',
      'Censored blocked 623C casts were ' +
        old.censored623C +
        ' at U420 and ' +
        now.censored623C +
        ' at V5.2.',
      '',
      row(
        'Opponent',
        'BO3 U420 → V5.2',
        'Capped U420 → V5.2',
        'Rounds U420 → V5.2',
        'V5.2 rival punish / unsafe 623C',
        'V5.2 rival escapes / loop episodes',
        'V5.2 uncovered 6[A]',
      ),
      '|---|---:|---:|---:|---:|---:|---:|',
    );
    for (const key of new Set(a.map((r) => r.key))) {
      const x = group(
          a.filter((r) => r.key === key),
          pro,
          null,
          false,
        ),
        y = group(
          b.filter((r) => r.key === key),
          pro,
          null,
          false,
        );
      split[key] = [x, y];
      md.push(
        row(
          key,
          x.wins + '/' + x.complete + ' → ' + y.wins + '/' + y.complete,
          x.scheduled - x.complete + ' → ' + (y.scheduled - y.complete),
          x.rounds.join('–') + ' → ' + y.rounds.join('–'),
          measure(y.metrics.punished623C, '%'),
          measure(y.metrics.loopEscapedByFoe, '%'),
          measure(y.metrics['6[A]Uncovered'], '%'),
        ),
      );
    }
    if (control) {
      control.opponents = {};
      md.push(
        '',
        row(
          'Opponent',
          controlName + ' BO3',
          'V5.2 ' + title + ' BO3',
          controlName + ' rounds',
          'V5.2 ' + title + ' rounds',
        ),
        '|---|---:|---:|---:|---:|',
      );
      for (const [key, [, y]] of Object.entries(split)) {
        const x = group(
          historical.filter((r) => r.suite === suite && r.key === key),
          pro,
          null,
          false,
        );
        control.opponents[key] = x;
        md.push(
          row(
            key,
            x.wins + '/' + x.complete,
            y.wins + '/' + y.complete,
            x.rounds.join('–'),
            y.rounds.join('–'),
          ),
        );
      }
    }
    if (suite === 'normal') {
      md.push(
        '',
        row(
          'Rival facing V5.2',
          'Neutral initiative',
          'Recovery punished',
          '2dd escape',
          '28 escape',
          'Multihit conversion',
        ),
        '|---|---:|---:|---:|---:|---:|',
      );
      for (const [key, [, y]] of Object.entries(split))
        md.push(row(key, ...Object.values(y.foe).map((m) => measure(m, '%'))));
    }
    md.push(
      '',
      '<details><summary>All coach verdicts and highest-ranked clips</summary>',
      '',
      row('Gate', 'U420', 'V5.2', 'V5.2 evidence'),
      '|---|---|---|---|',
    );
    const current = new Map(now.profile.findings.map((f) => [f.key, f]));
    for (const k of new Set([...Object.keys(og), ...Object.keys(ng)])) {
      const c = current.get(k)?.clips?.[0];
      md.push(
        row(
          k,
          og[k] ?? '—',
          ng[k] ?? '—',
          c ? c.matchLabel + ' R' + (c.round + 1) + ' f' + c.startFrame + '–' + c.endFrame : '—',
        ),
      );
    }
    md.push('', '</details>', '');
    result.cohorts[suite] = {
      control,
      before: old,
      after: now,
      opponents: split,
      supplemental,
      transitions,
    };
  }
  md.push(
    '## Event definitions',
    '',
    'A blocked noncombo default 623C counts once. Only a direct cancel to 602 or 605 with a confirmed card payment exempts the cast. An already-active clone gives no exemption. Censored casts are excluded from the resolved denominator. A punish requires a damaging hit on the recorded recovery.',
    '',
    'A 603/604 confirm requires enemy hitstun on cast entry. A true hit requires damage and resulting hitstun. The raw-whiff numerator counts unconfirmed casts with no hit, block or crush. A charged attack is uncovered when no covering shot exists at either entry or charge commitment. Uncovered whiffs also require zero contact.',
    '',
    'The 2A 5A 22B observer counts consecutive attack starts separated by at most 45 frames. A back-to-back repetition has all six consecutive starts within those gaps. The pressure-only version requires the first two actions to be blocked, and counts subsequent qualifying series within the same episode as repeats. The escape row uses the first loop in each episode. A successful 2dd or 28 clears pressure for eight frames or delivers a return hit sooner.',
    '',
  );
  if (last) {
    result.rewardAudit = await ledger(last);
    const l = result.rewardAudit;
    md.push(
      '## Clean reward ledger through U' + last,
      '',
      'All ' +
        last +
        ' updates reported the ten named clean channels. The maximum deviation of their absolute shares from one was ' +
        l.maxShareClosureError.toExponential(3) +
        ' across nonzero updates. ' +
        l.zeroRewardUpdates +
        ' updates had zero reward. The rollout worker reconciles the reward at each macro step to within 1e-9.',
      '',
      row(
        'Reward',
        'Coefficient',
        'U' + last + ' absolute share',
        'All updates absolute share',
        'U' + last + ' signed mean',
      ),
      '|---|---:|---:|---:|---:|',
    );
    for (const [key, r] of Object.entries(l.rows))
      md.push(
        row(
          key,
          r.coefficient,
          fmt(100 * r.last.absoluteShare) + '%',
          fmt(100 * r.absoluteShare) + '%',
          fmt(r.last.signedMean, 7),
        ),
      );
    md.push(
      '',
      'The summed absolute reward in all legacy channels outside this table was ' +
        l.unmappedAbsolute +
        '.',
      '',
      '### Outcomes during training',
      '',
      'Normal rival decisions are completed BO3s. Sparring decisions are single-round KOs. Time-capped episodes are reported alongside those denominators.',
      '',
      row('Training opponent', 'Wins / decisions', 'Truncated / finished'),
      '|---|---:|---:|',
    );
    for (const [k, v] of Object.entries(l.curriculum).sort(([a], [b]) => a.localeCompare(b)))
      if (k.startsWith('normalRival/') || k.startsWith('sparring/'))
        md.push(row(k, v.wins + '/' + v.decided, v.truncated + '/' + v.episodes));
  }
  if (candidate === 'v52' && result.cohorts.normal) {
    const mid = await read(join(output, 'coach-u60-diagnosis.json'));
    assert.equal(mid.candidate, 'u60');
    assert.equal(mid.macroRuntimeSha256, result.macroRuntimeSha256);
    result.matchedU60 = {};
    md.push(
      '',
      '## U60 and the final checkpoint on the U60 probe seeds',
      '',
      row(
        'Opponent suite',
        'U60 BO3 W / complete',
        'Final BO3 W / complete',
        'U60 rounds',
        'Final rounds',
        'U60-only / final-only wins',
      ),
      '|---|---:|---:|---:|---:|---:|',
    );
    for (const suite of suites) {
      const matches = after.filter((m) => m.suite === suite && mid.seeds.includes(m.seed));
      const probes = await Promise.all(
        matchList('u60', [suite], mid.seeds).map((j) => read(cachePath(j.id))),
      );
      paired(probes, matches);
      assert.equal(probes[0].keyInfo.hashes[0], mid.hashes[1]);
      const x = group(probes, pro, null, false),
        y = group(matches, pro, null, false);
      const won = (r) => r.stop === 'match-complete' && r.score[0] === 2;
      const gains = matches.filter((m, i) => won(m) && !won(probes[i])).length,
        losses = matches.filter((m, i) => !won(m) && won(probes[i])).length;
      result.matchedU60[suite] = { seeds: mid.seeds, interim: x, final: y, gains, losses };
      md.push(
        row(
          suite,
          x.wins + '/' + x.complete,
          y.wins + '/' + y.complete,
          x.rounds.join('–'),
          y.rounds.join('–'),
          losses + ' / ' + gains,
        ),
      );
    }
    result.round3 = round3(result.cohorts.normal);
    md.push('', '## Round 3 priorities', '', ...result.round3.map((n) => '- ' + n));
  }
  const stem = candidate === 'u60' ? 'coach-u60' : 'coach-v5-2';
  if (write) {
    await atomic(join(output, stem + '-diagnosis.json'), JSON.stringify(result) + '\n');
    await atomic(join(output, stem + '-report.md'), md.join('\n') + '\n');
  }
  return result;
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { values: a } = parseArgs({
    options: {
      candidate: { type: 'string', default: 'v52' },
      suites: { type: 'string', default: 'normal,style' },
      seeds: { type: 'string', default: '1,2,3,4,5,6,7,8,9,10' },
      'last-update': { type: 'string' },
    },
  });
  await makeReport(
    a.candidate,
    a.suites.split(','),
    a.seeds.split(',').map(Number),
    Number(a['last-update']),
  );
}
