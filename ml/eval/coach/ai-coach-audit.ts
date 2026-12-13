// 链路五 · 将模型行为与高手分布及前一版本对照，输出带证据片段和训练建议的诊断报告。
import assert from 'node:assert/strict';
import { basename, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { json, out, sha } from './replay-selection.ts';
import { save, show } from './extract-pro-baseline.ts';
import { comboBucketsForSide, divergence, profileStatistics, specs, values } from './statistics.ts';
import { topClips } from './combat-metrics.ts';
import { compareComboBuckets } from './combo-statistics.ts';
import { championComparison, collectSuite, noStunReceipts, previousForensics } from './suite.ts';
import { spellProperties } from './domain.ts';

const colors: Record<string, string> = { RED: '🔴', YELLOW: '🟡', GREEN: '🟢' };
const levels = ['GREEN', 'YELLOW', 'RED'];
const worse = (a: any, b: any) => levels[Math.max(levels.indexOf(a), levels.indexOf(b))];
const gates = [
  'midWhiffs',
  'gap.fake',
  '236BGap',
  'all236C',
  'airLinkGap',
  'singles',
  'limitCombos',
  'crush22',
  'conv22',
  'route22',
  '3[A]',
  '6[A]',
  '3[A]Miss',
  '6[A]Miss',
  'waste',
  'punishMiss',
  'attackSpellConfirm',
  'attackSpellHit',
  'spell603Confirm',
  'spell603Hit',
  'spell604Confirm',
  'spell604Hit',
  'spell603GroundCrush',
  'spell604GroundCrush',
  'BE',
  'hj28',
  'hjEscapes',
  'guard',
  'selfCrush',
  'counterTaken',
  'skill54',
  'cast51',
  'capIdle',
  'okiConverted',
  'standoff',
  'backwalk',
  'flight',
];
// Decision share is diagnostic only. A cadence change must not change the verdict.
const normalGates = Object.keys(specs).filter((k) => specs[k].normal && k !== 'passiveShare');

// Inputs must come from matched matchup, seed and side strata. Freeze is
// adverse only above human; escape style frequencies are two-sided.
export function normalPromotionGate(
  key: string,
  current: Record<string, any>,
  previous: Record<string, any>,
  human: Record<string, any>,
  interval: Record<string, any>,
) {
  if ([current, previous, human].some((r) => !r || r.d < 30 || !Number.isFinite(r.value)))
    return { decision: 'inconclusive', closure: null };
  // 停滞率只惩罚高于人类的部分，其他指标按与人类值的绝对距离衡量改善。
  const gap = (v: number) =>
    key === 'freeze' ? Math.max(0, v - human.value) : Math.abs(v - human.value);
  const oldGap = gap(previous.value),
    newGap = gap(current.value);
  const closure = oldGap ? 1 - newGap / oldGap : null;
  const inBand = (v: number) => interval && v >= interval[0] && v <= interval[1];
  const pass = inBand(previous.value)
    ? inBand(current.value)
    : newGap === 0 || (closure ?? 0) >= 0.25;
  return { decision: pass ? 'pass' : 'review', closure };
}
export function severity(value: number | null, b: Record<string, any>, dir = 'both') {
  if (value === null || !Number.isFinite(value) || !b) return 'YELLOW';
  const below = dir !== 'high',
    above = dir !== 'low';
  if ((below && value < b.P10) || (above && value > b.P90)) return 'RED';
  if ((below && value < b.P25) || (above && value > b.P75)) return 'YELLOW';
  return 'GREEN';
}
function thresholds(b: Record<string, any>, pooled: number) {
  // A rare event may have a zero P90 even when several professionals use it.
  // Keep the aggregate pro rate inside the acceptance interval.
  return (
    b && {
      ...b,
      P10: Math.min(b.P10, pooled),
      P25: Math.min(b.P25, pooled),
      P75: Math.max(b.P75, pooled),
      P90: Math.max(b.P90, pooled),
    }
  );
}
function spellBand(b: Record<string, any>, pro: Record<string, any>, key: string) {
  if (!b || !/Confirm$|Hit$/.test(key) || !/^(spell|attackSpell)/.test(key)) return b;
  // Binary per-cast samples often span 0–100% per replay. Compare the pooled
  // rates as well, using the pro interquartile / outer bands to bound tolerance.
  const p = pro.value;
  return { ...b, P10: Math.max(b.P10, p - 20), P25: Math.max(b.P25, p - 10) };
}
export function prescription(key: string, target: any, why: string) {
  let lever = 'scenarioSampling',
    suggestedAction =
      'Sample comparable opponent, spacing and resource states and replay the recorded alternatives.';
  if (/spell|attackSpell/i.test(key)) {
    lever = 'cardPolicy';
    suggestedAction =
      'Contrast casts begun during hitstun with raw casts at the same spacing. Replay both through the final spell contact.';
  } else if (key.includes('[A]')) {
    lever = 'chargeTiming';
    suggestedAction =
      'Train the A hold and release branches separately for 302 and 304, conditioned on shot cover and guard height.';
  } else if (/22$/.test(key)) {
    lever = 'guardCrushRoute';
    suggestedAction =
      'Start from a verified 22B crush. Score a fresh HJC, airborne 308 hit and grounded 412 follow-up in the same combo.';
  } else if (/punish/i.test(key)) {
    lever = 'punishDrill';
    suggestedAction =
      'Reset at the listed enemy recovery pose and spacing. Score a damaging punish before the recovery window closes.';
  } else if (/whiff|cluster|gap|236C/i.test(key)) {
    lever = 'pressureSpacing';
    suggestedAction =
      'Replay the listed pressure transition at its recorded spacing. Compare the original follow-up with a reachable cancel or stop.';
  } else if (/hist|moveRatio/.test(key)) {
    lever = 'imitationSampling';
    suggestedAction =
      'Resample human action starts in this state and matchup. Compare the listed actions at matched spacing.';
  } else if (/BE|hj28|hjEscapes|guard|selfCrush|counterTaken/.test(key)) {
    lever = 'defensiveResponse';
    suggestedAction =
      'Replay guard exits with the original spirit and gap. Score an executable escape or guard against the next attack.';
  } else if (key === 'waste') {
    lever = 'spiritEconomy';
    suggestedAction =
      'At realLimit ≥100 prefer a meter-preserving ender to a fresh non-spell spirit spend.';
  } else if (/skill54|cast51|capIdle/.test(key)) {
    lever = 'cardEconomy';
    suggestedAction =
      'Sample five-card hands and safe declaration windows. Credit a successful card-use receipt.';
  } else if (key === 'okiConverted') {
    lever = 'wakeupTiming';
    suggestedAction = 'Reset on knockdown and score first hit or block within the next 90 frames.';
  } else if (/singles|limitCombos/.test(key)) {
    lever = 'comboConversion';
    suggestedAction =
      'Train two-hit confirms from common dropped starters, then measure damage and final Limit.';
  } else if (/standoff|flight|backwalk/.test(key)) {
    lever = 'neutralMovement';
    suggestedAction =
      'Match the human spacing distribution and compare movement at 200–600px with and without incoming shots.';
  }
  return { lever, target, why, suggestedAction };
}
function clipsFor(side: Record<string, any>, key: string, alternate?: string) {
  const evidence = specs[key]?.evidence ?? key;
  if (side.clips[evidence]?.length) return side.clips[evidence];
  const preferred =
    alternate ??
    (/BE|hjEscapes|selfCrush|counterTaken|guard/.test(key)
      ? 'defense'
      : /spell|combo|22/i.test(key)
        ? 'hitconfirm'
        : /\[A\]|236|gap|airLink/.test(key)
          ? 'offense'
          : 'neutral');
  return (side.clips['state.' + preferred] ?? side.clips['state.neutral'] ?? []).map(
    (c: Record<string, any>) => ({
      ...c,
      summary: 'Opportunity context for ' + key + ' — ' + c.summary,
    }),
  );
}
export function diagnose(
  label: string,
  group: Record<string, any>,
  pro: Record<string, any>,
  previous: any,
) {
  const s = group.side,
    { metrics, rawCounts, scorecard } = profileStatistics(s, group.wins),
    findings: Record<string, any>[] = [];
  function add(
    key: string,
    status: string,
    observation: Record<string, any> | number | null,
    target: any,
    why: string,
    clips?: Record<string, any>[],
    extra = {},
  ) {
    const prescriptionData = status === 'GREEN' ? null : prescription(key, target, why);
    if (prescriptionData && /No eligible|Fewer than/.test(why)) {
      prescriptionData.lever = 'collectEvidence';
      prescriptionData.suggestedAction =
        'Collect additional complete matches with the relevant cast, recovery or resource opportunity before changing its reward.';
    }
    let evidence = clips ?? clipsFor(s, key);
    if (status === 'RED') {
      const below =
        typeof observation === 'object' &&
        observation &&
        Number.isFinite(observation.value) &&
        observation.value < target?.pro?.value;
      const source =
        key === 'BE' && below
          ? 'defense'
          : ['skill54', 'cast51'].includes(key) && below
            ? 'capIdle'
            : null;
      if (source && s.clips[source]?.length)
        evidence = s.clips[source].map((c: Record<string, any>) => ({
          ...c,
          summary: 'Opportunity for ' + key + ' · ' + c.summary,
        }));
      const context = /BE|hj|guard|punish/i.test(key)
        ? 'defense'
        : /spell|22|combo/i.test(key)
          ? 'hitconfirm'
          : /whiff|gap|236|cluster/.test(key)
            ? 'offense'
            : 'neutral';
      const ranked = [...evidence];
      for (const c of s.clips['state.' + context] ?? []) {
        if (ranked.length >= 5) break;
        if (
          !ranked.some(
            (e) =>
              e.matchLabel === c.matchLabel && e.round === c.round && e.startFrame === c.startFrame,
          )
        )
          ranked.push({ ...c, summary: 'Comparison context for ' + key + ' · ' + c.summary });
      }
      evidence = ranked;
    }
    findings.push({
      key,
      status,
      observation,
      target,
      why,
      clips: evidence,
      ...extra,
      prescription: prescriptionData,
    });
  }
  for (const key of [...gates, ...(s.charId === 5 ? [] : normalGates)]) {
    const m = metrics[key];
    if (!m) continue;
    const p = pro.pooled[key],
      spec = specs[key];
    if (!p) {
      add(
        key,
        'YELLOW',
        m,
        { direction: spec.dir, pro: null },
        'No eligible human comparison was recorded by this baseline.',
      );
      continue;
    }
    let b = spellBand(thresholds(pro.bands[key], p.value), p, key);
    let status = severity(m.value, b, spec.dir);
    let why =
      m.value == null
        ? 'No model opportunities.'
        : key +
          ' measured ' +
          show(m.value) +
          ' across ' +
          m.d +
          ' denominator units. The pooled human rate is ' +
          show(p.value) +
          '.';
    const expected = (m.d * p.n) / p.d;
    if (
      expected >= 5 &&
      [
        'BE',
        'hj28',
        'hjEscapes',
        '3[A]',
        '6[A]',
        'skill54',
        'all236C',
        'crush22',
        'punishMiss',
        'waste',
      ].includes(key)
    ) {
      const ratio = m.n / expected;
      if ((spec.dir !== 'high' && ratio <= 0.15) || (spec.dir !== 'low' && ratio >= 3)) {
        status = 'RED';
        why =
          'Opportunity-adjusted frequency ' +
          ratio.toFixed(2) +
          '× the pooled human rate (expected ' +
          expected.toFixed(1) +
          ').';
      } else if ((spec.dir !== 'high' && ratio <= 0.5) || (spec.dir !== 'low' && ratio >= 2)) {
        status = worse(status, 'YELLOW');
        why = 'Opportunity-adjusted frequency ' + ratio.toFixed(2) + '× the pooled human rate.';
      }
    }
    if (!m.d || !b) why = 'No eligible ' + (!m.d ? 'model' : 'human') + ' opportunities.';
    if (key.endsWith('GroundCrush')) {
      status = m.n ? 'RED' : m.d ? 'GREEN' : 'YELLOW';
      why = 'Engine expectation is zero ground crushes caused by this spell.';
    } else if (m.d && m.d < 5 && spec.scale !== 1000) {
      status = 'YELLOW';
      why = 'Fewer than five eligible model opportunities.';
    }
    if (b && b.samples < 3 && !key.endsWith('GroundCrush')) {
      status = 'YELLOW';
      why = 'Fewer than three human replay estimates.';
    }
    if (spec.normal && (m.d < 30 || p.d < 30)) {
      status = 'YELLOW';
      why = 'Fewer than 30 comparable model or human opportunities.';
    }
    if (key === 'route22' && !p.n) {
      status = 'YELLOW';
      why = 'Exact route unobserved in the reference sample. Treat the route as a technical drill.';
    }
    const previousValue = previous?.metrics?.[key] ?? previous?.pooled?.[key] ?? null;
    const delta =
      Number.isFinite(m.value) && Number.isFinite(previousValue?.value)
        ? m.value - previousValue.value
        : null;
    add(key, status, m, { direction: spec.dir, band: b, pro: p }, why, undefined, {
      previous: previousValue,
      deltaFromPrevious: delta,
    });
  }
  const topMissed = Object.entries<Record<string, number>>(s.punish)
    .filter(([, r]) => r.missedPassive)
    .sort((a, b) => b[1].missedPassive - a[1].missedPassive)
    .slice(0, 5);
  for (const [id, r] of topMissed) {
    const h = pro.punish[id] ?? {},
      n = Object.values(r).reduce((a, b) => a + b, 0),
      d = Object.values<number>(h).reduce((a, b) => a + b, 0);
    const rate = r.missedPassive / n,
      ref = (h.missedPassive ?? 0) / d;
    const level =
      n < 5 || d < 5 ? 'YELLOW' : rate > ref + 0.2 ? 'RED' : rate > ref + 0.1 ? 'YELLOW' : 'GREEN';
    add(
      'punish.' + id,
      level,
      r,
      { pro: h, warningDelta: 0.1, redDelta: 0.2 },
      'Passive misses per reachable non-cancellable recovery opportunity.',
      s.clips['miss.' + id],
    );
  }
  const topClusters = Object.entries<number>(s.clusters)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);
  for (const [id, n] of topClusters) {
    const d = s.counts.midStarts,
      h = pro.clusters[id] ?? 0,
      ref = (h + 0.5) / (pro.counts.midStarts + 1),
      ratio = n / d / ref;
    add(
      'cluster.' + id,
      n >= 5 && ratio >= 3 ? 'RED' : n >= 3 && ratio >= 2 ? 'YELLOW' : 'GREEN',
      { n, d, ratio },
      { proCount: h, proStarts: pro.counts.midStarts, warningRatio: 2, redRatio: 3 },
      'Repeated whiff sequence per attack started within 30 frames of contact.',
      s.clips['cluster.' + id],
    );
  }
  const actions: Record<string, any> = {};
  for (const state of ['neutral', 'offense', 'defense', 'air', 'hitconfirm']) {
    const sample = s.hist[state] ?? {},
      dist = divergence(sample, pro.hist[state] ?? {});
    actions[state] = dist;
    const contributing: import('./combat-metrics.ts').Clip[] = [];
    for (const a of dist.anomalies.filter((a) => a.kind === 'overused'))
      for (const c of s.clips['action.' + state + '.' + a.id] ?? []) {
        topClips(contributing, {
          ...c,
          score: a.observed - a.expected,
          summary:
            c.summary + ' (' + a.observed + ' starts vs ' + a.expected.toFixed(1) + ' expected)',
        });
      }
    const stateEvidence = contributing.length ? contributing : (s.clips['state.' + state] ?? []);
    add(
      'hist.' + state,
      severity(dist.kl, pro.actionKL[state], 'high'),
      dist.kl,
      pro.actionKL[state],
      'Natural-log KL compared with leave-one-replay-out human KL.',
      stateEvidence,
    );
    for (const kind of ['overused', 'underused'])
      for (const a of dist.anomalies.filter((a) => a.kind === kind).slice(0, 5)) {
        const supported = Math.max(a.observed, a.expected) >= 10;
        const level =
          supported && (a.ratio == null || a.ratio >= 6 || a.ratio <= 0.075) ? 'RED' : 'YELLOW';
        const contextKind =
          kind === 'underused' ? 'state.' + state : 'action.' + state + '.' + a.id;
        const clips = (kind === 'underused' ? stateEvidence : (s.clips[contextKind] ?? [])).map(
          (c: Record<string, any>) =>
            kind === 'underused'
              ? {
                  ...c,
                  summary: 'Alternative chosen while ' + a.id + ' was underused; ' + c.summary,
                }
              : c,
        );
        add(
          'moveRatio.' + state + '.' + a.id,
          level,
          a,
          { proShare: pro.distributions[state]?.[a.id] ?? 0, limits: [0.15, 3] },
          kind + ' action in ' + state,
          clips,
        );
      }
  }
  const counts = Object.fromEntries(
    levels.map((l) => [l, findings.filter((g) => g.status === l).length]),
  );
  const comboBuckets = comboBucketsForSide(s);
  return {
    model: label,
    charId: s.charId,
    matches: group.matches,
    wins: group.wins,
    frames: s.frames,
    status: findings.reduce((a, g) => worse(a, g.status), 'GREEN'),
    counts,
    metrics,
    rawCounts,
    scorecard,
    actionHistogram: s.hist,
    actions,
    spellTables: s.spellTables,
    punish: s.punish,
    comboBuckets,
    comboComparison:
      comboBuckets && pro.comboBuckets ? compareComboBuckets(comboBuckets, pro.comboBuckets) : null,
    whiffClusters: s.clusters,
    topMissed,
    topClusters,
    findings,
  };
}
const protocol =
  'Per-character gates use P10/P90 for red and P25/P75 for yellow, in the adverse direction. The human pooled rate is included in the acceptance band. Spell confirmation and true-hit shortfalls of 10/20 percentage points also trigger yellow/red. Fewer than five model event opportunities, fewer than three human estimates or zero opportunities give yellow for evidence collection. Charge, declaration and cast rates are per 1,000 fighting frames. Percentages use 0–100. Counts and denominators are included in JSON.';
export async function audit(
  suite: Record<string, any>,
  human: Record<string, any>,
  {
    previous,
    previousModel,
    standard = true,
    outputDir = out,
    reportStem,
  }: {
    previous?: Record<string, any>;
    previousModel?: string;
    standard?: boolean;
    outputDir?: string;
    reportStem?: string;
  } = {},
) {
  assert.equal(human.audit.heldOutOverlap, 0);
  const profiles: Record<string, any> = {};
  for (const [model, g] of Object.entries<Record<string, any>>(suite.groups)) {
    const champion = previous?.profiles?.[previousModel ?? previous?.primaryModel] ?? previous;
    const prev =
      (previousModel && champion?.charId === g.side.charId
        ? champion
        : previous?.profiles?.[model]) ??
      (champion?.charId === g.side.charId ? champion : previous?.characters?.[g.side.charId]);
    profiles[model] = diagnose(model, g, human.characters[g.side.charId], prev);
  }
  const result = {
    version: 1,
    protocol,
    primaryModel: suite.manifest[0].model,
    baseline: 'human-pro-baseline.json',
    baselineContentSHA256: sha(JSON.stringify(human)),
    baselineSamples: Object.fromEntries(
      Object.entries<Record<string, any>>(human.characters).map(([id, r]) => [id, r.matches]),
    ),
    engine: await spellProperties(),
    pinnedModels: suite.hashes,
    thresholds: {
      bands: { yellow: ['P25', 'P75'], red: ['P10', 'P90'] },
      spellShortfallPP: { yellow: 10, red: 20 },
      moveRatio: { overused: 3, underused: 0.15, redOver: 6, redUnder: 0.075 },
      punishMissDeltaPP: { yellow: 10, red: 20 },
      clusterRatio: { yellow: 2, red: 3 },
    },
    historical: standard && suite.historical ? await previousForensics() : null,
    historicalStrict: suite.historical
      ? { metrics: values(suite.historical), spellTables: suite.historical.spellTables }
      : null,
    noStunReceipts: standard && suite.historical ? await noStunReceipts() : [],
    archivedChampionComparison: standard && suite.historical ? await championComparison() : [],
    matches: suite.manifest,
    profiles,
  };
  const prefix = reportStem ?? (standard ? 'coach-v5-1' : 'coach');
  const md = [
    '# AI coach audit',
    '',
    protocol,
    '',
    'With at least five expected events, a frequency of ≤0.5× or ≥2× the human rate flags yellow for charged attacks, escapes, declarations, 236C, crushes, passive misses and Limit waste. The red thresholds are ≤0.15× or ≥3× in the adverse direction.',
    '',
    'Normal-play big recovery includes a positive hit or a branch-tested legal starter during a post-active 15-frame recovery. Every blocked noncombo default Youmu 623C counts independently of the clone already being active. Only a direct cancel into activating 602 or 605 exempts the cast. Post-guard escapes must clear pressure for eight fighting frames or land a return hit sooner. Passive input uses controllable frames; passive macro share uses recorded policy selections. Clip frames are absolute.',
    '',
    'The audit covers ' +
      suite.manifest.filter((m: Record<string, any>) => m.source === 'live').length +
      ' fresh BO3s and ' +
      suite.manifest.filter((m: Record<string, any>) => m.source === 'archive').length +
      ' archived input tapes, with score and fighting-frame parity on both perspectives. All ' +
      Object.keys(suite.hashes).length +
      ' evaluated checkpoint hashes matched after playback.',
    '',
    '## Verdicts',
    '',
    '| Checkpoint | BO3 | Wins | Verdict | RED | YELLOW | GREEN |',
    '|---|---:|---:|---|---:|---:|---:|',
  ];
  for (const r of Object.values(profiles))
    md.push(
      '| ' +
        basename(r.model, '.json') +
        ' | ' +
        r.matches +
        ' | ' +
        r.wins +
        ' | ' +
        colors[r.status] +
        ' ' +
        r.status +
        ' | ' +
        [r.counts.RED, r.counts.YELLOW, r.counts.GREEN].join(' | ') +
        ' |',
    );
  if (result.archivedChampionComparison.length) {
    const old = result.archivedChampionComparison,
      live = suite.manifest.filter((m: Record<string, any>) => m.suite === 'direct');
    md.push(
      '',
      'U420 vs V4.4 U480 · ' +
        old.filter((m) => m.score[0] === 2).length +
        '/' +
        old.length +
        ' archived BO3 wins (seeds 1–10) and ' +
        live.filter((m: Record<string, any>) => m.score[0] === 2).length +
        '/' +
        live.length +
        ' fresh BO3 wins. The archived head-to-head games contribute only to this score comparison.',
    );
  }
  md.push(
    '',
    '## Youmu spell properties',
    '',
    '| Action | Card | Cost | Name | Body spirit on active poses |',
    '|---:|---:|---:|---|---|',
  );
  for (const x of result.engine.actions)
    md.push(
      '| ' +
        [
          x.id,
          x.card ?? '—',
          x.cost ?? '—',
          x.name ?? 'No independent card entry',
          [...new Set(x.bodyAttackFrames.map((p) => p.spirit))].join(', ') || '—',
        ].join(' | ') +
        ' |',
    );
  md.push(
    '',
    result.engine.guardRule.explanation,
    '',
    '603 and 604 both deal zero spirit damage on grounded guard. The 603 opener cannot be air-blocked. An air block of 604 costs 100 spirit per contact. 602 and 605 start clone timers of 240f and 600f.',
  );
  if (result.historicalStrict) {
    md.push(
      '',
      '## Archived U379 and U420',
      '',
      ...[
        ['best', 'U379'],
        ['final', 'U420'],
      ].map(([k, l]) => {
        const x = result.historical![k];
        return (
          l +
          ' in 160 BO3s: charged 6[A] ' +
          x.charges[302] +
          '/' +
          x.starts[302] +
          ' 6A starts, charged 3[A] ' +
          x.charges[304] +
          '/' +
          x.starts[304] +
          ' 3A starts, 6[A] instant crushes ' +
          x.instant[302] +
          '.'
        );
      }),
      '',
      'The A-button latch in Lzn and Azn clears on release. The PPO executor can hold A through the charge branch with macro 53. The training run set the charged instant-crush bonus to 0. Its uncovered-charge penalty applies to unsuccessful unblocked attempts. The data identify the change in hold frequency; they do not isolate a causal training coefficient.',
      '',
      '| Spell | Confirmed casts | Raw casts | True hits | Chip only | Whiffs |',
      '|---|---:|---:|---:|---:|---:|',
    );
    for (const id of [603, 604]) {
      const p = result.historicalStrict.metrics,
        k = 'spell' + id;
      md.push(
        '| ' +
          [
            id,
            ...['Confirm', 'Raw', 'Hit', 'ChipOnly', 'Whiff'].map((s) =>
              p[k + s] ? p[k + s].n + '/' + p[k + s].d : '—',
            ),
          ].join(' | ') +
          ' |',
      );
    }
    md.push(
      '',
      'The original report counted a damaging combo event as a hit. One cast of each spell dealt damage in Typhoon without putting the defender into hitstun.',
    );
    for (const e of result.noStunReceipts) {
      const h = e.receipts[0];
      md.push(
        '- ' +
          e.spell +
          ' vs ' +
          e.tag +
          ', seed ' +
          e.seed +
          ', R' +
          (h.round + 1) +
          ', f' +
          h.frame +
          ' · ' +
          h.damage +
          ' HP on first damage receipt, defender action ' +
          h.before +
          ' → ' +
          h.after +
          '.',
      );
    }
  }
  for (const r of Object.values(profiles)) {
    md.push(
      '',
      '## ' + basename(r.model, '.json'),
      '',
      '| Gate | Verdict | Model | Human target |',
      '|---|---|---:|---|',
    );
    for (const f of r.findings) {
      const o = f.observation,
        t = f.target;
      const observed =
        o?.d !== undefined && 'value' in o
          ? show(o.value) + ' (' + o.n + '/' + o.d + ')'
          : typeof o === 'number'
            ? show(o)
            : JSON.stringify(o);
      const target = t?.band
        ? show(t.pro.value) + ' · P10–P90 ' + show(t.band.P10) + '–' + show(t.band.P90)
        : t?.P50 != null
          ? 'P50 ' + show(t.P50)
          : JSON.stringify(t);
      md.push(
        '| ' +
          f.key +
          ' | ' +
          colors[f.status] +
          ' ' +
          f.status +
          ' | ' +
          observed +
          (f.deltaFromPrevious != null
            ? ' (previous ' + show(f.previous.value) + ', Δ ' + show(f.deltaFromPrevious) + ')'
            : '') +
          ' | ' +
          target +
          ' |',
      );
    }
    md.push('', '<details><summary>Prescriptions and ranked frame clips</summary>', '');
    for (const f of r.findings.filter((x: Record<string, any>) => x.status !== 'GREEN')) {
      md.push(
        '',
        '### ' + colors[f.status] + ' ' + f.key,
        '',
        f.why + ' ' + f.prescription.suggestedAction,
      );
      if (f.status === 'RED')
        for (const c of f.clips)
          md.push(
            '- ' +
              c.matchLabel +
              ', R' +
              (c.round + 1) +
              ', f' +
              c.startFrame +
              '–' +
              c.endFrame +
              ', ' +
              c.spacingPx +
              'px · ' +
              c.summary,
          );
    }
    md.push('', '</details>');
  }
  const diagnostic = JSON.stringify(result) + '\n',
    markdown = md.join('\n') + '\n';
  for (const name of new Set(reportStem ? [prefix] : [prefix, 'coach'])) {
    await save(join(outputDir, name + '-diagnosis.json'), diagnostic);
    await save(join(outputDir, name + '-report.md'), markdown);
  }
  return result;
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const { values: a } = parseArgs({
    options: {
      model: { type: 'string' },
      opponent: { type: 'string' },
      matches: { type: 'string' },
      seed: { type: 'string' },
      previous: { type: 'string' },
      'previous-model': { type: 'string' },
      baseline: { type: 'string' },
    },
  });
  const matches = Number(a.matches ?? 2),
    seed = Number(a.seed ?? 101);
  assert.ok(Number.isSafeInteger(matches) && matches > 0 && Number.isSafeInteger(seed));
  const suite = await collectSuite({ ...a, matches, seed });
  const human = await json(
    a.baseline ?? join(out, '../../benchmarks/baselines/human-pro-baseline.json'),
  );
  await audit(suite, human, {
    standard: !a.model,
    previous: a.previous ? await json(a.previous) : null,
    previousModel: a['previous-model'],
  });
}
