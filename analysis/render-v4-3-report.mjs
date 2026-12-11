// V4.3 历史报告渲染模块。
// 为总报告和中立专项报告生成文本。
const dec = (n) => (n == null ? '—' : Number(n).toFixed(2));
const pct = (n) => (n == null ? '—' : dec(n * 100) + '%');
const frac = (n, d) => (d ? n + '/' + d + ' (' + pct(n / d) + ')' : n + '/0 (—)');
const wins = (r) => (r ? r.wins + '/' + r.matches : '—');
const table = (columns, rows) =>
  [columns, columns.map(() => '---'), ...rows]
    .map((row) => '| ' + row.join(' | ') + ' |')
    .join('\n');
const comparisons = ['best', 'final', 'v42', 'v41-best', 'v41-final', 'allround1'];
const models = comparisons.slice(0, 3);
const v2Names = {
  'sakuya-v2': 'Sakuya V2 final',
  'yuyuko-v2': 'Yuyuko V2 final',
  'reimu-v2': 'Reimu V2 final',
  'remilia-v2': 'Remilia V2 final',
  'iku-v2': 'Iku V2 best',
  'iku-boss': 'Iku V1 final (Boss)',
};
const original = ['sakuya-final', 'remilia-best', 'remilia-final', 'allround1-final'];
const legacy = ['sakuya-final', 'remilia-final', 'yuyuko-best', 'iku-bc', 'iku-final'];

function forensicRows(r, labels) {
  const rows = models.map((id) => [labels[id], 'V2 Rival 60', r.forensic[id].v2.pooled]);
  rows.push([labels.human, '40 human replays', r.forensic.human.pooled]);
  for (const key of ['pooled', ...legacy])
    for (const id of models) {
      rows.push([
        labels[id],
        key === 'pooled' ? 'Legacy V1 five' : key,
        r.forensic[id].legacy[key],
      ]);
    }
  return rows;
}

export function renderReport(r, labels) {
  const winners = r.selection.checkpoint;
  const get = (id) => r.combat[id] ?? r.comparisonCombat[id];
  const title = (ids) => ids.map((id) => labels[id]);
  const forensic = forensicRows(r, labels);
  const forensicsRows = (fn) => forensic.flatMap(([id, scope, value]) => fn(id, scope, value));
  const standard = Object.keys(get('best').standard);
  const twoC = r.historical.human2300PlusCrush22B;
  const narrative = [
    '# Youmu PPO Macro V4_3 Step 5 evaluation',
    '**Showcase checkpoint · ' +
      labels[winners] +
      '**. The decision used ' +
      r.selection.decisiveMetric +
      '. U359 and U360 won ' +
      wins(get('best').v2Total) +
      ' and ' +
      wins(get('final').v2Total) +
      ' on the V2 rivals. Against U240 directly, they won ' +
      wins(get('best').direct.v42) +
      ' and ' +
      wins(get('final').direct.v42) +
      '. U359 won ' +
      wins(get('best').direct.final) +
      ' with U360 on P2.',
    '## Held-out capabilities',
    'Pressure uses 80 ordered keys and 160 main trials at seed 7 and horizon 90f. Combo uses 30 corner and 30 midscreen anchors at seed 7 and horizon 200f. Tech catch uses 40 anchors and 120 fixed response branches with a 90f horizon. Clean punish requires a post-tech hit and zero return hits in its 45f window. Human 2500 rows use natural replay windows.',
    table(
      [
        'Model',
        'Spirit damage',
        'Hit',
        'CH',
        'Escape catch',
        'Stuffed',
        'Charged 3A starts',
        'Naked charged 3A',
      ],
      [...comparisons, 'human'].map((id) => {
        const p = r.benchmarks[id].pressure;
        return [
          labels[id],
          dec(p.spiritDamage),
          pct(p.hit),
          pct(p.counter),
          frac(p.catches, p.activated),
          pct(p.stuffed),
          p.starts3A === undefined ? '—' : frac(p.charged3A, p.starts3A),
          p.nakedCharged3A === undefined ? '—' : frac(p.nakedCharged3A, p.starts3A),
        ];
      }),
    ),
    'Charged 3A uses the historical action 304 sequence 0 → 1 count divided by starts. A naked charge starts without live Myon 2C cover and with the defender outside hitstun, knockdown, tech and guard. The naked rate uses the same denominator.',
    table(
      [
        'Model',
        'Limit 100',
        'Corner Limit 100',
        'Damage',
        'Spell finish',
        'Top five share',
        'Tech catch',
        'Clean punish',
      ],
      [...comparisons, 'human'].map((id) => {
        const { combo: c, tech: t } = r.benchmarks[id];
        return [
          labels[id],
          pct(c.limitRate),
          pct(c.corner.limitRate),
          dec(c.damage),
          pct(c.spellFinisher),
          pct(c.top5Share),
          frac(Math.round(t.n * t.hit), t.n),
          frac(t.clean, t.n),
        ];
      }),
    ),
    'Verified ' +
      r.holdout.heldSets +
      ' held-out sets and ' +
      r.holdout.pinnedReplayIds +
      ' pinned replay hashes. Zero overlap by set, replay ID or SHA-256 in the V4_3 rollout snapshot pools and Youmu BC data.',
    table(
      ['Training source', 'Samples', 'Synthetic', 'Set overlap', 'ID overlap', 'Hash overlap'],
      [...Object.entries(r.holdout.pools), ...Object.entries(r.holdout.bcData)].map(([key, x]) => [
        key,
        x.snapshots ?? x.replayIds,
        x.synthetic ?? 0,
        x.overlap.sets,
        x.overlap.replayIds,
        x.overlap.sha256,
      ]),
    ),
    '## BO3 combat',
    r.battleProtocol.newSets +
      ' new sets completed with Youmu on P1. Standard uses the archived card lists and seed order. The neural rows use seeds 1–20 against V1 final and 1–10 against Combo1 final. All other matchups use seeds 1–10. Original Rival, V2 Rival and head-to-head use mainstream deck slot 0 and 0.6 action and button temperatures on both sides.',
    'Standard history uses P1 action/button temperatures 0.6/1.0 and neural P2 0.5/0.8. The full 0.6 Standard also reruns both neural opponents at 0.6. The seven Lua matchups share results because the Youmu macro policy samples its macro and delay heads at 0.6 in both protocols and Lua has no neural sampling temperature.',
    table(
      ['Standard opponent or suite', ...title(comparisons)],
      [
        ...standard.map((key) => [
          { sakuya: 'Lua Sakuya', yuyuko: 'Lua Yuyuko' }[key] ?? key,
          ...comparisons.map((id) => wins(get(id).standard[key])),
        ]),
        ...[
          ['Standard 100, historical', 'standardTotal'],
          ['Common 90, historical', 'common'],
          ['Standard 100, 0.6', 'standardTotal06'],
          ['Common 90, 0.6', 'common06'],
        ].map(([label, key]) => [label, ...comparisons.map((id) => wins(get(id)[key]))]),
      ],
    ),
    table(
      ['Original Rival 40', ...title(comparisons)],
      [
        ...original.map((key) => [key, ...comparisons.map((id) => wins(get(id).rivals[key]))]),
        ['Pooled', ...comparisons.map((id) => wins(get(id).originalRivals ?? get(id).rivalsTotal))],
      ],
    ),
    'The requested Remilia V1 best file has the same SHA-256 as the V1 best alias used in the U240 report.',
    table(
      ['V2 Rival 60', ...title(models)],
      [
        ...Object.entries(v2Names).map(([key, name]) => [
          name,
          ...models.map((id) => wins(get(id).v2[key])),
        ]),
        ['Pooled', ...models.map((id) => wins(get(id).v2Total))],
      ],
    ),
    'The co-evolution reference put the rival on P1. The fresh U240 results above use Youmu on P1.',
    table(
      [
        'Model vs Boss Iku',
        'Sets',
        'Rounds won / played',
        'Mean damage dealt',
        'Mean damage taken',
      ],
      models.map((id) => {
        const m = get(id).v2['iku-boss'];
        return [
          labels[id],
          wins(m),
          m.roundsWon + '/' + (m.roundsWon + m.roundsLost),
          dec(m.avgDmgDealt),
          dec(m.avgDmgTaken),
        ];
      }),
    ),
    table(
      ['P1', 'P2', 'P1 won', 'P1 rounds / P2 rounds'],
      [
        ['best', 'v42'],
        ['final', 'v42'],
        ['best', 'final'],
      ].map(([id, opp]) => {
        const m = get(id).direct[opp];
        return [labels[id], labels[opp], wins(m), m.roundsWon + ' / ' + m.roundsLost];
      }),
    ),
    '## Common 90 spirit and flight',
    table(
      [
        'Model',
        'Scope',
        'Fighting frames',
        'Low spirit ≤200',
        'Zero spirit',
        'Flight frames',
        'Flight spirit total / set',
        'Self crushes',
      ],
      [
        ...models.slice(0, 2).map((id) => [labels[id], '0.6', get(id).common06]),
        ...comparisons.map((id) => [labels[id], 'Historical temperature', get(id).common]),
        [labels.human, '40 replays', r.humanEconomy],
      ].map(([id, scope, m]) => [
        id,
        scope,
        m.fightingFrames,
        pct(m.lowSpiritShare),
        pct(m.zeroSpiritShare),
        pct(m.flightFrameShare),
        m.flightSpiritSpent + ' / ' + dec(m.flightSpiritSpentPerMatch),
        m.selfGuardCrushes,
      ]),
    ),
    '## Neutral',
    '[Full neutral benchmark](./neutral-benchmark-v4-3.md) includes every historical metric, pooled suites and rival-level rows.',
    '## Six-point frame-level forensic audit',
    'Pooled V2 rows use the exact same opponents, sides, decks, seeds, temperatures, frame windows and observers for all three checkpoints. Legacy rows use Sakuya V1 final, Remilia V1 final, Yuyuko V1 best, Iku BC and Boss Iku. Human 2500 uses the same 40 replays and in-band perspectives as V4_2.',
    '### 1. Guard-crush follow-ups',
    'A successful guard contact that puts the defender in 143 or 145 starts the window. The opener must land before the defender exits crush stun. Mean damage follows the engine combo counter through the conversion.',
    table(
      [
        'Model',
        'Scope',
        'Crush source',
        'Converted / crushes',
        'Direct 2C / crushes',
        'j.2A → 2C',
        'Mean converted damage',
        'Mean j.2A → 2C damage',
      ],
      forensicsRows((id, scope, m) =>
        Object.entries(m.guardCrush).map(([key, x]) => [
          id,
          scope,
          { all: 'All', by22B: '22B (560)', other: 'Melee / other' }[key],
          frac(x.converted, x.count),
          frac(x.twoC, x.count),
          x.j2aTwoC,
          dec(x.meanDamage),
          dec(x.meanJ2aTwoCDamage),
        ]),
      ).concat([
        [
          'V4_2 final',
          'Historical supplied',
          '22B (560)',
          frac(16, 27),
          frac(0, 27),
          '—',
          '805.60',
          '—',
        ],
        [
          'Human 2300+',
          'Historical supplied',
          '22B (560)',
          frac(twoC.converted, twoC.count),
          frac(twoC.twoC, twoC.count),
          twoC.j2aTwoC,
          dec(twoC.meanDamage),
          dec(twoC.meanJ2aTwoCDamage),
        ],
      ]),
    ),
    '### 2. 236C and 236B usage and safety',
    'Gapless links reach their first contact before the defender leaves guard. Gapped links have a guard exit before contact or during the first 40 frames of a missed cast. Punish and graze can both occur on one cast.',
    table(
      [
        'Model',
        'Scope',
        'Move',
        'Starts',
        'Cancels',
        'Gapless',
        'Gapped',
        'Punished',
        'Grazed',
        'Either',
      ],
      forensicsRows((id, scope, m) =>
        Object.entries(m.supers).map(([key, x]) => [
          id,
          scope,
          key,
          x.cast,
          x.cancels,
          x.gapless,
          x.gapped,
          frac(x.punished, x.cast),
          frac(x.grazed, x.cast),
          frac(x.either, x.cast),
        ]),
      ),
    ),
    '### 3. Per-rival distribution and Boss Iku',
    'Entropy is in bits over action starts. Macro choices are shown separately because the historical A + 623C collapse used policy macro choices. A blocked 623C punish is incoming damage within 45f of its first block and before exiting 521.',
    table(
      [
        'Model',
        'Rival',
        'Attack starts',
        'Entropy',
        'Top 2 engine IDs / share',
        'Macro top 2 / share',
        '623C share',
        'Blocked 623C punished',
        'bPer1k',
        'cPer1k',
        'approachPer1k',
      ],
      [
        ...models.flatMap((id) =>
          Object.entries(v2Names).map(([key, name]) => {
            const a = r.forensic[id].v2[key].attacks,
              s = a.uses623C,
              b = get(id).v2[key],
              n = b.neutral.metrics,
              m = b.attackMacroDistribution;
            return [
              labels[id],
              name,
              a.total,
              dec(a.entropy),
              a.topTwo.map(([id]) => id).join(' + ') + ' / ' + pct(a.topTwoShare),
              m.topTwo.map(([id]) => id).join(' + ') + ' / ' + pct(m.topTwoShare),
              frac(s.cast, a.total),
              frac(s.blockedPunished, s.blocked),
              dec(n.bPer1k),
              dec(n.cPer1k),
              dec(n.approachPer1k),
            ];
          }),
        ),
        (() => {
          const a = r.forensic.human.pooled.attacks,
            s = a.uses623C,
            n = r.humanNeutral.metrics;
          return [
            labels.human,
            '40 replays',
            a.total,
            dec(a.entropy),
            a.topTwo.map(([id]) => id).join(' + ') + ' / ' + pct(a.topTwoShare),
            '—',
            frac(s.cast, a.total),
            frac(s.blockedPunished, s.blocked),
            dec(n.bPer1k),
            dec(n.cPer1k),
            dec(n.approachPer1k),
          ];
        })(),
      ],
    ),
    'The supplied historical Iku figure is 97.3% A + 623C. The V4_2 report JSON records ' +
      pct(r.historical.v42Iku.archivedBossTopTwoMacroShare) +
      ' against Boss Iku and ' +
      pct(r.historical.v42Iku.archivedBCTopTwoMacroShare) +
      ' against Iku BC, with 0.00 neutral B starts per 1k in both cases. The table uses fresh matched U240 results.',
    '### 4. Remilia 22B defense',
    'A clean block puts Youmu in guard without a crush. A punish requires damage while Remilia is still in rebound action 564. The historical window is reproduced when 45f starts at the block. The second column starts its 45f window at rebound entry.',
    table(
      [
        'Model',
        'Remilia',
        '22B starts',
        'CH eaten',
        'Clean blocks',
        'Blocked rebounds',
        '45f from block',
        '45f from rebound',
      ],
      [
        ...models.flatMap((id) =>
          [
            ['V2 final', r.forensic[id].v2['remilia-v2']],
            ['V1 final', r.forensic[id].legacy['remilia-final']],
          ].map(([scope, m]) => [labels[id], scope, m.remilia22B]),
        ),
        [labels.human, 'Human Remilia', r.forensic.human['remilia-final'].remilia22B],
      ]
        .map(([id, scope, x]) => [
          id,
          scope,
          x.uses,
          x.counterHits,
          x.cleanBlocks,
          x.blockedRebounds,
          frac(x.punishedRebounds, x.blockedRebounds),
          frac(x.punishedFromReboundStart, x.blockedRebounds),
        ])
        .concat([['V4_2 final', 'Historical supplied', '—', 37, '—', '—', frac(0, 65), '—']]),
    ),
    '### 5. Air pressure and j.6A → j.6C',
    'The V4_2 close-string observer requires at least three continuous guard contacts within 180 px. An air string includes a player-body contact by airborne Youmu. Gapped j.6C share divides by all next attacks within 45f after guarded j.6A. The historical baselines are 17/85 (20.00%) for U240 on the five rivals and 1/76 (1.32%) for Human 2500.',
    table(
      [
        'Model',
        'Scope',
        '3+ strings / 10k',
        'Mean hits',
        'Spirit total / mean',
        'Guarded j.6A',
        'Gapped j.6C / follow-ups',
        'Gapless j.6C',
        'Air strings / 10k',
      ],
      forensicsRows((id, scope, m) => {
        const a = m.airPressure;
        return [
          [
            id,
            scope,
            a.strings + ' / ' + dec(a.stringsPer10k),
            dec(a.meanHits),
            a.spiritDrained + ' / ' + dec(a.meanSpirit),
            a.guardedJ6A,
            frac(a.gappedJ6C, a.followups),
            a.gaplessJ6C,
            a.airStrings + ' / ' + dec(a.airStringsPer10k),
          ],
        ];
      }),
    ),
    '### 6. Spell confirmation and projectile defense',
    'The spell observer attributes player and spawned-object contacts to each offensive cast. Block-only requires zero HP damage and no crush. Chip-only, crush-only and pure whiff have separate bins. Tech or knockdown and far (>500 px) are measured at activation and can overlap. Confirmed hit requires a prior hit within 35f and the target still in hitstun. The 3A column counts unconfirmed direct transitions from 304/307 to 603/604.',
    table(
      [
        'Model',
        'Scope',
        'Action',
        'Casts',
        'Hit',
        'Block only',
        'Chip only',
        'Crush only',
        'Whiff',
        'Tech / tech or down',
        'Far whiff',
        'Confirmed hit',
        'Unconfirmed 3A block / whiff',
      ],
      forensicsRows((id, scope, m) => {
        const s = m.spellCards;
        const cells = (key, x) => [
          id,
          scope,
          key,
          x.casts,
          x.hits,
          x.blockOnly,
          x.chipOnly,
          x.crushOnly,
          x.pureWhiffs,
          x.techWhiffs + ' / ' + x.techOrKnockdownWhiffs,
          x.farWhiffs,
          x.confirmedHits,
          x.unconfirmed3ABlocks + ' / ' + x.unconfirmed3AWhiffs,
        ];
        return [
          cells('All', s),
          ...(['V2 Rival 60', '40 human replays', 'Legacy V1 five'].includes(scope)
            ? Object.entries(s.byId).map(([k, x]) => cells(k, x))
            : []),
        ];
      }),
    ),
    table(
      [
        'Model',
        'Scope',
        'Clone spell',
        'Casts',
        'Active frames',
        'HP damage dealt',
        'Guard crushes',
      ],
      forensicsRows((id, scope, m) =>
        Object.entries(m.clones ?? {}).map(([spell, x]) => [
          id,
          scope,
          { 602: '602 幽明之苦轮', 605: '605 幽明求闻持聪明之法' }[spell],
          x.casts,
          x.activeFrames,
          x.damage,
          x.guardCrushes,
        ]),
      ),
    ),
    table(
      ['Model', 'Scope', 'Charged 3A', 'Uncovered', 'Covered', 'Per BO3'],
      forensicsRows((id, scope, m) =>
        m.charged3A
          ? [
              [
                id,
                scope,
                m.charged3A.total,
                m.charged3A.uncovered,
                m.charged3A.covered,
                dec(m.charged3A.perBO3),
              ],
            ]
          : [],
      ),
    ),
    'Far back uses horizontal back input on clear fighting frames beyond 400 px. The archived V4_2 far-back column read the vertical bits of engine input words. Both rates are provided for continuity. Block and graze rates count opposing projectile engine contacts per 10,000 fighting frames.',
    table(
      [
        'Model',
        'Scope',
        'Far back',
        'Legacy input bits',
        'Blocks / 10k',
        'Grazes / 10k',
        'Graze / block',
      ],
      forensicsRows((id, scope, m) => {
        const x = m.bulletDefense;
        return [
          [
            id,
            scope,
            frac(x.farBack, x.eligibleFarFrames),
            pct(x.legacyFarBackRate),
            dec(x.blocksPer10k),
            dec(x.grazesPer10k),
            dec(x.grazeToBlock),
          ],
        ];
      }),
    ),
    '[Structured evaluation](./ppo-macro-v4-3-report.json) · [Neutral benchmark](./neutral-benchmark-v4-3.md)',
  ];
  return narrative.join('\n\n') + '\n';
}

export function renderNeutral(r, prior, labels) {
  const groups = [];
  function add(id, scope, entry) {
    if (entry) groups.push([labels[id], scope, entry]);
  }
  for (const id of models) {
    const m = r.combat[id];
    if (id !== 'v42') {
      add(id, 'Standard 100, historical', m.standardTotal);
      add(id, 'Common 90, historical', m.common);
      add(id, 'Standard 100, 0.6', m.standardTotal06);
      add(id, 'Common 90, 0.6', m.common06);
      for (const [key, x] of Object.entries(m.standard)) add(id, 'Standard / ' + key, x);
      for (const [key, x] of Object.entries(m.standard06))
        if (!x.equivalentTemperature) add(id, 'Standard 0.6 / ' + key, x);
      for (const key of original) add(id, 'Original / ' + key, m.rivals[key]);
    }
    add(id, 'Original Rival 40', m.originalRivals);
    add(id, 'V2 Rival 60', m.v2Total);
    for (const [key, name] of Object.entries(v2Names)) add(id, name, m.v2[key]);
  }
  const sections = [
    [
      'Movement and approaches',
      ['flightShare', 'approachPer1k', 'approachIntercepted', 'cleanHit', 'guard'],
    ],
    [
      'Shot starts and 35-frame risk',
      ['bPer1k', 'cPer1k', 'bShotPunishedRate', 'bCancelHjPunishedRate', 'cShotPunishedRate'],
    ],
    [
      'Melee entries',
      [
        'bulletCoverEntry',
        'entryDirectHit',
        'entrySafeBlockstring',
        'entrySingleGuard',
        'meleeWhiff',
        'meleeIntercepted',
      ],
    ],
  ];
  let text = prior
    .replace('# Youmu neutral benchmark', '# Youmu neutral benchmark · V4_3')
    .replace(/^\| best \//gm, '| V4_1 best /')
    .replace(/^\| final \//gm, '| V4_1 final /')
    .replace(/^\| allround1 \//gm, '| Allround1 final /')
    .replace(/^\| humanopp1 \//gm, '| Humanopp1 final /');
  for (const [title, keys] of sections) {
    const start = text.indexOf('## ' + title + '\n'),
      end = text.indexOf('\n## ', start + 3);
    const insertion = groups
      .map(
        ([id, scope, row]) =>
          '| ' +
          [
            id + ' / ' + scope,
            row.matches,
            ...keys.map((key) => dec(row.neutral.metrics[key])),
          ].join(' | ') +
          ' |',
      )
      .join('\n');
    text = text.slice(0, end).trimEnd() + '\n' + insertion + '\n\n' + text.slice(end + 1);
  }
  return (
    text.trimEnd() +
    '\n\n## V4_3 suites and matched V2 projectile defense\n\n' +
    table(
      [
        'Model',
        'Scope',
        'B punished 0–35f',
        'Safe entry',
        'Blocks / 10k',
        'Grazes / 10k',
        'Graze / block',
      ],
      groups.map(([id, scope, row]) => {
        const n = row.neutral.counts,
          p = row.projectile;
        return [
          id,
          scope,
          frac(n.bHit, n.shotsB),
          frac(n.string, n.entry),
          dec(p?.blocksPer10k),
          dec(p?.grazesPer10k),
          dec(p?.grazeToBlock),
        ];
      }),
    ) +
    '\n'
  );
}
