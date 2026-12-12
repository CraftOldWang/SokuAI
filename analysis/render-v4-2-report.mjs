// V4.2 历史报告渲染入口。
// 拼接各节及中立评测内容，写入该版本的 Markdown 报告。
import { readFile, writeFile } from 'node:fs/promises';

const pct = (n) => (n == null ? '—' : (n * 100).toFixed(2) + '%');
const dec = (n) => (n == null ? '—' : n.toFixed(2));
const frac = (n, d) => (d ? n + '/' + d + ' (' + pct(n / d) + ')' : '—');
const table = (columns, rows) =>
  [columns, columns.map(() => '---'), ...rows]
    .map((row) => '| ' + row.join(' | ') + ' |')
    .join('\n');
const matchCell = (row) => (row ? row.wins + '/' + row.matches : '—');
const replayName = (key) =>
  ({
    v1_final: 'V1 final',
    yuyuko: 'Lua Yuyuko',
    sakuya: 'Lua Sakuya',
    'iku-final': 'Iku PPO final (boss)',
    'iku-bc': 'Iku BC',
    'yuyuko-best': 'Yuyuko PPO best U79',
    'reimu-final': 'Reimu PPO final U160',
    'v4-1-final': 'V4_1 final (P2)',
  })[key] ?? key;
const projectileCells = (r) => [dec(r?.blocksPer10k), dec(r?.grazesPer10k), dec(r?.grazeToBlock)];

export async function renderV42Report({
  root,
  report,
  labels,
  standard,
  original,
  highGuard,
  direct,
  comparisons,
  auditedCombat,
  neutralPrior,
  gameDir,
}) {
  const { selection, holdout, benchmarks, combat, forensic, replayProofs } = report;
  const selected = selection.checkpoint;
  const combatIds = ['best', 'final', 'v41-best', 'v41-final', 'allround1', 'humanopp1'];
  const comparisonsById = { ...comparisons, ...combat };
  const neutralTable = table(
    [
      'Model',
      'Scope',
      'B punished 0–35f',
      'Safe entry',
      'Blocks / 10k',
      'Grazes / 10k',
      'Graze / block',
    ],
    [...combatIds, 'human'].flatMap((id) => {
      if (id === 'human') {
        const { counts: n } = neutralPrior.groups.find((r) => r.label === 'Human 2500');
        return [
          [
            labels[id],
            '40 human replays',
            frac(n.bHit, n.shotsB),
            frac(n.string, n.entry),
            ...projectileCells(forensic.human.pooled),
          ],
        ];
      }
      const r = comparisonsById[id];
      return [
        ['Standard', r.standardTotal],
        ['Common 90', r.common],
        ['Lua Sakuya', r.standard.sakuya],
        ['Rival Sakuya final', r.rivals['sakuya-final']],
      ]
        .filter(([, row]) => row)
        .map(([key, row]) => {
          const { counts: n } = row.neutral;
          const a =
            row.projectile ??
            (key === 'Rival Sakuya final' ? auditedCombat[id]?.['sakuya-final']?.projectile : null);
          return [
            labels[id],
            key,
            frac(n.bHit, n.shotsB),
            frac(n.string, n.entry),
            ...projectileCells(a),
          ];
        });
    }),
  );
  const neutralFile = root + 'neutral-benchmark-v4-2.md';
  await writeFile(
    neutralFile,
    (await readFile(neutralFile, 'utf8')) +
      '\n## Standard and Sakuya projectile defense\n\n' +
      'Projectile contacts are engine events from opponent-owned objects per 10,000 fighting frames. Historical rows show rates where the input trace was available.\n\n' +
      neutralTable +
      '\n',
  );

  const forensicEntries = Object.entries(forensic).flatMap(([id, group]) =>
    Object.entries(group).map(([key, row]) => [labels[id] ?? id, key, row]),
  );
  const before = forensic['v41-final'].pooled,
    after = forensic[selected].pooled;
  const beforeSakuya = forensic['v41-final']['sakuya-final'],
    afterSakuya = forensic[selected]['sakuya-final'];
  const sections = [
    '# Youmu PPO Macro V4_2 evaluation',
    '**Showcase checkpoint: ' +
      labels[selected] +
      '**. Across the 190 BO3 per checkpoint, U223 won ' +
      selection.best[0] +
      ' and U240 won ' +
      selection.final[0] +
      '. U223 led the standard suite ' +
      matchCell(combat.best.standardTotal) +
      ' to ' +
      matchCell(combat.final.standardTotal) +
      '. U240 led both Rival suites and the V4_1 head-to-head, landed more Limit 100 combos, and had a lower spell whiff rate across the five audited rivals.',
    '## Held-out capabilities',
    'V4_1 snapshot keys, order, seeds and horizons match. Pressure uses 80 anchors with 160 main trials. Combo uses 60 anchors split 30 corner and 30 midscreen. Tech catch uses 40 anchors with 120 branches. Clean punish means a post-tech hit with zero return hits in the 45-frame observation window, over all branches. Human 2500 uses natural replay windows.',
    table(
      ['Model', 'Mean spirit damage', 'Hit', 'CH', 'Escape catch', 'Stuffed', 'Charged 3A'],
      Object.entries(benchmarks).map(([id, { pressure: r }]) => [
        labels[id],
        dec(r.spiritDamage),
        pct(r.hit),
        pct(r.counter),
        frac(r.catches, r.activated),
        pct(r.stuffed),
        frac(r.charged3A, r.starts3A),
      ]),
    ),
    table(
      [
        'Model',
        'Limit 100',
        'Corner Limit 100',
        'Mean damage',
        'Spell finish',
        'Top 5 share',
        'Tech catch',
        'Clean punish',
      ],
      Object.entries(benchmarks).map(([id, { combo: r, tech: h }]) => [
        labels[id],
        pct(r.limitRate),
        pct(r.corner.limitRate),
        dec(r.damage),
        pct(r.spellFinisher),
        pct(r.top5Share),
        frac(Math.round(h.n * h.hit), h.n),
        h.clean == null ? '—' : frac(h.clean, h.n),
      ]),
    ),
    'The benchmarks use ' +
      holdout.heldSets +
      ' held-out sets and ' +
      holdout.heldReplayIds +
      ' replay IDs. The three snapshot pools and ' +
      holdout.trainingReplaysChecked +
      ' source replays for the BC initialization and auxiliary policy have zero overlap by set ID, replay ID or SHA-256.',
    '## BO3 combat',
    'Standard uses the V4_1 card lists and seeds 1–20 against V1 final and 1–10 everywhere else. Rival and head-to-head sets use seeds 1–10, slot 0 mainstream 20-card decks and 0.6 for both sides’ action and button temperatures. Youmu is P1.',
    table(
      ['Opponent or suite', ...combatIds.map((id) => labels[id])],
      [...standard, ...original, ...highGuard, ...direct]
        .map((key) => [
          replayName(key),
          ...combatIds.map((id) =>
            matchCell(
              comparisonsById[id].standard[key] ??
                comparisonsById[id].rivals[key] ??
                auditedCombat[id]?.[key],
            ),
          ),
        ])
        .concat([
          [
            'Standard total',
            ...combatIds.map((id) => matchCell(comparisonsById[id].standardTotal)),
          ],
          ['Common standard 90', ...combatIds.map((id) => matchCell(comparisonsById[id].common))],
          [
            'Original Rival 40',
            ...combatIds.map((id) =>
              matchCell(comparisonsById[id].originalRivals ?? comparisonsById[id].rivalsTotal),
            ),
          ],
          ['New Rival 40', ...combatIds.map((id) => matchCell(comparisonsById[id].highGuard))],
        ]),
    ),
    'Historical boss result was V4_1 final 0/10 with Iku on P1. The boss row also includes the fresh V4_1 final comparison with Youmu on P1.',
    table(
      ['Model vs Iku PPO final', 'Set wins', 'Rounds won', 'Mean damage dealt / taken'],
      ['v41-final', 'best', 'final'].map((id) => {
        const row = combat[id]?.rivals['iku-final'] ?? auditedCombat[id]['iku-final'];
        return [
          labels[id],
          matchCell(row),
          row.matchResults.reduce((n, r) => n + r.rounds.at(-1).score[0], 0),
          dec(row.avgDmgDealt) + ' / ' + dec(row.avgDmgTaken),
        ];
      }),
    ),
    '## Spirit and flight',
    table(
      [
        'Model',
        'Scope',
        'Fighting frames',
        'Low spirit ≤200',
        'Zero spirit',
        'Flight frames',
        'Flight spirit total / per set',
        'Self guard crushes',
      ],
      [...combatIds, 'human'].map((id) => {
        const r = id === 'human' ? report.humanEconomy : comparisonsById[id].common;
        return [
          labels[id],
          id === 'human' ? '40 human replays' : 'Common 90 BO3',
          r.fightingFrames,
          pct(r.lowSpiritShare),
          pct(r.zeroSpiritShare),
          pct(r.flightFrameShare),
          r.flightSpiritSpent + ' / ' + dec(r.flightSpiritSpentPerMatch),
          r.selfGuardCrushes,
        ];
      }),
    ),
    '## Neutral',
    neutralTable,
    '## Frame-level behavior',
    'From V4_1 final to ' +
      labels[selected] +
      ', pure spell whiffs changed from ' +
      pct(before.whiffRate) +
      ' to ' +
      pct(after.whiffRate) +
      ', and 3+ close strings per 10k fighting frames changed from ' +
      dec(before.stringsPer10k) +
      ' to ' +
      dec(after.stringsPer10k) +
      ' across the five-rival pool. Against Sakuya final, far back-hold changed from ' +
      pct(beforeSakuya.farBackRate) +
      ' to ' +
      pct(afterSakuya.farBackRate) +
      ' and grazes per block from ' +
      dec(beforeSakuya.grazeToBlock) +
      ' to ' +
      dec(afterSakuya.grazeToBlock) +
      '.',
    'The five-rival pool covers Sakuya final, Remilia final, Yuyuko best, Iku BC and Iku PPO final. The common pool covers Sakuya final and Remilia final across both V4_1 checkpoints, both V4_2 checkpoints and Allround1. Human matchup rows use character subsets of the same 40 Human 2500 replays.',
    'Spell activation uses the Youmu offensive IDs in 600–699. Contacts are attributed to the cast, including spawned objects and Myon commands. A cast with any damaging hit counts as hit. Block-only and pure whiff are mutually exclusive. Ground tech 97/98 and dx >500 are checked at cast time and may overlap. A confirmed hit requires a prior own hit within 35f and a target still in hitstun at activation.',
    table(
      [
        'Model',
        'Scope',
        'Casts',
        'Hit / block / whiff',
        'Whiff rate',
        'Tech / far whiffs',
        'Confirmed hits',
      ],
      forensicEntries.map(([id, key, r]) => {
        const c = r.counts;
        return [
          id,
          key,
          c.spells,
          [c.spellHits, c.spellBlocks, c.spellWhiffs].join(' / '),
          pct(r.whiffRate),
          c.techWhiffs + ' / ' + c.farWhiffs,
          c.confirmHits,
        ];
      }),
    ),
    table(
      [
        'Model',
        'Scope',
        'Spell action',
        'Casts',
        'Hits',
        'Blocks',
        'Whiffs',
        'Tech whiffs',
        'Far whiffs',
      ],
      forensicEntries
        .filter(([, key]) => ['pooled', 'common', 'replay'].includes(key))
        .flatMap(([id, key, r]) =>
          Object.entries(r.spellById).map(([move, x]) => [
            id,
            key,
            move,
            x.casts,
            x.hit,
            x.block,
            x.whiff,
            x.techWhiff,
            x.farWhiff,
          ]),
        ),
    ),
    'Far back is horizontal input away from the opponent at dx >400 with no live, on-screen, attack-ready opponent projectile, over eligible far frames. The next column gives the same numerator over all fighting frames. Projectile rates count engine contacts. Unique object handles are also retained per round in JSON. The supplied references are 6.30% and 51.3 blocks/10k for V4_1 versus Sakuya and 0.50% and 34.9 blocks/10k for Human 2500. The historical counting implementation was unavailable. Every row below was recomputed with the same observer.',
    table(
      [
        'Model',
        'Scope',
        'Frames',
        'Back / far clear',
        'Back / all fight',
        'Blocks / 10k',
        'Grazes / 10k',
        'Graze / block',
      ],
      forensicEntries.map(([id, key, r]) => [
        id,
        key,
        r.counts.fightingFrames,
        frac(r.counts.farNoBulletBack, r.counts.farNoBulletFrames),
        pct(r.farBackAll),
        ...projectileCells(r),
      ]),
    ),
    'A close string requires three or more consecutive guard contacts at dx ≤180, continuous defender guard and no hit on the attacker. Guard crush may end a string. For each guarded j.6A, the next attack and its first contact are observed for 45f. A gap requires the defender to leave guard before contact. A j.6C with no contact in that window has its own column.',
    table(
      [
        'Model',
        'Scope',
        '3+ strings / 10k',
        'Mean hits',
        'Spirit drained total / mean',
        'Guarded j.6A / follow-ups',
        'Gapped j.6C share',
        'Gapless j.6C',
        'Other gapless / gapped',
        'No-contact j.6C',
      ],
      forensicEntries.map(([id, key, r]) => {
        const c = r.counts;
        return [
          id,
          key,
          c.strings + ' / ' + dec(r.stringsPer10k),
          dec(r.meanHits),
          c.stringSpirit + ' / ' + dec(r.meanSpirit),
          c.j6aGuards + ' / ' + c.followups,
          frac(c.gappedJ6C, c.followups),
          c.gaplessJ6C,
          c.otherGapless + ' / ' + c.otherGapped,
          c.unconnectedJ6C,
        ];
      }),
    ),
    '## Verified showcases',
    'P2 in replay 35 is ' +
      replayProofs
        .find((r) => r.id === 35)
        .opponent.split('/')
        .at(-1) +
      '. Replay scores and final frame counts match the evaluated seeds. Both copies have matching SHA-256 and independent frame trace hashes.',
    table(
      [
        'Replay',
        'Seed',
        'Score',
        'Input pairs',
        'Verified frames',
        'Errors',
        'Grazes / strings / confirmed spells',
        'SHA-256',
      ],
      replayProofs.map((x) => [
        '[' + x.filename + '](../../showcases/' + x.filename + ')',
        x.seed,
        x.rounds.at(-1).score.join('–'),
        x.inputPairs,
        x.verifiedFrames,
        x.errors,
        [x.behavior.bulletGrazes, x.behavior.strings, x.behavior.confirmHits].join(' / '),
        x.sha256,
      ]),
    ),
    'Copies are in showcases/ and ' + gameDir + '.',
    '[JSON summary](./ppo-macro-v4-2-report.json) · [Neutral benchmark](./neutral-benchmark-v4-2.md) · [Leaderboard](./model-leaderboard.md)',
  ];
  await writeFile(root + 'ppo-macro-v4-2-report.md', sections.join('\n\n') + '\n');
}
