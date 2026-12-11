import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { godDeck } from '../battle/god-ai-decks.mjs';
import {
  DEFAULT_DECKS,
  MAINSTREAM_YOUMU_DECKS,
  evaluationDecks,
  trainingDecks,
} from './youmu-decks.mjs';
import { attackConcentration } from './eval-bot.mjs';
import { MACRO_NAMES } from './macros.mjs';
import { getMainstreamOpponentDeck } from './opponent-decks.mjs';
import { selectCharacterReplays } from './export-dataset.mjs';
import { auditStep, newAudit } from '../analysis/combat-audit.mjs';
import { createMacroExecutor, MACRO_NAMES as GENERIC_NAMES } from './generic-macros.mjs';

const data = await loadMatchData(5, 0);
const script = { charId: 0, defaultDeck: 2 };
const v3 = { arch: 'gru_macro', envDim: 102 };
const auto = { deck: 'auto' };

test('Iku evaluation uses mainstream slot zero and audits 4A at close and far range', async () => {
  const data = await loadMatchData(13, 5);
  const policy = { arch: 'gru_macro', envDim: 91, charId: 13 };
  for (const opponent of [null, { charId: 5 }]) {
    assert.deepEqual(evaluationDecks(data, policy, auto, null, opponent), [
      getMainstreamOpponentDeck(13, 0),
      MAINSTREAM_YOUMU_DECKS[0],
    ]);
  }
  const audit = newAudit();
  for (const distance of [50, 340]) {
    const state = startMatch(data, 13, 7, 14, 5);
    const [iku, youmu] = state.players;
    iku.positionX = 300;
    youmu.positionX = 300 + distance;
    const executor = createMacroExecutor({ data, charId: 13, side: 0 });
    executor.startMacro(state, GENERIC_NAMES.indexOf('4A'), 0);
    const next = advance(state, executor.nextWord(state), 0, data, {}).players[0];
    assert.equal(next.actionId, 330);
    auditStep(audit, iku, next);
  }
  assert.equal(audit.normals[330], 2);
});

test('the expanded corpus has the expected three most frequent eligible decks per character', async () => {
  const expected = {
    0: [
      [
        101, 102, 103, 103, 104, 104, 104, 104, 201, 201, 204, 206, 207, 208, 208, 208, 210, 210,
        214, 214,
      ],
      [
        12, 12, 13, 101, 101, 101, 104, 104, 104, 104, 201, 208, 208, 208, 209, 209, 209, 209, 210,
        210,
      ],
      [
        12, 12, 13, 13, 101, 101, 101, 104, 104, 104, 104, 110, 208, 209, 209, 210, 210, 210, 214,
        214,
      ],
    ],
    2: [
      [0, 0, 12, 12, 12, 13, 13, 100, 101, 200, 200, 200, 200, 201, 201, 201, 201, 205, 207, 208],
      [0, 0, 0, 0, 200, 200, 200, 200, 201, 201, 201, 201, 205, 205, 205, 205, 208, 208, 208, 208],
      [0, 0, 0, 12, 12, 12, 12, 14, 14, 200, 200, 200, 200, 201, 201, 201, 201, 205, 205, 205],
    ],
    6: [
      [
        0, 0, 101, 101, 101, 102, 102, 102, 107, 201, 201, 201, 203, 204, 204, 204, 205, 205, 206,
        207,
      ],
      [
        12, 12, 12, 15, 15, 15, 102, 102, 102, 105, 105, 105, 105, 203, 204, 204, 204, 204, 205,
        205,
      ],
      [0, 0, 12, 12, 13, 14, 18, 18, 18, 18, 101, 101, 101, 101, 102, 102, 103, 103, 103, 103],
    ],
    7: [
      [0, 0, 12, 12, 13, 102, 108, 108, 108, 108, 201, 201, 202, 202, 203, 205, 205, 205, 206, 208],
      [0, 0, 0, 12, 12, 13, 102, 103, 108, 108, 108, 108, 201, 201, 202, 202, 205, 205, 205, 208],
      [0, 0, 12, 12, 12, 13, 13, 107, 107, 107, 107, 200, 200, 202, 202, 203, 203, 205, 205, 209],
    ],
  };
  for (const char of [0, 2, 6, 7]) {
    const { selected, heldSets } = await selectCharacterReplays({
      targetChar: char,
      minElo: 2300,
      manifest: 'output/external-replays/soku-top10-high/manifest.json',
      benchmarkReport: 'output/analysis/pressure-benchmark-baseline.json',
    });
    assert.equal(heldSets.length, 14);
    const counts = new Map();
    for (const row of selected) {
      assert.ok(row.rating >= 2300 && !heldSets.includes(row.group));
      assert.equal(row.deck.length, 20);
      const key = JSON.stringify([...row.deck].sort((a, b) => a - b));
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const top = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 3);
    assert.deepEqual(
      top.map(([key]) => JSON.parse(key)),
      expected[char],
    );
  }
  const opponent = { charId: 0 };
  assert.deepEqual(
    evaluationDecks(data, v3, auto, null, opponent)[1],
    getMainstreamOpponentDeck(0),
  );
  assert.deepEqual(
    evaluationDecks(data, v3, { ...auto, p2Deck: '2' }, null, opponent)[1],
    godDeck(data, 0, 2),
  );
});

test('V3 eval and export select audited deck 0 and preserve the Lua opponent deck and P1 overrides', () => {
  const counts = [
    { 12: 4, 101: 3, 108: 3, 202: 3, 203: 3, 204: 2, 205: 2 },
    { 12: 1, 101: 2, 108: 4, 201: 2, 202: 4, 203: 1, 204: 2, 205: 4 },
    { 0: 1, 12: 2, 101: 3, 108: 3, 200: 2, 202: 3, 203: 2, 204: 2, 205: 2 },
  ];
  const audited = counts.map((row) =>
    Object.entries(row).flatMap(([card, n]) => Array(n).fill(+card)),
  );
  assert.deepEqual(MAINSTREAM_YOUMU_DECKS, audited);
  assert.deepEqual(evaluationDecks(data, v3, auto, script, false), [
    audited[0],
    godDeck(data, 0, 2),
  ]);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, true), [audited[0], audited[0]]);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, false), [audited[0], DEFAULT_DECKS[1]]);
  for (const [p1Deck, expected] of [
    ['1', godDeck(data, 5, 1)],
    [audited[2].join(','), audited[2]],
  ]) {
    assert.deepEqual(evaluationDecks(data, v3, { ...auto, p1Deck }, script, false), [
      expected,
      godDeck(data, 0, 2),
    ]);
  }
  assert.deepEqual(evaluationDecks(data, v3, { deck: 'empty' }, null, true), [[], []]);
  assert.deepEqual(evaluationDecks(data, v3, { deck: 'default' }, null, true), DEFAULT_DECKS);
  for (const envDim of [71, 91]) {
    const legacy = { arch: 'gru_macro', envDim };
    assert.deepEqual(evaluationDecks(data, legacy, auto, null, true), DEFAULT_DECKS);
    assert.deepEqual(evaluationDecks(data, legacy, auto, script, false), [
      godDeck(data, 5),
      godDeck(data, 0, 2),
    ]);
  }
});

test('V3 neural training draws each side independently, including explicit slot overrides', () => {
  const draws = [0.4, 0.9][Symbol.iterator]();
  assert.deepEqual(
    trainingDecks(data, 102, { type: 'neural' }, {}, () => draws.next().value),
    MAINSTREAM_YOUMU_DECKS.slice(1),
  );
  assert.deepEqual(trainingDecks(data, 102, { type: 'neural' }, { p1DeckId: 2, p2DeckId: 3 }), [
    godDeck(data, 5, 2),
    godDeck(data, 5, 3),
  ]);
  assert.deepEqual(
    trainingDecks(data, 102, { type: 'lua', char: 0 }, { p1Deck: DEFAULT_DECKS[0], p2DeckId: 2 }),
    [DEFAULT_DECKS[0], godDeck(data, 0, 2)],
  );
  assert.deepEqual(trainingDecks(data, 91, { type: 'neural' }, {}), [
    godDeck(data, 5),
    godDeck(data, 5),
  ]);
  assert.deepEqual(trainingDecks(data, 71, { type: 'neural' }, {}), DEFAULT_DECKS);
});

test('attack concentration measures decision frequencies and excludes defensive and utility choices', () => {
  const excluded = {
    WAIT: 300,
    TECH_FORWARD: 90,
    CYCLE_HAND: 60,
    UPGRADE_TOP_SKILL: 40,
    HOLD_CHARGE: 70,
    ACTIVATE_TOP_CARD: 80,
  };
  const measure = (counts, cards) =>
    attackConcentration({ ...excluded, ...counts }, cards, MACRO_NAMES);
  assert.deepEqual(measure({}, 0), {
    top5AttackShare: 0,
    top5AttackMacros: [],
    effectiveAttackMacros: 0,
  });
  assert.deepEqual(measure({ A: 4 }, 0), {
    top5AttackShare: 1,
    top5AttackMacros: [{ name: 'A', percent: 100 }],
    effectiveAttackMacros: 1,
  });
  const counts = { A: 3, '2A': 1, B: 1, '2C': 1, '623C': 1 };
  const metrics = measure(counts, 3);
  assert.equal(metrics.top5AttackShare, 0.9);
  assert.deepEqual(
    metrics.top5AttackMacros.map((m) => m.percent),
    [30, 30, 10, 10, 10],
  );
  assert.equal(metrics.top5AttackMacros[1].name, 'ACTIVATE_TOP_CARD');
  assert.ok(
    Math.abs(metrics.effectiveAttackMacros - Math.exp(-0.6 * Math.log(0.3) - 0.4 * Math.log(0.1))) <
      1e-10,
  );
});

test('spirit economy counts active frames, flight boundaries and own crushes on either side', async () => {
  const { spiritObserver, spiritSummary } = await import('./spirit-economy.mjs');
  const { Ha: fighting } = await import('../battle/game-rules.mjs');
  const obs = spiritObserver([1]);
  const player = { actionId: 0, spirit: 200 };
  const state = { matchState: fighting, players: [{}, player] };
  for (const [phase, actionId, spirit] of [
    [fighting, 214, 180],
    [fighting, 214, 0],
    [fighting, 0, 10],
    [-1, 214, 0],
  ]) {
    state.matchState = phase;
    obs.before(state);
    obs.event({ kind: 'guardCrush', side: 0 });
    obs.event({ kind: 'guardCrush', side: 1 });
    Object.assign(player, { actionId, spirit });
    obs.after(state);
  }
  assert.deepEqual(spiritSummary([obs.counts]), {
    fightingFrames: 3,
    lowSpiritFrames: 3,
    zeroSpiritFrames: 1,
    flightFrames: 2,
    flightSpiritSpent: 200,
    selfGuardCrushes: 3,
    lowSpiritShare: 1,
    zeroSpiritShare: 1 / 3,
    flightFrameShare: 2 / 3,
    flightSpiritSpentPerMatch: 200,
  });
});

test('eval CLI includes spirit totals, per-match values and console summary', async () => {
  const { execFileSync } = await import('node:child_process');
  const { mkdtemp, readFile, rm } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const dir = await mkdtemp(join(tmpdir(), 'eval-spirit-'));
  try {
    const path = join(dir, 'result.json');
    const stdout = execFileSync(
      process.execPath,
      ['ml/eval-bot.mjs', '--matches', '2', '--max-frames', '5', '--out', path],
      { encoding: 'utf8' },
    );
    const summary = JSON.parse(await readFile(path, 'utf8'));
    assert.equal(summary.fightingFrames, 10);
    assert.deepEqual(
      summary.matchResults.map((r) => r.fightingFrames),
      [5, 5],
    );
    for (const key of [
      'lowSpiritShare',
      'zeroSpiritShare',
      'flightFrameShare',
      'flightSpiritSpent',
      'selfGuardCrushes',
    ]) {
      assert.ok(Number.isFinite(summary[key]));
      assert.ok(stdout.includes(key + '='));
    }
    assert.equal(
      summary.flightSpiritSpent,
      summary.matchResults.reduce((sum, row) => sum + row.flightSpiritSpent, 0),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
