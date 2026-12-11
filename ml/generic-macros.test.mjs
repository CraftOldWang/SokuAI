import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { loadMatchData, startMatch, advance, copy } from '../battle/engine.mjs';
import { Eb as context, sa as setAction, ua as drawCard } from '../battle/game-rules.mjs';
import {
  MACRO_NAMES,
  DELAY_BUCKETS,
  genericMoveTable,
  createMacroExecutor,
  extractMacroMasks,
  extractGenericMacroExtraFeatures,
  labelGenericEvent,
  resolveGenericTopCard,
} from './generic-macros.mjs';

const specials = {
  0: [
    [500, 560, 520, 0],
    [502, 0, 522, 0],
  ],
  2: [
    [540, 500, 520, 560],
    [542, 502, 0, 0],
  ],
  6: [
    [500, 540, 520, 560],
    [0, 0, 0, 560],
  ],
  7: [
    [520, 560, 500, 0],
    [522, 0, 502, 0],
  ],
};
for (const charId of [0, 2, 6, 7])
  test('live commands, aliases and cards for character ' + charId, async () => {
    const data = await loadMatchData(charId, charId),
      options = { data, charId, side: 0 };
    const seed = startMatch(data, charId, 17, 14, charId);
    function fixture(id = 0, air = false) {
      const s = copy(seed),
        p = s.players[0];
      p.positionX = 350;
      s.players[1].positionX = 400;
      if (air) p.positionY = 190;
      setAction(context(s, data, {}), p, id);
      return s;
    }
    function execute(s, name, expected, { hold = false, delay = 0, label = true } = {}) {
      const m = MACRO_NAMES.indexOf(name);
      const masks = extractMacroMasks(s, 0, options);
      if (expected === null) {
        assert.equal(masks.macroMask[m], 0, name + ' alias/unavailable');
        return;
      }
      assert.ok(
        masks.delayMask[m] & (1 << DELAY_BUCKETS.indexOf(delay)),
        name + ' masked on ' + s.players[0].actionId,
      );
      const exec = createMacroExecutor(options);
      exec.startMacro(s, m, delay);
      let old, word;
      for (let i = 0; i < 154 && !exec.needsDecision(s); i++) {
        old = s.players[0];
        word = exec.nextWord(s);
        assert.equal(word, exec.nextWord(s));
        s = advance(s, word, 0, data, {});
      }
      assert.ok(exec.lastOutcome().committed, name + ' rejected');
      if (hold) assert.equal(word, expected, name);
      else {
        assert.equal(s.players[0].actionId, expected, name);
        if (label)
          assert.equal(
            labelGenericEvent(old, s.players[0], options)?.macro,
            m,
            name + ' replay label',
          );
      }
      return s;
    }
    const ground = fixture(),
      air = fixture(9, true);
    const table = genericMoveTable(seed, 0, options);
    assert.equal(MACRO_NAMES.length, 55);
    assert.deepEqual(DELAY_BUCKETS, [0, 1, 2, 4, 8, 14]);
    for (const [i, s] of [ground, air].entries()) {
      const normals = i
        ? [
            306,
            null,
            308,
            null,
            307,
            309,
            404,
            406,
            null,
            414,
            416,
            [2, 7].includes(charId) ? 415 : null,
          ]
        : [
            300,
            330,
            303,
            304,
            302,
            null,
            400,
            402,
            charId === 7 ? null : 401,
            410,
            412,
            [2, 7].includes(charId) ? 411 : null,
          ];
      normals.forEach((id, j) => execute(s, MACRO_NAMES[28 + j], id));
      for (let slot = 0; slot < 4; slot++)
        for (let button = 0; button < 2; button++) {
          const first = specials[charId][i][slot];
          execute(s, MACRO_NAMES[43 + 2 * slot + button], first ? first + button : null);
        }
      for (const [j, id] of [305, 408, 418].entries())
        execute(s, MACRO_NAMES[40 + j], i || charId === 6 ? null : id);
      const features = extractGenericMacroExtraFeatures(s, 0, options);
      assert.ok(features.length === 16 && features.every(Number.isFinite));
      assert.throws(() => extractMacroMasks(s, 0, { data, charId: 19 }), /mismatch/);
    }
    assert.ok(table.ground.A.includes(301));
    execute(ground, 'BACK_HIGH_GUARD', 4, { hold: true });
    execute(ground, 'LOW_GUARD', 6, { hold: true });
    for (const [macro, attack] of [
      [2, 16],
      [4, 18],
    ]) {
      let state = fixture();
      const defender = createMacroExecutor(options);
      for (let frame = 0; frame < 40; frame++) {
        if (defender.needsDecision(state)) defender.startMacro(state, macro);
        state = advance(state, defender.nextWord(state), frame === 0 ? attack : 0, data, {});
        if (state.players[0].actionId >= 150 && state.players[0].actionId <= 166) break;
      }
      assert.ok(
        state.players[0].actionId >= 150 && state.players[0].actionId <= 166,
        'live guard ' + MACRO_NAMES[macro],
      );
      assert.equal(state.players[0].hp, ground.players[0].hp);
    }
    execute(air, 'FLY_9', 214);
    execute(fixture(151), 'BORDER_ESCAPE_FORWARD', 223);
    for (const [m, id] of [
      [25, 180],
      [26, 181],
    ]) {
      const s = fixture(71, true);
      s.players[0].untech = 0;
      execute(s, MACRO_NAMES[m], id);
    }
    for (const [m, id] of [
      [25, 197],
      [26, 198],
      [27, 199],
    ])
      execute(fixture(98), MACRO_NAMES[m], id);
    function withCard(card) {
      const s = fixture(),
        p = s.players[0],
        ctx = context(s, data, {});
      p.deck = [card, 0, 0, 0, 0];
      for (let i = 0; i < 5; i++) assert.ok(drawCard(ctx, p));
      return s;
    }
    const spell = [...data.cardTable(charId).keys()].find((id) => id >= 200 && id < 300);
    for (const card of [0, spell, ...Array.from({ length: 12 }, (_, i) => 100 + i)]) {
      if (card >= 100 && !data.cardTable(charId).has(card)) continue;
      const s = withCard(card),
        raw = advance(s, 512, 0, data, {}).players[0];
      const resolved = resolveGenericTopCard(s, 0, options);
      assert.equal(resolved.activate, raw.actionId);
      if (card >= 100 && card <= 111) {
        assert.equal(resolved.slot, (card - 100) % 4);
        assert.equal(resolved.variant, Math.floor((card - 100) / 4));
        assert.equal(resolved.upgrade, 690);
      }
      assert.ok(raw.actionId >= 300, 'card ' + card + ' raw dispatch');
      const result = execute(s, 'ACTIVATE_TOP_CARD', raw.actionId);
      if (card >= 100 && card < 200) {
        execute(s, 'UPGRADE_TOP_SKILL', 690);
        assert.ok(result.players[0].mem[1700 + card - 100] >= 1, 'skill card installed');
        const updated = genericMoveTable(result, 0, options);
        const ready = fixture();
        for (const offset of [1700, 1732])
          ready.players[0].mem.set(result.players[0].mem.subarray(offset, offset + 16), offset);
        for (const [name, ids] of Object.entries(updated.ground)) {
          if (!/^(236|623|214|22)[BC]$/.test(name)) continue;
          execute(ready, name, ids[0]);
        }
      }
    }
  });
test('published coverage matches the verified decision counts from five distinct replays per character', async () => {
  const report = JSON.parse(
    await readFile(new URL('../output/analysis/generic-macro-coverage.json', import.meta.url)),
  );
  assert.deepEqual(
    report.groups.map((g) => g.charId),
    [0, 2, 6, 7],
  );
  for (const g of report.groups) {
    assert.equal(new Set(g.rows.map((r) => r.file)).size, 5);
    assert.equal(
      g.decisions,
      g.rows.reduce((n, r) => n + r.decisions, 0),
    );
    assert.equal(
      g.valid,
      g.rows.reduce((n, r) => n + r.valid, 0),
    );
    for (const row of g.rows)
      assert.equal(
        row.decisions - row.valid,
        Object.values(row.failures).reduce((a, b) => a + b, 0),
      );
    assert.equal(g.percent, (100 * g.valid) / g.decisions);
    assert.ok(g.commands > 0 && g.valid <= g.decisions);
  }
});

test('generic export, tagged rival loading, and P1 worker IPC', async (t) => {
  const { spawnSync } = await import('node:child_process');
  const { mkdtemp, mkdir, rm, writeFile } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { parseReplayBinary } = await import('./export-dataset.mjs');
  const dir = await mkdtemp(join(tmpdir(), 'generic-macro-test-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const run = (args, input) => {
    const r = spawnSync(process.execPath, ['--single-threaded', ...args], {
      input,
      windowsHide: true,
    });
    assert.equal(r.status, 0, r.stderr.toString());
    return r.stdout;
  };
  const corpus = new URL('../output/external-replays/soku-top10-high/', import.meta.url);
  const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
  const row = manifest.replays.find((r) => r.characters[1] === 2 && r.characters[0] !== 2);
  const raw = await readFile(new URL(row.file, corpus)),
    parsed = parseReplayBinary(raw);
  const header = raw.length - parsed.frameCount * 4,
    frames = 250;
  const prefix = raw.subarray(0, header + frames * 4);
  prefix.writeUInt32LE(frames * 2, header - 4);
  await mkdir(join(dir, 'inputs'));
  await writeFile(join(dir, 'inputs', 'sample.rep'), prefix);
  run([
    'ml/export-macro-dataset.mjs',
    '--generic-macro',
    '--target-char',
    '2',
    '--replays',
    join(dir, 'inputs'),
    '--out',
    join(dir, 'data'),
  ]);
  const meta = JSON.parse(await readFile(join(dir, 'data', 'meta.json')));
  assert.deepEqual(
    [meta.macroMode, meta.charId, meta.selfDim, meta.envDim, meta.episodes[0].side],
    ['generic', 2, 77, 91, 1],
  );
  assert.ok(meta.valid > 0);
  const model = JSON.parse(
    await readFile(new URL('../output/ml-models/youmu_bc_allchar_macro_v2.json', import.meta.url)),
  );
  const path = join(dir, 'generic-rival.json');
  await writeFile(
    path,
    JSON.stringify({ ...model, charId: 2, macroMode: 'generic', macroSchema: 'generic-macro-v2' }),
  );
  const config = { seed: 7, maxFrames: 1, gamma: 1, oppChars: [2] };
  const payload = Buffer.from(JSON.stringify({ envIndices: [0], configs: [config] }));
  const packet = Buffer.alloc(5);
  packet[0] = 1;
  packet.writeUInt32LE(payload.length, 1);
  const out = run(
    [
      'ml/rl-env-worker-macro.mjs',
      '1',
      '91',
      'false',
      '--p1-char',
      '6',
      '--human-opp-models',
      path,
      '--human-opp-prob',
      '1',
    ],
    Buffer.concat([packet, payload, Buffer.from([2, 0, 0, 3])]),
  );
  assert.equal(out.toString('ascii', 0, 4), 'MCV2');
  const bytes = 4 + 12 + (77 + 91 + 3) * 4 + 114;
  const [episode] = JSON.parse(out.subarray(2 * bytes));
  assert.deepEqual(
    [episode.p1Char, episode.oppCharId, episode.pool, episode.frames],
    [6, 2, 'human-bc', 1],
  );
});

test('the six delays cancel a live Sakuya 5B on the selected active tick', async () => {
  const data = await loadMatchData(2, 2),
    options = { data, charId: 2, side: 0 };
  let base = startMatch(data, 2, 7, 14, 2);
  base = advance(base, 32, 0, data, {});
  for (let i = 0; i < 26; i++) base = advance(base, 0, 0, data, {});
  assert.equal(base.players[0].actionId, 400);
  assert.equal(extractMacroMasks(base, 0, options).delayMask[8], 63);
  for (const delay of DELAY_BUCKETS) {
    let state = base;
    const executor = createMacroExecutor(options);
    executor.startMacro(state, 8, delay);
    for (let i = 0; i <= delay; i++) {
      assert.equal(executor.needsDecision(state), false);
      state = advance(state, executor.nextWord(state), 0, data, {});
      assert.equal(state.players[0].actionId, i < delay ? 400 : 208);
    }
    assert.ok(executor.needsDecision(state) && executor.lastOutcome().committed);
  }
});

// Sample only oracle decisions, so an optimized mask cannot hide a missing row.
// The replay advances with both recorded inputs. Counterfactual commands use
// both the neutral opponent assumed by plansFor and the recorded opponent.
test('high-Elo replay masks, delay buckets and live words match the step oracle', async (t) => {
  const oracle = await import('./test-helpers/generic-macros-oracle.mjs');
  const { parseReplayBinary } = await import('./export-dataset.mjs');
  const { Ma: initialize, Ha: fighting } = await import('../battle/game-rules.mjs');
  const { replayStepper } = await import('../battle/advance-frame.mjs');
  const { genericAdvanceOptions } = await import('./generic-macro-timeline.mjs');
  const corpus = new URL('../output/external-replays/soku-top10-high/', import.meta.url);
  const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
  const fence = await (
    await import('../analysis/pressure/grpo-snapshot-pool.mjs')
  ).protectedReplayIndex();
  const totals = {
    frames: 0,
    entries: 0,
    cancelFrames: 0,
    cancelLegal: 0,
    plans: 0,
    words: 0,
    committed: 0,
    oracleMs: 0,
    optimizedMs: 0,
    inheritedInterrupts: {},
    replayWords: 0,
    replayCommitted: 0,
  };
  for (const charId of [2, 6, 7, 0]) {
    const ranked = manifest.replays
      .filter((r) => fence.eligible(r) && r.characters.includes(charId))
      .sort(
        (a, b) => b.ratings[b.characters.indexOf(charId)] - a.ratings[a.characters.indexOf(charId)],
      );
    const sets = new Set();
    for (const row of ranked) {
      if (sets.has(row.set)) continue;
      sets.add(row.set);
      const side = row.characters.indexOf(charId);
      const replay = parseReplayBinary(await readFile(new URL(row.file, corpus)));
      const data = await loadMatchData(row.characters),
        options = { data, charId, side };
      const state = initialize(replay, data, {}),
        tick = replayStepper(state, data);
      let sampled = 0;
      while (sampled < 52 && state.inputIndex < replay.frameCount && state.matchState !== 5) {
        const index = state.inputIndex;
        if (
          state.matchState === fighting &&
          index >= Math.floor((sampled * replay.frameCount) / 62)
        ) {
          const start = copy(state);
          const mark = performance.now();
          const expected = oracle.extractMacroMasks(start, side, options);
          const oldMs = performance.now() - mark;
          if (oracle.hasMacroDecision(start, side, expected)) {
            const begin = performance.now();
            const actual = extractMacroMasks(start, side, options);
            const newMs = performance.now() - begin;
            const at = [charId, row.file, index, state.players[side].actionId].join('/');
            const p1 = replay.player1.inputWords[index],
              p2 = replay.player2.inputWords[index];
            assert.deepEqual(
              advance(start, p1, p2, data, genericAdvanceOptions),
              advance(state, p1, p2, data, {}),
              at + ' live worker step',
            );
            assert.deepEqual(start, state, at + ' forecast changed the replay state');
            assert.deepEqual(actual.macroMask, expected.macroMask, at);
            assert.deepEqual(actual.delayMask, expected.delayMask, at);
            assert.equal(actual.isCancelContext, expected.isCancelContext, at);
            assert.equal(actual.legalMacroCount, expected.legalMacroCount, at);
            // Exclude both implementations' one-time character setup from timing.
            if (sampled > 0) {
              totals.oracleMs += oldMs;
              totals.optimizedMs += newMs;
            }
            sampled++;
            totals.frames++;
            totals.entries += MACRO_NAMES.length;
            totals.cancelFrames += Number(expected.isCancelContext);
            for (let m = 0; m < MACRO_NAMES.length; m++) {
              const bits = expected.delayMask[m];
              if (expected.isCancelContext && bits) totals.cancelLegal++;
              for (let b = 0; b < DELAY_BUCKETS.length; b++) {
                if (!(bits & (1 << b))) continue;
                for (const recordedOpponent of [false, true]) {
                  const ref = oracle.createMacroExecutor(options),
                    live = createMacroExecutor(options);
                  let branch = start,
                    frames = 0;
                  ref.startMacro(branch, m, DELAY_BUCKETS[b]);
                  live.startMacro(branch, m, DELAY_BUCKETS[b]);
                  while (!ref.needsDecision(branch) && ref.status().active) {
                    assert.ok(++frames <= 360, at);
                    const word = ref.nextWord(branch);
                    assert.equal(live.nextWord(branch), word, at);
                    const tape = side ? replay.player1 : replay.player2;
                    const other = recordedOpponent ? (tape.inputWords[branch.inputIndex] ?? 0) : 0;
                    branch = advance(branch, side ? other : word, side ? word : other, data, {});
                    live.needsDecision(branch);
                  }
                  const outcome = live.lastOutcome();
                  assert.deepEqual(outcome, ref.lastOutcome(), at);
                  assert.equal(live.status().active, false, at);
                  if (recordedOpponent) {
                    totals.replayWords += frames;
                    totals.replayCommitted += Number(outcome.committed);
                  } else {
                    if (!outcome.committed) {
                      const key = [charId, m, outcome.interruptReason].join('/');
                      totals.inheritedInterrupts[key] = (totals.inheritedInterrupts[key] ?? 0) + 1;
                    }
                    totals.plans++;
                    totals.words += frames;
                    totals.committed += Number(outcome.committed);
                  }
                }
              }
            }
          }
        }
        tick(replay.player1.inputWords[index], replay.player2.inputWords[index]);
      }
      assert.equal(sampled, 52);
      if (sets.size === 2) break;
    }
    assert.equal(sets.size, 2);
  }
  assert.equal(totals.frames, 416);
  t.diagnostic(JSON.stringify(totals));
});
