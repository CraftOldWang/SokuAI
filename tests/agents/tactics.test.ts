import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { loadMatchData, startMatch, replayStepper } from '../../battle/engine.ts';
import { createBattleView } from '../../battle/view.ts';
import { INPUT_BITS } from '../../battle/constants/common.ts';
import { RuleAgent, readTactic, selectTactics } from '../../agents/scripted/rules.ts';
import { NeuralFrameAgent } from '../../agents/neural/neural-agent.ts';
import { makeRng } from '../../agents/random.ts';
import { createLayout } from '../../features/index.ts';
import { sha256 } from '../../scenarios/snapshots/provenance.ts';
import { checkTactic, loadFrozenTactic } from '../../env/tactics.ts';
import { qualify } from '../../tools/freeze-tactic.ts';
import { track66A } from '../../tools/audit-tactic.ts';

const data = await loadMatchData([5, 6, 19]);
const rule = { name: 'poke', when: { distance: [0, 500] }, actions: ['WALK_FORWARD', 'WAIT'] };
const tactic = readTactic({ name: 'close-in', charId: 5, rules: [rule] });
const control = readTactic({ name: 'control', charId: 5, rules: [] });

test('count repeat losses on distinct 66A attempts within one round', () => {
  const { frame, counts } = track66A();
  for (const lost of [true, true, false, true]) {
    frame(true, 200, true, false);
    frame(true, 305, false, false);
    frame(true, 305, lost, true);
    frame(true, 305, lost, true);
  }
  frame(false, 305, true, false);
  frame(true, 305, true, false);
  assert.deepEqual(counts, {
    attempts: 5,
    targetLostHp: 4,
    scriptLostHp: 4,
    afterLoss: 2,
    repeatLoss: 1,
    longestLossStreak: 2,
  });
});

test('transfer one ruleset and reproduce both frozen counter scripts', async () => {
  const template = JSON.parse(readFileSync('tools/tactics/guard.json', 'utf8'));
  const roster = selectTactics(template, undefined, false, 'all');
  assert.equal(roster.length, 20);
  const single = selectTactics(template, 'guard-c1', false, '1,11');
  assert.equal(single.length, 1);
  assert.deepEqual(roster[1], single[0]);
  for (const charId of [1, 6]) {
    const spawn = await loadFrozenTactic(`tools/tactics/guard-c${charId}.tactic.json`);
    const frozen = spawn();
    assert.equal(frozen.charId, charId);
    assert.deepEqual(frozen.opponent.spec, roster[charId]);
  }
  assert.throws(() => selectTactics(template, undefined, true, '1'));
  assert.throws(() => selectTactics(template, undefined, false, '1,1'));
  assert.throws(() => selectTactics(template, undefined, false, '5,20'));
  assert.throws(() => selectTactics([tactic, tactic], undefined, false, '1,11'));
});

test('published tactics use exactly the rules compared in the paired challenge', async () => {
  const panel = selectTactics(JSON.parse(readFileSync('tools/tactics/response-pair.json', 'utf8')));
  for (const spec of panel) {
    const spawn = await loadFrozenTactic('tools/tactics/' + spec.name + '.tactic.json');
    assert.deepEqual(spawn().opponent.spec, spec);
  }
});

test('the validated counter preset runs without a base model', async () => {
  const spawn = await loadFrozenTactic('tools/tactics/safe-check.tactic.json');
  const { charId, opponent } = spawn();
  assert.equal(charId, 5);
  const state = startMatch(data, 5, 19, 14, 5);
  opponent.reset({ side: 0, seed: 19, charId, data });
  const view = () => ({ ...createBattleView(state), state });
  assert.equal(opponent.step(view()), INPUT_BITS.BACK);
  const step = replayStepper(state, data);
  step(INPUT_BITS.BACK, INPUT_BITS.BACK | INPUT_BITS.D);
  assert.equal(state.players[1].actionId, 200);
  assert.equal(opponent.step(view()), INPUT_BITS.FORWARD);
  assert.equal(opponent.lastMacro, '623C');
  assert.equal(opponent.lastRule, 'counter-dash');
});

test('Suwako blocks a low hit and follows up with j2B on either side', async () => {
  const spawn = await loadFrozenTactic('tools/tactics/guard-j2b.tactic.json');
  for (const side of [0, 1] as const) {
    const { charId, opponent } = spawn();
    assert.equal(charId, 19);
    const state = startMatch(data, side ? 5 : charId, 19, 14, side ? charId : 5);
    state.players[1].positionX = state.players[0].positionX + 72;
    const step = replayStepper(state, data);
    const diagnostic = new RuleAgent(opponent.spec);
    for (const agent of [opponent, diagnostic]) agent.reset({ side, seed: 19, charId, data });
    const actions: number[] = [];
    for (let i = 0; i < 96; i++) {
      const view = { ...createBattleView(state), state };
      const word = opponent.step(view);
      assert.equal(word, diagnostic.step(view));
      const low = i === 0 ? INPUT_BITS.DOWN | INPUT_BITS.A : 0;
      if (side) step(low, word);
      else step(word, low);
      const id = state.players[side].actionId;
      if (actions.at(-1) !== id) actions.push(id);
    }
    assert.deepEqual(actions, [1, 154, 210, 406, 415, 202]);
    assert.ok(state.players[1 - side].hp < state.players[side].hp);
  }
});

test('selecting a candidate retains an empty baseline exactly when running a hybrid', () => {
  const extra = { ...tactic, name: 'extra' };
  assert.deepEqual(selectTactics([extra, tactic], tactic.name), [tactic]);
  assert.deepEqual(selectTactics([extra, control, tactic], tactic.name, true), [control, tactic]);
  assert.throws(() => selectTactics([tactic], tactic.name, true), /control/);
  assert.throws(() => selectTactics([control, tactic], undefined, false), /control/);
  assert.throws(() => selectTactics([tactic], extra.name), /selected/);
  assert.throws(() => selectTactics([extra, { ...extra, name: 'EXTRA' }]), /duplicate/);
});

test('only bounded declarative rules using public state and known macros', () => {
  for (const change of [
    { when: { previousInput: 1 } },
    { when: { distance: [20, 1] } },
    { when: { enemy: { oneOf: [] } } },
    { when: { elapsed: NaN } },
    { actions: ['eval'] },
    { actions: [] },
    { delay: 7 },
    { name: '__proto__' },
    { name: 'constructor' },
    { name: 'base' },
    { script: 'attack()' },
  ])
    assert.throws(() => readTactic({ ...tactic, rules: [{ ...rule, ...change }] }));
  for (const change of [
    { name: '../outside' },
    { name: 'results' },
    { name: 'CON' },
    { charId: 20 },
    { js: 'attack()' },
    { rules: [rule, rule] },
    { rules: [] },
    { name: 'control' },
  ])
    assert.throws(() => readTactic({ ...tactic, ...change }));
  assert.throws(() => new RuleAgent(control), /base model/);
});

for (const charId of [5, 6])
  test('fresh script obeys distances, legal priorities and reset ' + charId, () => {
    const state = startMatch(data, charId, 44, 14, 5);
    const view = () => ({ ...createBattleView(state), state });
    const bot = new RuleAgent({
      ...tactic,
      charId,
      rules: [
        { name: 'guard', when: { distance: [0, 80] }, actions: ['LOW_GUARD'] },
        ...tactic.rules,
      ],
    });
    const ctx = { data, charId, side: 0 as const, seed: 10 };
    bot.reset(ctx);
    assert.equal(bot.step(view()), INPUT_BITS.FORWARD);
    assert.equal(bot.lastRule, 'poke');
    assert.deepEqual(bot.counts, { poke: 1 });
    state.players[1].positionX = state.players[0].positionX + 58;
    bot.reset(ctx);
    const word = bot.step(view());
    assert.equal(word, INPUT_BITS.BACK | INPUT_BITS.DOWN);
    assert.deepEqual(bot.counts, { guard: 1 });
    assert.throws(() => bot.reset({ ...ctx, charId: 4 }), /mismatch/);
  });

test('frozen rules can skip one-frame waits without changing either seat’s inputs', () => {
  const spec = readTactic({
    name: 'idle-test',
    charId: 6,
    rules: [
      { name: 'wait-open', when: { enemy: 0 }, actions: ['WAIT'] },
      { name: 'recover', when: { self: [300, 699] }, actions: ['ACTIVATE_TOP_CARD', 'WAIT'] },
      { name: 'poke', when: {}, actions: ['A', 'BACK_HIGH_GUARD', 'WAIT'] },
    ],
  });
  for (const side of [0, 1] as const) {
    const s = startMatch(data, side ? 5 : 6, 413, 14, side ? 6 : 5);
    const step = replayStepper(s, data);
    const full = new RuleAgent(spec),
      fast = new RuleAgent(spec, undefined, true);
    for (const agent of [full, fast]) agent.reset({ side, seed: 413, charId: 6, data });
    let active = 0;
    for (let i = 0; i < 100; i++) {
      const view = { ...createBattleView(s), state: s };
      const expected = full.step(view);
      assert.equal(fast.step(view), expected, 'seat ' + side + ' tick ' + i);
      if (expected) active++;
      const other = i < 5 ? 0 : INPUT_BITS.DOWN;
      if (side) step(other, expected);
      else step(expected, other);
    }
    assert.ok(active > 0 && full.counts['wait-open'] > 0);
    assert.equal(fast.counts['wait-open'], undefined);
  }
});

test('a no-intervention control reproduces the original greedy policy frame by frame', () => {
  const state = startMatch(data, 5, 3531, 14, 5),
    step = replayStepper(state, data);
  function backend() {
    const rand = makeRng(19);
    return {
      options: {
        macroMode: 'youmu' as const,
        layout: createLayout(['self']),
        basicHoldCadence: 4,
        cycleHead: true,
      },
      reset() {},
      infer() {
        return {
          macroLogits: Array.from({ length: 55 }, rand),
          cycleLogits: Array.from({ length: 55 }, () => rand() - 0.5),
          delayLogits: Array.from({ length: 6 }, rand),
        };
      },
    };
  }
  const a = new RuleAgent(control, backend()),
    b = new NeuralFrameAgent(backend(), { youmuPlannerMode: 'static' });
  const ctx = { side: 0 as const, seed: 10, charId: 5, data };
  a.reset(ctx);
  b.reset(ctx);
  for (let i = 0; i < 480; i++) {
    const view = { ...createBattleView(state), state };
    const word = b.step(view);
    assert.equal(a.step(view), word, 'frame ' + i);
    step(word, i % 27 ? 4 : 32);
  }
  assert.ok(a.counts.base > 5);
  assert.equal(Object.keys(a.counts).length, 1);
});

test('freeze only paired, completed matches with disjoint seeds and a verified script', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'league-script-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const target = join(dir, 'target.json'),
    scripts = join(dir, 'scripts.json');
  writeFileSync(target, 'target');
  function report(seed: number, hybrid = false) {
    const specs = hybrid ? [tactic, control] : [tactic],
      raw = JSON.stringify(specs);
    writeFileSync(scripts, raw);
    return {
      cfg: {
        target,
        hash: sha256('target'),
        base: hybrid ? target : null,
        baseHash: hybrid ? sha256('target') : null,
        scripts,
        scriptHash: sha256(raw),
        games: 4,
        seed,
        temp: 0,
        cap: 30000,
      },
      results: specs.map((spec) => ({
        name: spec.name,
        charId: spec.charId,
        hash: sha256(JSON.stringify(spec)),
        rows: Array.from({ length: 4 }, (_, i) => {
          const win = spec === tactic ? i < 2 : i === 0;
          return {
            seed: seed + Math.floor(i / 2),
            side: 1 - (i % 2),
            score: win ? [2, 1] : [0, 2],
            outcome: win ? 'win' : 'loss',
          };
        }),
      })),
    };
  }
  const d = report(20),
    v = report(22);
  const doc = qualify(d, v, tactic.name);
  assert.deepEqual(doc.validation.winsBySide, [1, 1]);
  const path = join(dir, 'close.tactic.json');
  writeFileSync(path, JSON.stringify(doc));
  const spawn = await loadFrozenTactic(path);
  assert.notEqual(spawn().opponent, spawn().opponent);
  assert.throws(() => checkTactic({ ...doc, hash: 'f'.repeat(64) }), /digest/);
  assert.throws(() => qualify(d, report(21), tactic.name), /Overlapping/);
  assert.throws(() => qualify(d, { ...v, cfg: { ...v.cfg, temp: 1 } }, tactic.name), /Different/);
  const bad = structuredClone(v);
  bad.results[0].rows[1].side = 1;
  assert.throws(() => qualify(d, bad, tactic.name), /unpaired/);
  bad.results[0].rows[1].side = 0;
  bad.results[0].rows[1].outcome = 'cutoff';
  assert.throws(() => qualify(d, bad, tactic.name), /truncated/);
  const tie = structuredClone(v);
  const row = tie.results[0].rows[2];
  row.outcome = 'draw';
  assert.throws(() => qualify(d, tie, tactic.name), /unpaired/);
  row.score = [2, 2];
  assert.equal(qualify(d, tie, tactic.name).validation.wins, 2);
  row.outcome = 'win';
  assert.throws(() => qualify(d, tie, tactic.name), /unpaired/);
  const a = report(20, true),
    b = report(24, true);
  const hybrid = qualify(a, b, tactic.name);
  assert.equal(hybrid.validation.controlWins, 1);
  b.results[1].rows = b.results[0].rows;
  assert.throws(() => qualify(a, b, tactic.name), /control/);
  writeFileSync(path, JSON.stringify(hybrid));
  writeFileSync(target, 'changed');
  await assert.rejects(loadFrozenTactic(path), /Changed tactic base/);
});
