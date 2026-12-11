import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import test from 'node:test';
import { forensicExtension } from '../analysis/forensic-v4-3.mjs';
import { protectedReplayIndex, verifyGrpoRows } from '../analysis/pressure/grpo-snapshot-pool.mjs';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, ua as drawCard, y as short } from '../battle/game-rules.mjs';
import { BehaviorObserver, behaviorTotals, counterKeys } from './behavior-telemetry.mjs';
import { pressureReward } from './pressure-reward.mjs';
import { extractOkizeme } from '../analysis/pressure/extract-okizeme-snapshots.mjs';
import { createEpisodeSampler } from './pressure-episodes.mjs';
import { loadTrainingPool } from '../analysis/pressure/training-snapshot-pool.mjs';
import { drillWitness } from '../analysis/tech-catch/extract-remilia-22b-snapshots.mjs';
import { remilia22bOpponent } from './specialist-drill.mjs';

test('a verified Remilia rebound rewards the punish and detects idle after forced air-guard landing', async () => {
  const pool = await loadTrainingPool(
    new URL('../output/analysis/grpo-snapshots-v4-4.json', import.meta.url),
  );
  const initial = pool.rows
    .filter((row) => row.category === 'remilia_22b')
    .map((row) => pool.restore(row).state)
    .find((s) => s.players[0].actionId === 158 && s.players[1].actionId === 564);
  const data = await loadMatchData(5, 6);
  const witness = drillWitness(initial, 'remilia_564_punish', data);
  for (const [words, expected] of [
    [witness.words, 0.5],
    [Array(135).fill(0), -0.25],
  ]) {
    let state = initial;
    const shape = pressureReward(0, { remiliaReboundPunish: 0.5, remiliaReboundMiss: 0.25 });
    for (const word of words) {
      const next = advance(state, word, remilia22bOpponent(state, 1), data, { stats: shape });
      shape.frame(state, next, false);
      state = next;
      if (state.players[1].actionId !== 564) break;
    }
    assert.equal(shape.take(), expected);
  }
});

test('okizeme filters held identities, sizes, hashes and ratings before reading and restores both reset modes', async (t) => {
  const index = await protectedReplayIndex();
  const pins = JSON.parse(
    await readFile(new URL('../analysis/combo/held-out-replays.json', import.meta.url)),
  );
  const pinned = index.rows.get(pins[0].id);
  const good = [...index.rows.values()].find(
    (row) => index.eligible(row) && row.ratings.every((r) => r >= 2300),
  );
  const rows = [
    pinned,
    { ...good, id: 'set-alias', set: pinned.set },
    { ...good, id: 'size-alias', bytes: pinned.bytes },
    { ...good, id: 'hash-alias', sha256: pins[0].sha256 },
    { ...good, id: 'low-rating', ratings: [2299, 2500] },
    good,
  ];
  const reads = [];
  const pool = await extractOkizeme({
    limit: 1,
    index: {
      ...index,
      rows: new Map(rows.map((row) => [row.id, row])),
      read(id) {
        reads.push(id);
        return index.read(id);
      },
    },
  });
  assert.deepEqual(reads, [good.id]);
  const [row] = pool.snapshots;
  assert.equal(row.tag, 'okizeme');
  assert.deepEqual((await verifyGrpoRows([row])).pressure, { set: 0, replayId: 0, sha256: 0 });
  assert.deepEqual(pool.audit.combo, { set: 0, replayId: 0, sha256: 0 });
  const folder = await mkdtemp(join(tmpdir(), 'okizeme-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const path = join(folder, 'pool.json');
  await writeFile(path, JSON.stringify(pool));
  const sample = createEpisodeSampler(false);
  for (const config of [
    { grpoPool: path, grpoIndex: 0, grpoChar: 5 },
    { snapshotPool: path, oppChars: [row.opponent] },
  ]) {
    const { snapshot, opponent } = await sample({ ...config, seed: 42 });
    assert.equal(opponent.type, 'defense-sparring');
    assert.equal(opponent.wakeupMix, true);
    const [p, q] = [snapshot.state.players[row.side], snapshot.state.players[1 - row.side]];
    assert.equal(q.actionId, 98);
    assert.ok(Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY) <= 350);
  }
});

function player(actionId, timer = 0, hp = 10000, sequenceId = 0) {
  return {
    actionId,
    characterId: 5,
    hp,
    sequenceId,
    currentFrame: 2,
    mem: { 2262: timer & 255, 2263: timer >> 8 },
  };
}
function frame(frame, p, q, slots = []) {
  return { frame, players: [p, q], objectManagers: [{ slots }, { slots: [] }] };
}

test('j.6A → j.6C counts persistent Myon hits and blocks without a spawn', () => {
  for (const { hit, gap, sequenceId, manager, handle, expected, delivered = true } of [
    { hit: false, gap: false, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: false, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: true, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 1 },
    { hit: true, gap: true, sequenceId: 3, manager: 0, handle: 42, expected: 0, delivered: false },
    { hit: false, gap: true, sequenceId: 5, manager: 0, handle: 42, expected: 0 },
    { hit: true, gap: true, sequenceId: 3, manager: 1, handle: 42, expected: 0 },
    { hit: false, gap: true, sequenceId: 3, manager: 0, handle: 43, expected: 0 },
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    const myon = { actionId: 899, sequenceId: 0, manager: 0, handle: 42, customData: [0, 0, 0] };
    const state = (tick, id, guard) => frame(tick, player(id), player(guard), [myon]);
    observer.begin();
    observer.event({ kind: 'blockedContact', side: 1, actionId: 307 });
    observer.frame(state(0, 307, 0), state(1, 307, 158), false);
    observer.frame(state(1, 307, 158), state(2, 415, 158), false);
    if (delivered) observer.event({ kind: 'spiritSpent', side: 0, actionId: 415 });
    myon.sequenceId = sequenceId;
    const event = {
      kind: hit ? 'comboHit' : 'blockedContact',
      side: hit ? 0 : 1,
      actionId: 899,
      amount: 100,
      object: { manager, handle },
    };
    for (let tick = 3; tick <= 4; tick++) {
      const before = state(tick - 1, 415, 158);
      if (gap && tick === 3) observer.event({ kind: 'guardExited', side: 1, actionId: 158 });
      observer.event(event, before);
      observer.frame(before, state(tick, 415, hit ? 50 : 158), false);
    }
    assert.equal(totals[counterKeys.indexOf('airJ6cContacts')], expected);
    assert.equal(totals[counterKeys.indexOf('airJ6cGapCount')], gap ? expected : 0);
  }
});

test('exact clone windows follow the real 602 and 605 engine timer', async () => {
  const data = await loadMatchData([5]);
  for (const [spell, duration, cost] of [
    [602, 240, 2],
    [605, 600, 5],
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    let state = startMatch(data);
    state.players[0].positionX = 100;
    state.players[1].positionX = 1100;
    state.players[0].deck = [spell - 400, ...Array(19).fill(0)];
    for (let i = 0; i < cost; i++) assert.ok(drawCard(context(state, data, {}), state.players[0]));
    observer.begin();
    let maxTimer = 0;
    for (let tick = 0; tick < duration + 90; tick++) {
      const next = advance(state, tick === 0 ? 512 : 0, 0, data, {
        stats: { event: (e) => observer.event(e, state) },
      });
      observer.frame(state, next, false);
      maxTimer = Math.max(maxTimer, short(next.players[0], 2262));
      state = next;
    }
    assert.equal(maxTimer, duration);
    const read = (field) => totals[counterKeys.indexOf(field)];
    assert.equal(read(`clone${spell}Casts`), 1);
    assert.equal(read(`clone${spell}ActiveFrames`), duration);
    assert.equal(read(`clone${spell}Damage`), 0);
    assert.equal(read(`clone${spell}GuardCrushes`), 0);
    assert.equal(read('spell603_604Total'), 0);
  }
});

test('clone window damage and crush credit stop at timer clear and round boundary', () => {
  const totals = behaviorTotals(),
    observer = new BehaviorObserver(totals, 0, true);
  const audit = forensicExtension();
  observer.begin();
  const states = [
    frame(0, player(0), player(0)),
    frame(1, player(602, 240), player(0)),
    frame(2, player(602, 239), player(143, 0, 9900)),
    frame(3, player(0), player(90, 0, 9800)),
    frame(4, player(605, 600), player(0, 0, 9800)),
    frame(5, player(605, 599), player(0, 0, 9600)),
    frame(6, player(0), player(0, 0, 9500)),
  ];
  for (let i = 1; i < states.length; i++) {
    if (i === 2) {
      const event = { kind: 'guardCrush', side: 1 };
      observer.event(event);
      audit.event(event, undefined, i, 0, states[i].players);
    }
    observer.frame(states[i - 1], states[i], i === 6);
    audit.frame(states[i - 1], states[i], i === 6);
  }
  const [result] = audit.collect(
    [{ side: 0, spells: [{ id: 602 }, { id: 605 }], strings: [] }],
    [5, 5],
  );
  assert.deepEqual(result.clones, {
    602: { casts: 1, activeFrames: 2, damage: 100, guardCrushes: 1 },
    605: { casts: 1, activeFrames: 2, damage: 200, guardCrushes: 0 },
  });
  assert.equal(result.spells.length, 0);
  for (const [id, fields] of Object.entries(result.clones))
    for (const [field, value] of Object.entries(fields)) {
      const key = `clone${id}${field[0].toUpperCase()}${field.slice(1)}`;
      assert.equal(totals[counterKeys.indexOf(key)], value, key);
    }
});

test('attack spell windows separate prior confirmation from hitstun, armor, block and crush', () => {
  for (const [prior, after, kind, confirmed, trueHit, crushed] of [
    [50, 55, 'comboHit', 1, 1, 0],
    [143, 150, 'blockedContact', 1, 0, 0],
    [0, 0, 'comboHit', 0, 0, 0],
    [0, 55, 'comboHit', 0, 1, 0],
    [0, 143, 'guardCrush', 0, 0, 1],
  ]) {
    const totals = behaviorTotals(),
      obs = new BehaviorObserver(totals, 0, true);
    const a = frame(1, player(0), player(prior)),
      b = frame(2, player(603), player(after));
    obs.begin();
    if (kind === 'guardCrush') obs.event({ kind: 'blockedContact', side: 1, actionId: 603 }, a);
    obs.event({ kind, side: kind === 'comboHit' ? 0 : 1, actionId: 603, amount: 100 }, a);
    obs.frame(a, b, true);
    for (const [key, value] of Object.entries({
      Confirmed: confirmed,
      TrueHit: trueHit,
      GuardCrush: crushed,
    }))
      assert.equal(totals[counterKeys.indexOf('spell603_604' + key)], value);
  }
});

test('spell projectiles can land after recovery and blocked chip remains ineffective', () => {
  for (const hit of [false, true]) {
    const shape = pressureReward(0, { wastedSpell: 1 });
    const from = frame(1, player(0), player(0));
    const object = { manager: 0, handle: 42 };
    const cast = frame(2, player(604), player(0), [object]);
    shape.event({ kind: 'spawn', side: 0, actionId: 604, object });
    shape.frame(from, cast, false);
    const recovery = frame(3, player(0), player(0), [object]);
    shape.frame(cast, recovery, false);
    assert.equal(shape.take(), 0);
    shape.event({ kind: hit ? 'comboHit' : 'chip', side: 0, actionId: 899, amount: 100, object });
    shape.frame(recovery, frame(4, player(0), player(hit ? 50 : 150, 0, 9900)), false);
    assert.equal(shape.take(), hit ? 0 : -0.65);
  }
});

test('shaping leads to exact additive shares and exempts successful uncovered charges', () => {
  for (const [type, id, hit, expected] of [
    ['charge', 304, false, -0.13],
    ['charge', 304, true, 0],
    ['charge', 302, false, -0.13],
    ['charge', 302, true, 0],
    ['tight', 510, false, 0.071],
    ['gap', 510, false, -0.19],
    ['gap', 511, false, -0.19],
  ]) {
    const totals = behaviorTotals(),
      observer = new BehaviorObserver(totals, 0, true);
    const shape = pressureReward(
      0,
      { uncoveredCharge: 0.13, gapless236b: 0.071, gapped236: 0.19 },
      undefined,
      observer,
    );
    const initial = frame(0, player(0), player(0));
    observer.begin();
    observer.discount = 0.997;
    let raw = 0;
    function step(before, after, ...events) {
      events.forEach((event) => shape.event(event));
      shape.frame(before, after, false);
      raw += observer.discount * shape.take();
    }
    if (type === 'charge') {
      const charging = frame(1, player(id, 0, 10000, 1), player(0));
      step(initial, charging);
      step(
        charging,
        frame(2, player(0), player(hit ? 50 : 0)),
        ...(hit ? [{ side: 0, kind: 'comboHit', actionId: id }] : []),
      );
    } else {
      const normal = frame(1, player(303), player(155));
      const special = frame(2, player(id), player(type === 'tight' ? 155 : 0));
      step(initial, normal, { side: 1, kind: 'blockedContact', actionId: 303 });
      step(normal, special);
      step(special, frame(3, player(id), player(type === 'tight' ? 155 : 200)), {
        side: 1,
        actionId: id,
        kind: type === 'tight' ? 'blockedContact' : 'projectileGrazed',
      });
    }
    assert.ok(Math.abs(raw - expected * observer.discount) < 1e-12);
    observer.finish(1, false, raw);
    assert.ok(Math.abs(observer.rewards.reduce((sum, x) => sum + x, 0) - raw) < 1e-9);
  }
});

test('forensics distinguishes a j.2A → 2C conversion from a direct 2C opener', () => {
  const audit = forensicExtension(),
    a = { id: 0, characterId: 5, actionId: 560 },
    b = { id: 1, characterId: 5, actionId: 143 };
  const crush = (tick) => {
    audit.event({ kind: 'guardCrush', side: 1 }, undefined, tick, 0, [a, b]);
    audit.block(a, b, { id: 560, frame: tick - 10 }, tick, 0);
  };
  const hit = (tick, id, damage, comboCount) => {
    audit.event(
      { kind: 'comboHit', side: 0, amount: damage, hits: 1, actionId: id },
      { id, frame: tick - 4 },
      tick,
      0,
      [{ ...a, comboCount }, b],
    );
  };
  crush(100);
  hit(140, 308, 700, 1);
  hit(180, 412, 240, 2);
  crush(230);
  hit(261, 412, 300, 1);
  const [result] = audit.collect([{ side: 0, spells: [], strings: [] }], [5, 5]);
  assert.deepEqual(
    result.crushes.map((row) => [row.route, row.damage]),
    [
      ['j2a_2c', 940],
      ['direct_2c', 300],
    ],
  );
});

test('Module C pool records exclude both benchmarks before reading protected payloads', async () => {
  const index = await protectedReplayIndex();
  const pins = JSON.parse(
    await readFile(new URL('../analysis/combo/held-out-replays.json', import.meta.url), 'utf8'),
  );
  for (const pin of pins) await assert.rejects(index.read(pin.id), /before payload read/);
  assert.equal(index.reads.size, 0);
  for (const name of ['grpo-snapshots-v4-4', 'rival-counterplay-snapshots-v3']) {
    const { snapshots } = JSON.parse(
      await readFile(new URL(`../output/analysis/${name}.json`, import.meta.url), 'utf8'),
    );
    const result = await verifyGrpoRows(snapshots);
    assert.deepEqual(result.pressure, { set: 0, replayId: 0, sha256: 0 });
    assert.deepEqual(result.combo, { set: 0, replayId: 0, sha256: 0 });
    assert.equal(result.heldComboSnapshots, 60);
  }
});
