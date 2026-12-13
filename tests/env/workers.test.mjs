// 验证训练进程和线程池按相同协议恢复快照、执行动作，并返回一致的奖励和观测。
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { HAND_SLOTS, MACRO_V4_ENV_DIM, MACRO_V4_SELF_DIM } from '../../features/frame.ts';
import { top10 } from '../../ml/datasets/snapshots/training-snapshot-pool.ts';
import { advance, loadMatchData, startMatch } from '../../battle/engine.ts';
import { context, setAction } from '../../battle/queries/replay.ts';
import { alwaysTechWord } from '../../scenarios/drills/combo-drill.ts';
import { MAINSTREAM_YOUMU_DECKS, trainingDecks } from '../../scenarios/decks/index.ts';
import { getMainstreamOpponentDeck } from '../../scenarios/decks/catalog.ts';
import { spiritPenalty } from '../../ml/train/rewards/spirit-penalty.ts';
import { workerShaping } from '../../ml/train/rewards/worker-shaping.ts';
import {
  BehaviorObserver,
  behaviorTotals,
  counterKeys,
  rewardIndex,
} from '../../ml/analyzers/index.ts';
import { loadMacroMatchData } from '../../macro/match-data.ts';
import { Readable } from 'node:stream';
import { readBinaryPackets } from '../../env/workers/protocol.ts';
import { workerSnapshots } from '../helpers/worker-snapshots.mjs';
import { CARD_EMBED_VOCAB, MACRO_V4_SCHEMA } from '../../features/frame.ts';

test('generic rival samples each mainstream deck for both seats', () => {
  for (const char of [0, 2, 6, 7, 13])
    for (const i of [0, 1, 2]) {
      const decks = trainingDecks(null, 'god', { char: 5 }, {}, () => (i + 0.5) / 3, char);
      assert.deepEqual(decks, [getMainstreamOpponentDeck(char, i), MAINSTREAM_YOUMU_DECKS[i]]);
      assert.ok(decks.every((deck) => deck.length === 20));
    }
});

test('guard and counter-taken rewards use the correct side and saturate per episode', () => {
  for (const side of [0, 1]) {
    const shaping = workerShaping(side, { block: 0.25, counterTaken: 0.5 });
    for (let i = 0; i < 31; i++) {
      shaping.event({ kind: 'blockedContact', side: 1 - side });
      shaping.event({ kind: 'counterHit', side });
      assert.equal(shaping.take(), 0);
      shaping.event({ kind: 'blockedContact', side });
      assert.equal(shaping.take(), i < 30 ? 0.25 : 0);
      shaping.event({ kind: 'counterHit', side: 1 - side });
      assert.equal(shaping.take(), i < 5 ? -0.5 : 0);
    }
    assert.equal(shaping.totals.block, 31);
    assert.equal(shaping.totals.counterTaken, 31);
  }
});

test('behavior counters follow actual charge, spell contacts, guard exits and receipts', () => {
  const totals = behaviorTotals(),
    observer = new BehaviorObserver(totals, 0, true);
  const counts = (key) => totals[counterKeys.indexOf(key)];
  const player = (actionId, sequenceId = 0, spirit = 500) => ({
    actionId,
    sequenceId,
    currentFrame: 0,
    positionX: 0,
    spirit,
    characterId: 5,
  });
  const state = (own, opp, slots = []) => ({ players: [own, opp], objectManagers: [{ slots }] });
  const cover = {
    actionId: 801,
    sequenceId: 0,
    customData: [0, 0, 0, 8],
    collisionLimit: 1,
    collisionType: 0,
  };
  const frame = (from, to, oppFrom, oppTo = oppFrom, slots) =>
    observer.frame(state(from, player(oppFrom)), state(to, player(oppTo), slots), false);
  observer.begin();
  observer.discount = 1;
  for (const shots of [[], [cover]]) {
    frame(player(0), player(304), 0, 0, shots);
    frame(player(304), player(304, 1), 0);
  }
  assert.equal(counts('charged3ATotal'), 2);
  assert.equal(counts('uncoveredCharged3A'), 1);
  for (const id of [603, 604]) {
    frame(player(0), player(id), 0);
    observer.event({ kind: 'chip', side: 0, actionId: id, amount: 9, victimActionId: 150 });
    if (id === 604) observer.event({ kind: 'comboHit', side: 0, actionId: id, amount: 60 });
    frame(player(id), player(id), 150, id === 604 ? 51 : 150);
    frame(player(id), player(0), 0);
  }
  assert.equal(counts('spell603_604Total'), 2);
  assert.equal(counts('spell603_604ChipOnly'), 1);
  for (const [id, previous, expected] of [
    [510, 304, 'b236GapCount'],
    [511, 304, 'c236GapCount'],
    [415, 307, 'airJ6cGapCount'],
  ]) {
    observer.event({ kind: 'blockedContact', side: 1, actionId: previous });
    frame(player(previous), player(previous), 150);
    frame(player(previous), player(id), 150, 150);
    if (id === 415) {
      observer.event({ kind: 'spiritSpent', side: 0, actionId: 415 });
      observer.event(
        {
          kind: 'spawn',
          side: 0,
          spawner: { manager: 0, handle: 1 },
          object: { manager: 0, handle: 2 },
        },
        state(player(415), player(150), [
          { actionId: 899, sequenceId: 3, customData: [0, 0, 0], handle: 1 },
        ]),
      );
    }
    frame(player(id), player(id), 150, 0);
    observer.event({ kind: 'blockedContact', side: 1, actionId: id === 415 ? 801 : id });
    if (id === 415)
      observer.event({ kind: 'projectileBlocked', side: 1, object: { manager: 0, handle: 2 } });
    frame(player(id), player(id), 0, 150);
    assert.equal(counts(expected), 1);
  }
  frame(player(214, 0, 200), player(214), 0);
  frame(player(214, 0, 199), player(0), 0);
  assert.equal(counts('lowSpiritFlightFrames'), 1);
  observer.event({ kind: 'guardCrush', side: 0 });
  assert.equal(counts('selfGuardCrushCount'), 1);
  observer.finish(1, false);
  observer.begin();
  observer.finish(2, false);
  observer.begin();
  observer.finish(3, false);
  assert.deepEqual([...totals.slice(0, 4)], [3, 1, 1, 1]);
});

test('behavior totals include discounted guard crush reward exactly once', () => {
  const totals = behaviorTotals(),
    observer = new BehaviorObserver(totals, 0, true);
  const shaping = workerShaping(0, { guardCrush: 0.25 }, undefined, observer);
  observer.begin();
  observer.discount = 0.5;
  shaping.event({ kind: 'guardCrush', side: 1 });
  assert.equal(shaping.take(), 0.25);
  observer.finish(1, false);
  assert.equal(totals[counterKeys.length + rewardIndex.guardCrush], 0.125);
});

test('selective macro match data loads just the requested characters', async () => {
  const selective = await loadMacroMatchData(new Set([5, 2]));
  assert.ok(selective.cardTable(2));
  assert.ok(selective.cardTable(5));
  assert.equal(selective.cardTable(6), undefined);
  const duplicate = await loadMacroMatchData([5, 2, 2]);
  assert.deepEqual(duplicate.actionData(2, 0), selective.actionData(2, 0));

  const all = await loadMacroMatchData(true);
  assert.ok(Array.from({ length: 20 }, (_, id) => all.cardTable(id)).every(Boolean));
  const mirror = await loadMacroMatchData(false);
  assert.ok(mirror.cardTable(5));
  assert.equal(mirror.cardTable(2), undefined);
});

test('spirit shaping charges the correct side and caps charges within each episode', () => {
  for (const side of [0, 1]) {
    const cost = spiritPenalty(side, 1, 0.005);
    cost.event({ side: 1 - side, kind: 'guardCrush' });
    assert.equal(cost.take({ actionId: 214, spirit: 201 }, { actionId: 0 }), 0);
    for (let i = 0; i < 6; i++) cost.event({ side, kind: 'guardCrush' });
    assert.equal(cost.take({ actionId: 213, spirit: 200 }, { actionId: 0 }), 3);
    for (let i = 0; i < 110; i++)
      assert.equal(cost.take({ actionId: 214, spirit: 200 }, { actionId: 0 }), i < 100 ? 0.005 : 0);
    assert.equal(spiritPenalty(side, 0, 0).take({ actionId: 214, spirit: 1 }, { actionId: 0 }), 0);
  }
});

test('low-spirit flight is free throughout opponent hitstun and still charges queued crushes', () => {
  const cost = spiritPenalty(0, 1, 0.005);
  const flight = { actionId: 214, spirit: 200 };
  cost.event({ side: 0, kind: 'guardCrush' });
  assert.equal(cost.take(flight, { actionId: 50 }), 1);
  assert.equal(cost.take(flight, { actionId: 149 }), 0);
  for (const actionId of [49, 150]) assert.equal(cost.take(flight, { actionId }), 0.005);
});

test('combo resets pay on the limit hit once, finish its reaction, and drop on the first air or ground tech', async (t) => {
  const { createComboDrill } = await import('../../scenarios/drills/combo-drill.ts');
  const data = await loadMatchData(5, 0);
  for (const id of [53, 71, 98, 0]) {
    const side = id === 71 ? 1 : 0;
    let state = startMatch(data, side ? 0 : 5, 7, 14, side ? 5 : 0);
    const p = state.players[side],
      q = state.players[1 - side];
    p.positionX = side ? 560 : 500;
    q.positionX = side ? 500 : 560;
    if (id === 53) setAction(context(state, data, {}), p, 302);
    if (id === 71) q.positionY = 120;
    setAction(context(state, data, {}), q, id);
    q.realLimit = id === 53 ? 99 : 0;
    const drill = createComboDrill(state, side, { limit100Bonus: 7, comboDropPenalty: 2 });
    const horizon = id ? 200 : 3;
    let frames = 0,
      sum = 0,
      firstLimit = 0;
    const initialHp = q.hp;
    while (!drill.done && frames < horizon) {
      state = advance(
        state,
        side ? alwaysTechWord(state, 0) : 0,
        side ? 0 : alwaysTechWord(state, 1),
        data,
        {},
      );
      frames++;
      const credit = !firstLimit && state.players[1 - side].realLimit >= 100;
      if (credit) firstLimit = frames;
      const reward = drill.tick(state, false);
      assert.equal(reward, (credit ? 7 : 0) - (drill.stats.comboDropped ? 2 : 0));
      sum += reward;
    }
    const dmgDealt = initialHp - state.players[1 - side].hp;
    const episode = drill.stats;
    assert.equal(episode.comboEpisode, true);
    assert.equal(episode.comboLimit100, id === 53);
    assert.equal(episode.comboDropped, id === 71 || id === 98);
    assert.equal(episode.comboDamage, dmgDealt);
    assert.equal(episode.comboMaxHits, Number(id === 53));
    assert.equal(sum, id === 53 ? 7 : id ? -2 : 0);
    if (id === 53) assert.ok(firstLimit > 0 && frames > firstLimit && frames < horizon);
    if (id === 71) assert.equal(frames, 1);
    if (id === 98) assert.ok(frames < horizon);
    if (id === 0) assert.equal(frames, horizon);
    if (id) assert.ok([180, 181, 197, 198, 199].includes(state.players[1 - side].actionId));
  }
});

test('macro pipe reassembles split headers and large weight packets', async () => {
  const small = Buffer.from([3, 0, 0, 0, 5, 6, 7]);
  const large = Buffer.alloc(1_700_004, 149);
  large.writeUInt32LE(large.length - 4, 0);
  const bytes = Buffer.concat([small, large, small]);
  const fragments = [
    bytes.subarray(0, 1),
    bytes.subarray(1, 9),
    bytes.subarray(9, 81000),
    bytes.subarray(81000),
  ];
  const length = (chunk) => (chunk.length < 4 ? Infinity : 4 + chunk.readUInt32LE(0));
  const received = await Array.fromAsync(readBinaryPackets(Readable.from(fragments), length));
  assert.deepEqual(received, [small, large, small]);
  await assert.rejects(
    Array.fromAsync(readBinaryPackets(Readable.from([small.subarray(0, -1)]), length)),
    /Incomplete binary macro request/,
  );
});

const local = (path) => fileURLToPath(new URL(path, import.meta.url));

test('V4 exporter writes aligned card tokens and observation rows', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'macro-v4-export-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const replays = join(dir, 'replays'),
    out = join(dir, 'dataset');
  await mkdir(replays);
  await copyFile(
    local('../../showcases/22_ppo_v3_allround1_vs_sakuya_bo3_deck20.rep'),
    join(replays, 'match.rep'),
  );
  const run = spawnSync(
    process.execPath,
    [
      local('../../ml/datasets/export-macro-dataset.ts'),
      '--feature-version',
      '4',
      '--replays',
      replays,
      '--out',
      out,
      '--workers',
      '1',
    ],
    { encoding: 'utf8', timeout: 240_000 },
  );
  // A single matchup has a constant opponent identity.
  assert.equal(run.status, 1, run.error?.message ?? run.stderr);
  assert.match(run.stderr, /health gate #1 failed/);
  const health = JSON.parse(await readFile(join(out, 'health.json'), 'utf8'));
  assert.equal(health.passed, false);
  assert.equal(health.invalid_token_count, 0);
  assert.ok(health.unexpected_constant_columns.includes('environment.character2'));
  const meta = JSON.parse(await readFile(join(out, 'meta.json'), 'utf8'));
  assert.equal(meta.featureVersion, 4);
  assert.equal(meta.schema, MACRO_V4_SCHEMA);
  assert.equal(meta.macroSchema, MACRO_V4_SCHEMA);
  assert.equal(meta.cardVocabSize, CARD_EMBED_VOCAB);
  assert.equal(meta.handSlots, HAND_SLOTS);
  assert.ok(meta.totalMacroSteps > 0);
  const names = await readdir(out);
  for (const [file, width, bytes] of [
    ['self.f32', MACRO_V4_SELF_DIM, 4],
    ['env.f32', MACRO_V4_ENV_DIM, 4],
    ['self_card_ids.bin', HAND_SLOTS, 2],
    ['opp_card_ids.bin', HAND_SLOTS, 2],
  ]) {
    assert.ok(names.includes(file), file);
    const data = await readFile(join(out, file));
    assert.equal(data.length, meta.totalMacroSteps * width * bytes, file);
    if (bytes === 2) {
      let nonempty = 0;
      for (let offset = 0; offset < data.length; offset += 2) {
        const token = data.readUInt16LE(offset);
        assert.ok(token < CARD_EMBED_VOCAB, file);
        nonempty += Number(token > 0);
      }
      assert.ok(nonempty > 0, file);
    }
  }
});

test('both seats and all specialist categories survive independent binary pool resets', async (t) => {
  const { loadTrainingPool, shareTrainingPool, attachTrainingPool, sha256 } =
    await import('../../scenarios/snapshots/index.ts');
  const { resetBattle } = await import('../../env/index.ts');
  const { paths } = await workerSnapshots(t);
  const data = await loadMatchData(top10);
  for (const name of ['pressure', 'specialist', 'combo', 'rival']) {
    const file = paths[name],
      bytes = await readFile(file);
    const pool = await loadTrainingPool(file, {
      verifiedSha256: sha256(bytes),
      specialist: name === 'specialist',
      combo: ['combo', 'rival'].includes(name),
      generic: name === 'rival',
    });
    const attached = attachTrainingPool(structuredClone(shareTrainingPool(pool)));
    for (const [index, row] of pool.rows.entries()) {
      const spec = { kind: 'snapshot', pool: attached, index, seed: 9 };
      const { state, side } = resetBattle(data, spec);
      assert.equal(side, row.side);
      assert.equal(state.players[1 - side].characterId, row.opponent);
      assert.deepEqual(state, pool.at(index).state);
      state.players[side].mem[0] ^= 1;
      assert.notDeepEqual(state, resetBattle(data, spec).state);
    }
  }
});
