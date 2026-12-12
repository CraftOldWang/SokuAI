// 验证训练进程和线程池按相同协议恢复快照、执行动作，并返回一致的奖励和观测。
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import {
  extractSelfFeaturesV2,
  HAND_SLOTS,
  MACRO_V4_ENV_DIM,
  MACRO_V4_SELF_DIM,
} from '../../ml/features.mjs';
import {
  restoreSnapshot,
  pack,
  poolFormat,
  top10,
} from '../../analysis/pressure/training-snapshot-pool.mjs';
import { advance, loadMatchData, startMatch } from '../../battle/engine.mjs';
import { Eb as context, sa as setAction } from '../../battle/game-rules.mjs';
import { alwaysTechWord } from '../../ml/combo-drill.mjs';
import { MAINSTREAM_YOUMU_DECKS, trainingDecks } from '../../ml/youmu-decks.mjs';
import { replaySpecialistProfiles, specialistProfiles } from '../../ml/specialist-drill.mjs';
import { getMainstreamOpponentDeck } from '../../ml/opponent-decks.mjs';
import { spiritPenalty } from '../../ml/spirit-economy.mjs';
import { workerShaping } from '../../ml/train/rewards/worker-shaping.ts';
import {
  BehaviorObserver,
  behaviorTotals,
  counterKeys,
  opponentCode,
  rewardIndex,
  rewardKeys,
} from '../../ml/behavior-telemetry.mjs';
import { episodeRng } from '../../ml/pressure-episodes.mjs';
import { loadMacroMatchData } from '../../ml/macro-match-data.mjs';
import { inferenceModelPath } from '../../ml/model-paths.mjs';
import { Readable } from 'node:stream';
import { readBinaryPackets } from '../../ml/read-binary-packets.mjs';
import { workerSnapshots } from '../helpers/worker-snapshots.mjs';
import { recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { CARD_EMBED_VOCAB, MACRO_V4_SCHEMA } from '../../ml/features.mjs';
import { MACRO_COUNT } from '../../ml/macro-vocabulary.mjs';

const fixturePreload = new URL('../helpers/worker-partition.mjs', import.meta.url).href;

test('generic rival samples each mainstream deck for both seats', () => {
  for (const char of [0, 2, 6, 7, 13])
    for (const i of [0, 1, 2]) {
      const decks = trainingDecks(null, 91, { char: 5 }, {}, () => (i + 0.5) / 3, char);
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

const worker = fileURLToPath(new URL('../../ml/rl-env-worker-macro.mjs', import.meta.url));
function resetPacket(config) {
  const msg = Buffer.from(JSON.stringify({ envIndices: [0], configs: [config] }));
  const header = Buffer.alloc(5);
  header[0] = 1;
  header.writeUInt32LE(msg.length, 1);
  return Buffer.concat([header, msg]);
}

test('named worker isolates legacy shaping flags and exports live time-limit bootstrap; explicit legacy is identical', () => {
  const config = {
    seed: 7,
    gamma: 0.997,
    maxFrames: 1,
    opponent: { type: 'lua', difficulty: 'normal' },
    pressureReward: { block: 100, graze: 999, rawChargeAttempt: 50 },
    selfCrushPenalty: 70,
    dmgTakenWeight: 88,
    winBonus: 123,
    curriculumCategory: 'lua',
  };
  function run(profile) {
    const result = spawnSync(process.execPath, [worker, '1', '71'], {
      input: Buffer.concat([
        resetPacket({ ...config, ...(profile ? { rewardProfile: profile } : {}) }),
        Buffer.from([2, 0, 0, 3]),
      ]),
    });
    assert.equal(result.status, 0, result.stderr.toString());
    const packet = 12 + (77 + 71 + 3) * 4 + 114;
    const metaLength = result.stdout.readUInt32LE(packet + 8);
    const info = JSON.parse(result.stdout.subarray(packet * 2, packet * 2 + metaLength))[0];
    return { info, reward: result.stdout.readFloatLE(packet + 12 + (77 + 71 + 2) * 4) };
  }
  assert.deepEqual(run('legacy'), run(undefined));
  for (const profile of ['rival_normal_v3_3', 'clean_v2']) {
    const { info, reward } = run(profile);
    assert.equal(info.rewardProfile, profile);
    assert.equal(info.winner, 'truncated');
    assert.equal(info.truncated, true);
    assert.equal(info.matchCompleted, false);
    assert.equal(info.curriculumCategory, 'lua');
    assert.equal(info.bootstrapObservation.self.length, 77);
    assert.equal(info.bootstrapObservation.env.length, 71);
    assert.equal(Object.keys(info.rewardLedger).length, 10);
    assert.equal(reward, 0);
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

test('behavior wire totals add up to unchanged step reward and drain once', () => {
  const config = {
    seed: 7,
    gamma: 0.997,
    maxFrames: 1,
    opponent: { type: 'lua', difficulty: 'normal' },
  };
  function run(enabled) {
    const flags = ['--pipeline-telemetry', ...(enabled ? ['--behavior-telemetry'] : [])];
    const result = spawnSync(process.execPath, [worker, '1', '71', ...flags], {
      input: Buffer.concat([resetPacket(config), Buffer.from([2, 0, 0, 4, 4, 3])]),
    });
    assert.equal(result.status, 0, result.stderr.toString());
    const base = 12 + (77 + 71 + 3) * 4 + 114;
    const packet = base + 80 + (enabled ? 2 : 0);
    const metadata = result.stdout.readUInt32LE(packet + 8);
    const reward = result.stdout.readFloatLE(packet + 12 + (77 + 71 + 2) * 4);
    if (enabled) {
      const tail = 3 * packet + metadata;
      const signed = rewardKeys.map((_, i) =>
        result.stdout.readDoubleLE(tail + (counterKeys.length + i) * 8),
      );
      const wire = (counterKeys.length + 2 * rewardKeys.length) * 8;
      assert.equal(result.stdout.readUInt16LE(base), opponentCode(5, 'lua', 'normal'));
      assert.ok(Math.abs(signed.reduce((a, b) => a + b, 0) - reward) < 1e-5);
      const nextTail = tail + wire + packet;
      assert.equal(nextTail + wire, result.stdout.length);
      assert.ok(result.stdout.subarray(nextTail).every((x) => x === 0));
    }
    return {
      reward,
      episode: JSON.parse(result.stdout.toString('utf8', 2 * packet, 2 * packet + metadata)),
    };
  }
  assert.deepEqual(run(true), run(false));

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

test('selective V4 worker produces identical observations and episodes for a seeded matchup', () => {
  const config = {
    seed: 7,
    gamma: 0.997,
    maxFrames: 1,
    oppChars: [2],
    opponent: { type: 'lua', oppCharId: 2 },
  };
  const input = Buffer.concat([resetPacket(config), Buffer.from([2, 0, 0, 3])]);
  const payloadBytes = 16 + (MACRO_V4_SELF_DIM + MACRO_V4_ENV_DIM + 3) * 4 + 114 + HAND_SLOTS * 4;
  function run(flags) {
    const result = spawnSync(process.execPath, [worker, '1', String(MACRO_V4_ENV_DIM), ...flags], {
      input,
    });
    assert.equal(result.status, 0, result.stderr.toString());
    assert.equal(result.stdout.subarray(0, 4).toString(), 'MCV4');
    result.stdout.fill(0, payloadBytes + 4, payloadBytes + 12); // Omit step wall time.
    return result.stdout;
  }
  assert.deepEqual(run(['--chars', '5,2,5']), run([]));
});

test('selective worker rejects malformed lists and unloaded character requests', () => {
  for (const csv of ['', '2,,5', '2,20']) {
    const result = spawnSync(process.execPath, [worker, '1', '190', '--chars', csv], {
      input: Buffer.from([3]),
    });
    assert.equal(result.status, 1);
    assert.match(result.stderr.toString(), /Invalid --chars/);
  }
  const missing = {
    seed: 7,
    gamma: 0.997,
    maxFrames: 1,
    opponent: { type: 'lua', oppCharId: 6 },
  };
  const result = spawnSync(process.execPath, [worker, '1', '190', '--chars', '2,5'], {
    input: resetPacket(missing),
  });
  assert.equal(result.status, 1);
  assert.match(
    result.stderr.toString(),
    /Character ID 6 is not loaded in this worker \(loaded: 2,5\)/,
  );
});

for (const [width, tag, char] of [
  [71, ''],
  [91, 'MCV2'],
  [91, 'MCV2', 13],
])
  test(`macro IPC round trip at env width ${width}${char === undefined ? '' : ` for character ${char}`}`, () => {
    const packet = resetPacket({
      seed: 7,
      gamma: 0.997,
      maxFrames: 1,
      opponent: { type: 'lua', difficulty: 'normal' },
    });
    const flags = char === undefined ? [] : ['--p1-char', String(char)];
    const run = spawnSync(process.execPath, [worker, '1', String(width), ...flags], {
      input: Buffer.concat([packet, Buffer.from([2, 0, 0, 3])]),
    });
    assert.equal(run.status, 0, run.stderr.toString());
    // Both legacy schemas have 77 self features; V2 adds four magic bytes.
    const payloadBytes = 12 + (77 + width + 3) * 4 + 114;
    const second = tag.length + payloadBytes;
    assert.equal(run.stdout.subarray(0, tag.length).toString(), tag);
    assert.equal(run.stdout.subarray(second, second + tag.length).toString(), tag);
    const [episode] = JSON.parse(run.stdout.subarray(second * 2));
    assert.equal(episode.frames, 1);
    assert.equal(episode.pool, 'lua');
    assert.equal(episode.p1Char, char);
    assert.equal(episode.snapshot, undefined);
  });

for (const [width, header, self] of [
  [91, 16, 77],
  [102, 16, 100],
  [190, 16, MACRO_V4_SELF_DIM],
]) {
  test(`opponent character dropout changes only env[71:91] at width ${width}`, () => {
    const packet = (maskOppChar) =>
      resetPacket({
        seed: 7,
        gamma: 0.997,
        maxFrames: 12,
        maskOppChar,
        opponent: { type: 'lua', difficulty: 'normal', oppCharId: 5 },
      });
    const step = Buffer.from([2, 0, 0]);
    const run = spawnSync(
      process.execPath,
      [worker, '1', String(width), ...(width === 91 ? [] : ['true'])],
      {
        input: Buffer.concat([
          packet(false),
          step,
          packet(true),
          step,
          packet(false),
          step,
          Buffer.from([3]),
        ]),
      },
    );
    assert.equal(run.status, 0, run.stderr.toString());
    const bytes = header + (self + width + 3) * 4 + 114 + (width === 190 ? HAND_SLOTS * 4 : 0);
    const start = header + (self + 71) * 4,
      end = start + 20 * 4;
    for (let observation = 0; observation < 2; observation++) {
      const original = run.stdout.subarray(observation * bytes, (observation + 1) * bytes);
      const masked = Buffer.from(original);
      assert.equal(original.readFloatLE(start + 5 * 4), 1);
      masked.fill(0, start, end);
      assert.deepEqual(
        run.stdout.subarray((2 + observation) * bytes + header, (3 + observation) * bytes),
        masked.subarray(header),
      );
      assert.deepEqual(
        run.stdout.subarray((4 + observation) * bytes + header, (5 + observation) * bytes),
        original.subarray(header),
      );
    }
  });
}

function openWorker(t, flags = [], width = 102, fixtures) {
  const child = spawn(
    process.execPath,
    [
      ...(fixtures ? ['--import', fixturePreload] : []),
      worker,
      '1',
      String(width),
      'true',
      ...flags,
    ],
    {
      env: fixtures ? { ...process.env, TH123_TEST_PARTITION: fixtures.dir } : process.env,
      stdio: ['pipe', 'pipe', 'inherit'],
    },
  );
  const v4 = width === MACRO_V4_ENV_DIM;
  const maskOffset = ((v4 ? MACRO_V4_SELF_DIM : 100) + width + 3) * 4 + 4;
  const exit = once(child, 'exit');
  const chunks = child.stdout[Symbol.asyncIterator]();
  let buffer = Buffer.alloc(0);
  async function read(n) {
    while (buffer.length < n) {
      const chunk = await chunks.next();
      if (chunk.done) throw Error('Truncated worker response');
      buffer = Buffer.concat([buffer, chunk.value]);
    }
    const result = buffer.subarray(0, n);
    buffer = buffer.subarray(n);
    return result;
  }
  async function response() {
    assert.equal((await read(4)).toString(), v4 ? 'MCV4' : 'MCV3');
    const metaLen = (await read(12)).readUInt32LE(8);
    const body = await read(maskOffset + 110 + (v4 ? HAND_SLOTS * 4 : 0));
    return { body, episodes: metaLen ? JSON.parse(await read(metaLen)) : [] };
  }
  t.after(async () => {
    if (child.exitCode === null) child.stdin.end(Buffer.from([3]));
    assert.equal((await exit)[0], 0);
  });
  return { child, response, maskOffset };
}

test('human BC worker selects the model character and equips its observed deck', async (t) => {
  const path = fileURLToPath(
    new URL('../../models/sakuya_ppo_macro_v3_4_normal_final.json', import.meta.url),
  );
  const { child, response } = openWorker(t, [
    '--chars',
    '2,5',
    '--human-opp-models',
    path,
    '--human-opp-prob',
    '1',
  ]);
  child.stdin.write(resetPacket({ seed: 3, gamma: 1, maxFrames: 1, oppChars: [2] }));
  await response();
  child.stdin.write(Buffer.from([2, 0, 0]));
  const {
    episodes: [episode],
  } = await response();
  assert.equal(episode.pool, 'human-bc');
  assert.equal(episode.oppCharId, 2);
  assert.deepEqual(episode.decks[1], getMainstreamOpponentDeck(2));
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

test('specialist resets use the matching defender and their own frame horizon', async (t) => {
  const fixtures = await workerSnapshots(t);
  const { child, response } = openWorker(t, [], 102, fixtures);
  const profiles = new Set();
  const path = fixtures.paths.specialist;
  for (let seed = 1; seed <= 32 && profiles.size < 3; seed++) {
    child.stdin.write(
      resetPacket({
        seed,
        gamma: 1,
        maxFrames: 99,
        oppChars: [2],
        specialistPool: path,
        specialistHorizon: 1,
        techCatchBonus: 2,
        punishBonus: 3,
      }),
    );
    const { body } = await response();
    const macro = body.subarray(824, 879).findIndex(Boolean),
      mask = body[879 + macro];
    child.stdin.write(Buffer.from([2, macro, Math.log2(mask & -mask)]));
    const {
      episodes: [episode],
    } = await response();
    assert.equal(episode.frames, 1);
    assert.equal(episode.specialistEpisode, true);
    assert.equal(episode.specialistCategory, episode.snapshot.category);
    assert.equal(episode.opponentType, specialistProfiles[episode.specialistCategory]);
    assert.equal(episode.oppCharId, 2);
    profiles.add(episode.opponentType);
  }
  assert.deepEqual(profiles, new Set(Object.values(replaySpecialistProfiles)));
});

test('V4.3 worker starts Iku sparring and restores all three new drill categories', async (t) => {
  const fixtures = await workerSnapshots(t);
  const { child, response, maskOffset } = openWorker(
    t,
    ['--chars', '5,6,13'],
    MACRO_V4_ENV_DIM,
    fixtures,
  );
  async function play(config) {
    child.stdin.write(resetPacket({ gamma: 1, maxFrames: 1, ...config }));
    const { body } = await response();
    const macro = body.subarray(maskOffset, maskOffset + 55).findIndex(Boolean),
      mask = body[maskOffset + 55 + macro];
    child.stdin.write(Buffer.from([2, macro, Math.log2(mask & -mask)]));
    const {
      episodes: [episode],
    } = await response();
    return episode;
  }
  const iku = await play({
    seed: 31,
    oppChars: [13],
    opponent: { type: 'defense-sparring', oppCharId: 13 },
  });
  assert.equal(iku.oppCharId, 13);
  assert.equal(iku.opponentType, 'defense-sparring');
  for (const [kind, categories] of [
    ['combo', ['guard_crush_followup']],
    ['specialist', ['remilia_22b_defense', 'remilia_564_punish']],
  ]) {
    const path = fixtures.paths[kind];
    for (const category of categories) {
      const rows = fixtures.bank[kind].filter((row) => row.opponent === 6);
      const seed = Array.from({ length: 1000 }, (_, i) => i + 1).find(
        (n) => rows[Math.floor(episodeRng(n, 'snapshot')() * rows.length)].category === category,
      );
      assert.ok(seed);
      const episode = await play({
        seed,
        oppChars: [6],
        opponent: { oppCharId: 6 },
        [kind + 'Pool']: path,
        [kind + 'Horizon']: 1,
      });
      assert.equal(episode.snapshot.category, category);
      assert.equal(episode.opponentType, kind === 'combo' ? 'always-tech' : 'remilia_22b');
      assert.equal(episode[`${kind}Episode`], true);
      if (kind === 'combo') assert.equal(episode.comboDropped, false);
    }
  }
});

test('binary V3 worker restores both perspectives, enforces the horizon and reports relative damage', async (t) => {
  const fixtures = await workerSnapshots(t);
  const start = performance.now();
  const { child, response } = openWorker(t, [], 102, fixtures);
  const sides = new Set();
  for (const char of top10) {
    const config = {
      maxFrames: 3600,
      gamma: 0.997,
      seed: char + 123,
      oppChars: [char],
      opponent: { type: 'defense-sparring' },
      snapshotPool: fixtures.paths.pressure,
      snapshotHorizon: 1,
    };
    child.stdin.write(resetPacket(config));
    const { body } = await response();
    if (char === top10[0])
      t.diagnostic(
        'cold worker to first snapshot response: ' + (performance.now() - start).toFixed(2) + ' ms',
      );
    const macro = body.subarray(824, 879).findIndex(Boolean);
    const delays = body[879 + macro];
    child.stdin.write(Buffer.from([2, macro, Math.log2(delays & -delays)]));
    const result = await response();
    const [episode] = result.episodes;
    assert.equal(episode.oppCharId, char);
    assert.equal(episode.frames, 1);
    assert.equal(episode.opponentType, 'defense-sparring');
    assert.equal(result.body.readUInt16LE(820), 1);
    const { side, replay, frame } = episode.snapshot;
    sides.add(side);
    const { packed, ...descriptor } = fixtures.bank.pressure.find(
      (row) => row.opponent === char && row.replay === replay && row.frame === frame,
    );
    const { state } = restoreSnapshot(Buffer.from(packed, 'base64'), descriptor, 5);
    const features = extractSelfFeaturesV2(state, side);
    features.forEach((value, i) => assert.equal(body.readFloatLE(i * 4), value));
    assert.equal(episode.dmgDealt, state.players[1 - side].hp - episode.p2Hp);
    assert.equal(episode.dmgTaken, state.players[side].hp - episode.p1Hp);
    assert.ok(Math.abs(episode.reward - (episode.dmgDealt - 1.2 * episode.dmgTaken) / 1000) < 1e-6);
  }
  assert.equal(sides.size, 2);
});

test('V3 worker samples all three audited decks across fresh resets', async (t) => {
  const { child, response } = openWorker(t);
  const sampled = new Set();
  for (let seed = 1; seed <= 32 && sampled.size < 3; seed++) {
    child.stdin.write(
      resetPacket({ seed, gamma: 1, maxFrames: 1, opponent: { type: 'lua', oppCharId: 0 } }),
    );
    await response();
    child.stdin.write(Buffer.from([2, 0, 0]));
    const {
      episodes: [episode],
    } = await response();
    const deck = episode.decks[0];
    assert.ok([203, 108, 101, 204, 202, 205].every((card) => deck.includes(card)));
    assert.ok(!deck.includes(102) && !deck.includes(103));
    sampled.add(JSON.stringify(deck));
  }
  assert.deepEqual(sampled, new Set(MAINSTREAM_YOUMU_DECKS.map((deck) => JSON.stringify(deck))));
});

test('combo resets pay on the limit hit once, finish its reaction, and drop on the first air or ground tech', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'youmu-combo-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const fixtures = await workerSnapshots(t);
  const { child, response } = openWorker(t, [], 102, fixtures);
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
    const replay = `match-0-${side}`;
    const key = {
      replay,
      set: replay,
      side,
      opponent: 0,
      frame: state.frame,
      round: state.currentRound,
      category: 'mid_guard',
    };
    const path = join(dir, id + '.json');
    await writeFile(
      path,
      JSON.stringify({
        format: poolFormat,
        counts: { 0: { [key.category]: 1 } },
        snapshots: [pack(key, state)],
      }),
    );
    const horizon = id ? 200 : 3;
    child.stdin.write(
      resetPacket({
        seed: 9,
        gamma: 1,
        maxFrames: 3600,
        comboPool: path,
        comboHorizon: horizon,
        limit100Bonus: 7,
        comboDropPenalty: 2,
        opponent: { type: 'lua' },
      }),
    );
    await response();
    let frames = 0,
      sum = 0,
      firstLimit = 0,
      episode;
    while (!episode && frames < horizon) {
      child.stdin.write(Buffer.from([2, 0, 0]));
      const result = await response();
      const reward = result.body.readFloatLE(816);
      sum += reward;
      const startingFrame = frames,
        startingHp = state.players[1 - side].hp;
      const dt = result.body.readUInt16LE(820);
      for (let i = 0; i < dt; i++) {
        state = advance(
          state,
          side ? alwaysTechWord(state, 0) : 0,
          side ? 0 : alwaysTechWord(state, 1),
          data,
          {},
        );
        frames++;
        if (!firstLimit && state.players[1 - side].realLimit >= 100) firstLimit = frames;
      }
      [episode] = result.episodes;
      const damage = startingHp - state.players[1 - side].hp;
      const bonus = firstLimit > startingFrame ? 7 : 0;
      assert.ok(
        Math.abs(reward - (damage / 1000 + bonus - (episode?.comboDropped ? 2 : 0))) < 1e-5,
      );
    }
    assert.equal(episode.opponentType, 'always-tech');
    assert.equal(episode.comboEpisode, true);
    assert.equal(episode.comboLimit100, id === 53);
    assert.equal(episode.comboDropped, id === 71 || id === 98);
    assert.equal(episode.frames, frames);
    assert.equal(episode.comboDamage, episode.dmgDealt);
    assert.equal(episode.comboMaxHits, Number(id === 53));
    assert.ok(Math.abs(sum - episode.reward) < 1e-5);
    assert.equal(episode.reward, episode.dmgDealt / 1000 + (id === 53 ? 7 : id ? -2 : 0));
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

function connection(args, threadCount, bodySize, signal, fixtures, telemetry = false) {
  const entry = threadCount
    ? '../../ml/rl-env-worker-pool.mjs'
    : '../../ml/rl-env-worker-macro.mjs';
  const child = spawn(
    process.execPath,
    [
      '--import',
      fixturePreload,
      fileURLToPath(new URL(entry, import.meta.url)),
      ...(threadCount ? [String(threadCount)] : []),
      ...args,
    ],
    {
      signal,
      env: { ...process.env, TH123_TEST_PARTITION: fixtures.dir },
      stdio: ['pipe', 'pipe', 'inherit'],
    },
  );
  const exit = once(child, 'exit');
  const chunks = child.stdout[Symbol.asyncIterator]();
  let buffered = Buffer.alloc(0);
  async function read(size) {
    while (buffered.length < size) {
      const next = await chunks.next();
      if (next.done) throw Error('Truncated macro response');
      buffered = Buffer.concat([buffered, next.value]);
    }
    const result = buffered.subarray(0, size);
    buffered = buffered.subarray(size);
    return result;
  }
  function send(id, packet) {
    if (!threadCount) return child.stdin.write(packet);
    const header = Buffer.alloc(8);
    header.writeUInt32LE(id, 0);
    header.writeUInt32LE(packet.length, 4);
    child.stdin.write(Buffer.concat([header, packet]));
  }
  return {
    send,
    async receive() {
      const trailerSize = telemetry ? 80 : 0;
      function decode(packet, id) {
        const total = packet.readDoubleLE(4);
        const trailer = packet.subarray(16 + bodySize, 16 + bodySize + trailerSize);
        if (telemetry) {
          const values = Array.from({ length: 10 }, (_, i) => trailer.readDoubleLE(i * 8));
          assert.ok(values.every((value) => Number.isFinite(value) && value >= 0));
          assert.ok(Math.abs(total - values.slice(0, 8).reduce((a, b) => a + b, 0)) < 1e-9);
          assert.ok(Number.isInteger(values[8]));
          if (total === 0) assert.ok(values.every((value) => value === 0));
        }
        return [
          id,
          Buffer.concat([
            packet.subarray(16, 16 + bodySize),
            packet.subarray(16 + bodySize + trailerSize),
          ]),
        ];
      }
      if (threadCount) {
        const header = await read(8);
        const packet = await read(header.readUInt32LE(4));
        assert.equal(packet.length, 16 + bodySize + trailerSize + packet.readUInt32LE(12));
        return decode(packet, header.readUInt32LE(0));
      }
      const header = await read(16);
      const payload = await read(bodySize + trailerSize + header.readUInt32LE(12));
      return decode(Buffer.concat([header, payload]), 0);
    },
    async close() {
      if (child.exitCode === null) {
        send(0xffff_ffff, threadCount ? Buffer.alloc(0) : Buffer.from([3]));
        child.stdin.end();
      }
      assert.deepEqual(await exit, [0, null]);
    },
  };
}

function reset(config) {
  const json = Buffer.from(
    JSON.stringify({ envIndices: [0], configs: [{ gamma: 0.997, maxFrames: 180, ...config }] }),
  );
  const header = Buffer.alloc(5);
  header[0] = 1;
  header.writeUInt32LE(json.length, 1);
  return Buffer.concat([header, json]);
}

const model = inferenceModelPath;
const neural = (oppCharId, name) => ({ type: 'neural', oppCharId, modelPath: model(name) });
for (const generic of [false, true]) {
  test(
    `macro threads match process episode bytes (${generic ? 'Sakuya' : 'Youmu'})`,
    { timeout: 120000 },
    async (t) => {
      const own = generic ? 77 : MACRO_V4_SELF_DIM,
        env = generic ? 91 : MACRO_V4_ENV_DIM;
      const masks = (own + env + 3) * 4 + 4;
      const bodySize = masks + 110 + (generic ? 0 : 4 * HAND_SLOTS);
      const args = [
        '1',
        String(env),
        '--chars',
        generic ? '2,5' : '2,5,6',
        ...(generic ? ['--p1-char', '2'] : []),
      ];
      const fixtures = await workerSnapshots(t);
      const pool = connection(
        [...args, '--pipeline-telemetry'],
        2,
        bodySize,
        t.signal,
        fixtures,
        true,
      );
      const processes = [
        connection(args, 0, bodySize, t.signal, fixtures),
        connection([...args, '--pipeline-telemetry'], 0, bodySize, t.signal, fixtures, true),
      ];
      const configs = generic
        ? [
            { seed: 9, oppChars: [5], opponent: neural(5, 'youmu_ppo_macro_v5_1_final') },
            {
              seed: 31,
              oppChars: [5],
              comboPool: fixtures.paths.rival,
              comboPoolSha256: fixtures.rivalSha,
            },
          ]
        : [
            { seed: 8, oppChars: [2], opponent: neural(2, 'sakuya_ppo_macro_v3_4_normal_final') },
            {
              seed: 26,
              oppChars: [6],
              specialistPool: fixtures.paths.specialist,
            },
          ];
      try {
        const frames = [0, 0];
        let packets = configs.map(reset);
        while (packets.some(Boolean)) {
          const active = packets.flatMap((packet, i) => (packet ? [i] : []));
          for (const id of active) {
            pool.send(id, packets[id]);
            processes[id].send(0, packets[id]);
          }
          const actual = new Map();
          for (const id of active) {
            const [workerId, body] = await pool.receive();
            assert.ok(active.includes(workerId) && !actual.has(workerId));
            actual.set(workerId, body);
          }
          for (const id of active) {
            const [, expected] = await processes[id].receive();
            assert.deepEqual(actual.get(id), expected, `worker ${id}, frame ${frames[id]}`);
            frames[id] += expected.readUInt16LE(masks - 4);
            if (expected.length > bodySize) {
              assert.equal(JSON.parse(expected.subarray(bodySize)).length, 1);
              packets[id] = null;
            } else {
              const macro = expected.subarray(masks, masks + 55).findIndex(Boolean);
              assert.ok(macro >= 0);
              const delay = [0, 1, 2, 3, 4, 5].find((i) => expected[masks + 55 + macro] & (1 << i));
              assert.notEqual(delay, undefined);
              packets[id] = Buffer.from([2, macro, delay]);
            }
          }
        }
        assert.ok(frames.every((frame) => frame > 0));
      } finally {
        await Promise.all([pool, ...processes].map((worker) => worker.close()));
      }
    },
  );
}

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
      local('../../ml/export-macro-dataset.mjs'),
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
  assert.equal(run.status, 0, run.error?.message ?? run.stderr);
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

test('V4 worker batches Generic V2 rivals, a V3 anchor, frame BC and Lua together', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mixed-policy-schemas-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  async function policyPath(kind, charId) {
    const path = join(dir, kind + '-' + charId + '.json');
    await writeFile(path, JSON.stringify(recurrentFixture({ kind, charId })));
    return path;
  }
  const rivals = [
    { type: 'neural', pool: 'anchor', modelPath: await policyPath('generic', 2), oppCharId: 2 },
    { type: 'neural', pool: 'anchor', modelPath: await policyPath('generic', 6), oppCharId: 6 },
    {
      type: 'neural',
      pool: 'anchor',
      modelPath: await policyPath('youmu', 5),
      oppCharId: 5,
    },
    { type: 'neural', pool: 'human-bc', modelPath: await policyPath('frame', 2), oppCharId: 2 },
    { type: 'lua', oppCharId: 5 },
  ];
  const size = rivals.length;
  const child = spawn(process.execPath, [worker, String(size), String(MACRO_V4_ENV_DIM)], {
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  child.stdin.on('error', (error) => {
    if (error.code !== 'EPIPE') throw error;
  });
  const exit = once(child, 'exit');
  t.after(async () => {
    if (child.exitCode === null) child.stdin.end(Buffer.from([3]));
    assert.equal((await exit)[0], 0);
  });
  const stream = child.stdout[Symbol.asyncIterator]();
  let pending = Buffer.alloc(0);
  async function read(length) {
    while (pending.length < length) {
      const chunk = await stream.next();
      assert.ok(!chunk.done, 'worker response ended early');
      pending = Buffer.concat([pending, chunk.value]);
    }
    const value = pending.subarray(0, length);
    pending = pending.subarray(length);
    return value;
  }
  const maskOffset = size * ((MACRO_V4_SELF_DIM + MACRO_V4_ENV_DIM + 3) * 4 + 4);
  const cardOffset = maskOffset + size * MACRO_COUNT * 2;
  async function response() {
    assert.equal((await read(4)).toString(), 'MCV4');
    const reportedBytes = (await read(12)).readUInt32LE(8);
    const body = await read(cardOffset + size * HAND_SLOTS * 2 * 2);
    for (let offset = cardOffset; offset < body.length; offset += 2) {
      assert.ok(body.readUInt16LE(offset) < CARD_EMBED_VOCAB);
    }
    const episodes = reportedBytes ? JSON.parse(await read(reportedBytes)) : [];
    return { body, episodes };
  }
  const horizon = 24;
  async function reset(envIndices) {
    const configs = envIndices.map((i) => ({
      opponent: { ...rivals[i], ...(i === 1 ? { oppCharId: undefined } : {}) },
      seed: 170 + i,
      maxFrames: horizon,
      gamma: 0.997,
    }));
    const payload = Buffer.from(JSON.stringify({ envIndices, configs }));
    const header = Buffer.alloc(5);
    header[0] = 1;
    header.writeUInt32LE(payload.length, 1);
    child.stdin.write(Buffer.concat([header, payload]));
    return response();
  }
  let { body } = await reset(rivals.map((_, i) => i));
  const completed = new Map();
  for (let turn = 0; turn < horizon && completed.size < size; turn++) {
    const step = Buffer.alloc(1 + size * 2);
    step[0] = 2;
    for (let i = 0; i < size; i++) {
      const row = i * MACRO_COUNT;
      const mask = body.subarray(maskOffset + row, maskOffset + row + MACRO_COUNT);
      const attack = mask.findIndex((legal, macro) => legal && macro >= 28 && macro <= 39);
      const macro = attack < 0 ? mask.findIndex(Boolean) : attack;
      assert.ok(macro >= 0);
      const delayMask = body[maskOffset + size * MACRO_COUNT + row + macro];
      assert.ok(delayMask);
      step[1 + i * 2] = macro;
      step[2 + i * 2] = Math.log2(delayMask & -delayMask);
    }
    child.stdin.write(step);
    const next = await response();
    for (const episode of next.episodes) completed.set(episode.envIndex, episode);
    ({ body } =
      next.episodes.length && completed.size < size
        ? await reset(next.episodes.map((e) => e.envIndex))
        : next);
  }
  assert.deepEqual(
    rivals.map((_, i) => completed.get(i)).map((e) => [e?.opponentType, e?.oppCharId, e?.frames]),
    rivals.map((r) => [r.type, r.oppCharId, horizon]),
  );
  assert.equal(completed.get(3).pool, 'human-bc');
});
