// 旧版 Module C 训练池构建入口。
// 从妖梦样本及对手反制分支生成分角色场景池。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { readFile, writeFile, rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { serialize } from 'node:v8';
import {
  advance,
  crush,
  fighting,
  loadMatchData,
  observer,
  walk,
} from './pressure/pressure-engine.mjs';
import { protectedReplayIndex, grpoFormat, sha256 } from './pressure/grpo-snapshot-pool.mjs';
import { pack } from './pressure/training-snapshot-pool.mjs';
import { probeCrush } from './probe-22b-crush.mjs';

const { parseReplayBinary } = await import('../ml/replay-io.mjs');
const { unpack } = await import('./combo/extract-combo-snapshots.mjs');
const { drillWitness } = await import('./tech-catch/extract-remilia-22b-snapshots.mjs');
const { remiliaCategories } = await import('../ml/specialist-drill.mjs');
const { hasCoverShot } = await import('../ml/myon.mjs');
const { loadModel, createAgent, makeRng } = await import('../ml/policy-runtime.mjs');
const { encodeReplay, playerMetadata, simulate } = await import('../ml/export-replay.mjs');
const { getMainstreamOpponentDeck } = await import('../ml/opponent-decks.mjs');
const { MAINSTREAM_YOUMU_DECKS, startYoumuDeckMatch } = await import('../ml/youmu-decks.mjs');
const { Eb: context, sa: setAction } = await import('../battle/game-rules.mjs');
const { createDefenseSparringAgent } = await import('../ml/defense-sparring.mjs');

const output = new URL('../output/analysis/', import.meta.url);
const model = (name) => new URL('../' + inferenceModelPath(name), import.meta.url);
const read = async (name) => JSON.parse(await readFile(new URL(name + '.json', output), 'utf8'));
const identity = (row) => `${row.replay}/${row.side}/${row.round}/${row.frame}`;
const youmuPolicy = 'youmu_ppo_macro_v4_3_final';
const guard = (id) => id >= 150 && id <= 166;

async function save(name, value) {
  const path = new URL(name + '.json', output),
    temporary = new URL(name + '.json.partial', output);
  await writeFile(temporary, JSON.stringify(value) + '\n');
  await rename(temporary, path);
}

async function youmu(index) {
  const [oldCombo, oldCrushAudit, oldRemilia, oldRemiliaAudit] = await Promise.all([
    read('combo-train-snapshots-v4-3-top10'),
    read('combo-train-snapshots-v4-3-top10-audit'),
    read('specialist-train-snapshots-v4-3-top10'),
    read('specialist-train-snapshots-v4-3-top10-audit'),
  ]);
  const oldRecords = new Map(oldCombo.snapshots.map((row) => [identity(row), row]));
  const candidates = oldCrushAudit.snapshots.filter(
    (row) =>
      row.starter === 560 &&
      index.eligible(index.rows.get(row.replay)) &&
      index.rows.get(row.replay).ratings[row.side] >= 2300,
  );
  const snapshots = [],
    proof = [],
    readDigests = new Map();
  let data, dataChar;
  for (const [opponent, opponentRows] of Map.groupBy(candidates, (row) => row.opponent)) {
    if (dataChar !== opponent) {
      data = await loadMatchData([5, opponent]);
      dataChar = opponent;
    }
    for (const [id, samples] of Map.groupBy(opponentRows, (row) => row.replay)) {
      const { payload, digest, row } = await index.read(id);
      readDigests.set(id, digest);
      const replay = parseReplayBinary(payload);
      assert.equal(replay.frameCount, row.verified.frameCount, id);
      const frames = new Map();
      for (const sample of samples) {
        assert.equal(digest, sample.sha256, id);
        const cached = unpack(oldRecords.get(identity(sample))).state;
        assert.ok(crush(cached.players[1 - sample.side].actionId), id);
        const list = frames.get(sample.frame) ?? [];
        list.push(sample);
        frames.set(sample.frame, list);
      }
      const obs = observer(data);
      walk(replay, data, obs, (state) => {
        for (const sample of frames.get(state.frame) ?? []) {
          const contact = obs.sides[sample.side].contacts.at(-1);
          assert.ok(
            contact?.f === state.frame &&
              contact.a === 560 &&
              crush(state.players[1 - sample.side].actionId),
            id,
          );
          const result = probeCrush(state, sample.side, data);
          proof.push({
            replay: id,
            side: sample.side,
            round: sample.round,
            frame: sample.frame,
            opponent,
            rating: row.ratings[sample.side],
            attackerAction: state.players[sample.side].actionId,
            ...result,
          });
          if (result.connected || result.direct2c || result.alternative?.damage >= 600) {
            const key = {
              targetChar: 5,
              opponent,
              set: row.set,
              replay: id,
              side: sample.side,
              frame: state.frame,
              round: state.currentRound,
              category: '22b_crush',
              sha256: digest,
            };
            snapshots.push(pack(key, state));
          }
        }
        if (state.frame >= Math.max(...frames.keys())) return false;
      });
    }
    console.log('22B', opponent, 'probed', proof.length, 'converted', snapshots.length);
  }
  const remiliaMeta = new Map(
    oldRemiliaAudit.snapshots
      .filter((row) => row.category === remiliaCategories[1])
      .map((row) => [identity(row), row]),
  );
  const simHashes = new Map(oldRemiliaAudit.simulations.map((row) => [row.seed, row.sha256]));
  const remiliaData = await loadMatchData([5, 6]),
    remiliaWitnesses = [];
  for (const row of oldRemilia.snapshots) {
    const meta = remiliaMeta.get(identity(row));
    if (!meta || row.category !== remiliaCategories[1]) continue;
    assert.equal(simHashes.get(row.seed), row.sha256);
    index.verify([row]);
    const { state } = unpack(row);
    const witness = drillWitness(state, row.category, remiliaData, ['66A', 'dash_jump_A']);
    if (!witness) continue;
    const { packed, seed, ...key } = row;
    snapshots.push(pack({ ...key, targetChar: 5, category: 'remilia_22b' }, state));
    remiliaWitnesses.push({
      replay: row.replay,
      frame: row.frame,
      cleanBlockFrame: meta.contact,
      ...witness,
    });
    if (remiliaWitnesses.length === 24) break;
  }
  const combo = [];
  const pool = oldCombo.snapshots.filter(
    (row) => row.category !== 'guard_crush_followup' && index.eligible(index.rows.get(row.replay)),
  );
  const used = new Set();
  for (const rows of Map.groupBy(pool, (s) => s.opponent).values()) {
    const categories = Map.groupBy(rows, (s) => s.category);
    for (const cell of categories.values())
      for (const old of cell.filter((s) => !used.has(s.replay)).slice(0, 2)) {
        used.add(old.replay);
        if (!readDigests.has(old.replay))
          readDigests.set(old.replay, (await index.read(old.replay)).digest);
        const { state } = unpack(old);
        const q = state.players[1 - old.side];
        assert.ok(q.actionId >= 50 && q.actionId <= 99, identity(old));
        const { packed, ...key } = old;
        combo.push({
          replay: old.replay,
          frame: old.frame,
          opponent: old.opponent,
          zone: old.category,
          x: q.positionX,
          y: q.positionY,
          cards: state.players[old.side].hand.cards.map((card) => card.id),
        });
        snapshots.push(
          pack(
            {
              ...key,
              targetChar: 5,
              category: 'combo_confirm',
              sha256: readDigests.get(old.replay),
            },
            state,
          ),
        );
      }
  }
  const overlap = index.verify(snapshots);
  const counts = summarize(snapshots);
  await save('grpo-snapshots-v4-4', { format: grpoFormat, snapshots });
  await save('grpo-snapshots-v4-4-audit', {
    counts,
    overlap,
    openedReplays: index.reads.size,
    proof,
    remiliaWitnesses,
    combo,
  });
  console.log('Youmu pool', counts, overlap);
}

function summarize(snapshots) {
  return Object.fromEntries(
    [...Map.groupBy(snapshots, (row) => row.category)].map(([key, rows]) => [key, rows.length]),
  );
}

function counterplay(initial, inputPairs, tag, data) {
  const char = initial.players[0].characterId;
  const initialHp = initial.players[0].hp,
    initialSpirit = initial.players[0].spirit;
  const charge = tag.startsWith('charged_');
  const targets = {
    air_gap: 415,
    charged_3a_covered: 304,
    charged_3a_uncovered: 304,
    '236b_gap': 510,
    '236c_gap': 511,
  };
  const action = targets[tag];
  const trials =
    tag === 'air_gap'
      ? ['sparring', 'airdash', 'airjab']
      : charge
        ? ['sparring', 'jab', 'jump']
        : ['sparring', 'dash', 'jab', 'jump'];
  for (const route of trials) {
    let state = initial,
      exit,
      hit,
      graze,
      reacted,
      chargeBlock,
      start,
      secondBlock;
    const words = [];
    const agent = createDefenseSparringAgent({
      side: 0,
      charId: char,
      data,
      rng: () => 0.1,
      profile: { accuracy: 1, mash: 0, escape: 0, graze: 1, airEscape: 1 },
    });
    for (let i = 0; i < 55 && initial.inputIndex + i < inputPairs.length; i++) {
      const p = state.players[0],
        q = state.players[1];
      const back =
        p.positionX === q.positionX
          ? p.direction === 1
            ? 4
            : 8
          : p.positionX < q.positionX
            ? 4
            : 8;
      const forward = back ^ 12;
      const ready =
        !guard(p.actionId) &&
        !p.hitstop &&
        (p.actionId < 50 || [202, 203, 214].includes(p.actionId));
      if (ready) start ??= i;
      const age = i - (start ?? i),
        jab = p.prevWord & 16 ? 0 : 16;
      let word = route === 'sparring' ? agent.word(state) : back;
      if (ready && route === 'jab') word = jab;
      if (ready && route === 'airjab') word = p.positionY > 0 ? jab : back;
      if (ready && route === 'airdash') word = p.positionY > 0 && age < 5 ? forward | 128 : jab;
      if (ready && route === 'dash') word = age < 10 ? forward | 128 : jab;
      if (ready && route === 'jump') word = age === 0 ? 2 : age < 4 ? forward | 129 : jab;
      if (tag === 'charged_3a_covered' && ['jab', 'jump'].includes(route) && q.actionId === 304)
        word = back | 2;
      words.push(word);
      let blocked = false,
        spiritDamage = 0;
      const next = advance(state, word, inputPairs[initial.inputIndex + i][1], data, {
        stats: {
          event(e) {
            agent.event(e);
            if (e.side === 0 && e.kind === 'hit' && e.actionId === action) hit ??= i + 1;
            if (
              e.side === 0 &&
              e.kind === 'projectileGrazed' &&
              q.actionId === action &&
              exit !== undefined
            )
              graze ??= i + 1;
            if (e.side === 0 && e.kind === 'blockedContact' && e.actionId === action)
              blocked = true;
            if (e.side === 0 && e.kind === 'projectileBlocked' && !charge) secondBlock ??= i + 1;
            if (e.side === 0 && e.kind === 'spiritBlocked') spiritDamage += e.amount;
          },
        },
      });
      if (guard(p.actionId) && !guard(next.players[0].actionId) && !blocked) exit ??= i + 1;
      if (!guard(initial.players[0].actionId)) exit ??= 0;
      if (
        q.actionId === 304 &&
        q.sequenceId === 1 &&
        blocked &&
        !spiritDamage &&
        next.players[0].actionId < 159
      )
        chargeBlock ??= i + 1;
      if (exit !== undefined && [202, 203, 214, 225, 226].includes(next.players[0].actionId))
        reacted ??= i + 1;
      state = next;
      const clean = state.players[0].hp === initialHp;
      if (
        clean &&
        (charge
          ? tag.endsWith('uncovered')
            ? hit
            : chargeBlock || hit
          : exit !== undefined &&
            (!secondBlock || exit < secondBlock) &&
            (hit || graze || (tag === 'air_gap' && reacted)))
      ) {
        return {
          route,
          guardExit: exit,
          hit,
          graze,
          airEscape: reacted,
          correctGuard: chargeBlock,
          damage: initial.players[1].hp - state.players[1].hp,
          spiritDelta: initialSpirit - state.players[0].spirit,
          words,
        };
      }
      if (!clean || state.matchState !== fighting) break;
    }
  }
  return null;
}

function controlledCounterplay(char, tag, seed, data, policy, decks) {
  const action = {
    air_gap: 415,
    charged_3a_covered: 304,
    charged_3a_uncovered: 304,
    '236b_gap': 510,
    '236c_gap': 511,
  }[tag];
  for (const distance of [58, 72, 85, 100, 118, 146, 180])
    for (const delay of [0, 3, 6, 9]) {
      let state = startYoumuDeckMatch(data, seed, {}, 5, decks, char);
      const [rival, youmu] = state.players;
      Object.assign(rival, { positionX: 500 + distance, direction: -1 });
      Object.assign(youmu, { positionX: 500, direction: 1 });
      const p2 = createAgent(policy, {
        side: 1,
        data,
        rng: makeRng(seed),
        temp: 0.6,
        btnTemp: 0.9,
      });
      const isCharge = action === 304,
        air = action === 415;
      if (action === 510 || action === 511) youmu.mem[1740] = 1;
      const words = [],
        start = state.inputIndex;
      let blockAt,
        anchor,
        blocked,
        launchedFromAirGuard = false;
      const stats = {
        event(e) {
          if (e.kind === 'blockedContact' && e.side === 0 && e.actionId === (air ? 307 : 303))
            blocked = true;
        },
      };
      for (let t = 0; t < 105; t++) {
        const before = state;
        let a = 10,
          b = 0;
        if (isCharge) {
          if (tag.endsWith('uncovered')) b = 26;
          else {
            if (t === 0) b = 66;
            if (t === 30 + delay && hasCoverShot(state, 1))
              setAction(context(state, data, {}), state.players[1], 0);
            if (t >= 30 + delay) b = 26;
          }
        } else if (air) {
          a = t === 0 ? 1 : 8;
          b = t === 0 ? 1 : t === 13 + delay ? 24 : blockAt === t - 1 ? 72 : 0;
        } else {
          const offset = t - (blockAt ?? Infinity) - 1 - delay;
          b = t === 0 ? 18 : ([2, 10, action === 510 ? 40 : 72][offset] ?? 0);
        }
        if (anchor && t - anchor.inputIndex + start > 10) b = p2.word(state, t);
        state = advance(state, a, b, data, { stats });
        words.push([a, b]);
        if (blocked && blockAt === undefined) {
          blockAt = t;
          launchedFromAirGuard ||= state.players[0].actionId === 158;
        }
        const q = state.players[1];
        if (
          !anchor &&
          q.actionId === action &&
          (isCharge
            ? q.sequenceId === 1 && hasCoverShot(state, 1) === tag.endsWith('_covered')
            : before.players[1].actionId !== action &&
              blockAt !== undefined &&
              (!air || launchedFromAirGuard))
        )
          anchor = state;
        if (anchor && state.frame - anchor.frame >= 55) break;
      }
      if (!anchor) continue;
      const witness = counterplay(
        anchor,
        {
          length: start + words.length,
          ...Object.fromEntries(words.map((word, i) => [start + i, word])),
        },
        tag,
        data,
      );
      if (witness)
        return {
          state: anchor,
          witness,
          sha256: sha256(serialize({ char, tag, seed, distance, delay, decks, anchor, words })),
        };
    }
  return null;
}

async function rival(index, char, limit) {
  const names = { 0: 'reimu', 2: 'sakuya', 6: 'remilia', 7: 'yuyuko', 13: 'iku' };
  const [p1, p2, data] = await Promise.all([
    loadModel(model(names[char] + '_bc_macro_v3')),
    loadModel(model(youmuPolicy)),
    loadMatchData([char, 5]),
  ]);
  const selected = [],
    witnesses = [],
    counts = {};
  for (let seed = 301; seed < 301 + limit; seed++) {
    const slot = (seed - 301) % 3;
    const decks = [getMainstreamOpponentDeck(char, slot), MAINSTREAM_YOUMU_DECKS[slot]];
    const replay = {
      player1: playerMetadata(decks[0], 0, char),
      player2: playerMetadata(decks[1], 1, 5),
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed: seed,
    };
    const candidates = [];
    let lastGuard, pendingCharge, blocked;
    const { inputPairs, finalFrame } = await simulate(
      {
        seed,
        mode: 'full-match',
        maxFrames: 3900,
        matchFrameLimit: 9000,
        temp: 0.7,
        btnTemp: 1,
        oppTemp: 0.6,
        oppBtnTemp: 0.9,
        onEvent(e) {
          if (e.side === 0 && e.kind === 'blockedContact') blocked = e.actionId;
        },
        onFrame(before, after) {
          const p = after.players[0],
            q = after.players[1],
            old = before.players[1];
          if (after.matchState !== fighting) {
            blocked = lastGuard = pendingCharge = undefined;
            return;
          }
          if (blocked >= 300 && blocked < 400 && guard(p.actionId))
            lastGuard = { action: blocked, frame: after.frame, air: p.actionId === 158 };
          blocked = undefined;
          if (q.actionId === 304 && old.actionId !== 304) pendingCharge = after;
          if (q.actionId === 304 && q.sequenceId === 1 && old.sequenceId !== 1 && pendingCharge) {
            const cover = hasCoverShot(after, 1) || hasCoverShot(pendingCharge, 1);
            candidates.push({
              state: cover ? after : pendingCharge,
              tag: cover ? 'charged_3a_covered' : 'charged_3a_uncovered',
            });
            pendingCharge = undefined;
          }
          if (q.actionId === old.actionId || !lastGuard || after.frame - lastGuard.frame > 45)
            return;
          if (
            q.actionId === 510 ||
            q.actionId === 511 ||
            (q.actionId === 415 && lastGuard.air && lastGuard.action === 307)
          ) {
            const tag =
              q.actionId === 415 ? 'air_gap' : q.actionId === 510 ? '236b_gap' : '236c_gap';
            candidates.push({ state: after, tag });
            lastGuard = undefined;
          }
        },
      },
      replay,
      data,
      p1,
      p2,
    );
    const source = `v4-3-counterplay-${char}-${seed}`;
    const digest = sha256(encodeReplay(replay, inputPairs, finalFrame));
    for (const { state, tag } of candidates) {
      if ((counts[tag] ?? 0) >= 2) continue;
      const witness = counterplay(state, inputPairs, tag, data);
      if (!witness) continue;
      const key = {
        targetChar: char,
        opponent: 5,
        set: source,
        replay: source,
        side: 0,
        frame: state.frame,
        round: state.currentRound,
        category: tag,
        sha256: digest,
      };
      index.verify([key]);
      selected.push(pack(key, state));
      witnesses.push({ ...key, ...witness });
      counts[tag] = (counts[tag] ?? 0) + 1;
    }
    console.log(
      'Rival',
      char,
      'seed',
      seed,
      'candidates',
      summarize(candidates.map((row) => ({ category: row.tag }))),
      'verified',
      counts,
    );
    if (Object.values(counts).filter((n) => n >= 2).length === 5) break;
  }
  await save(`rival-counterplay-snapshots-v3-char${char}`, {
    format: grpoFormat,
    opponentModel: '../../' + inferenceModelPath(youmuPolicy),
    snapshots: selected,
  });
  await save(`rival-counterplay-snapshots-v3-char${char}-audit`, {
    counts,
    witnesses,
    overlap: index.verify(selected),
  });
}

async function combineRivals(index) {
  const chars = [0, 2, 6, 7, 13];
  const parts = await Promise.all(
    chars.map((char) => read(`rival-counterplay-snapshots-v3-char${char}`)),
  );
  const audits = await Promise.all(
    chars.map((char) => read(`rival-counterplay-snapshots-v3-char${char}-audit`)),
  );
  const snapshots = parts.flatMap((pool) => pool.snapshots);
  assert.ok(parts.every((pool) => pool.snapshots.length));
  await save('rival-counterplay-snapshots-v3', {
    format: grpoFormat,
    opponentModel: parts[0].opponentModel,
    snapshots,
  });
  await save('rival-counterplay-snapshots-v3-audit', {
    counts: summarize(snapshots),
    overlap: index.verify(snapshots),
    modelSha256: sha256(await readFile(model(youmuPolicy))),
    byCharacter: Object.fromEntries(chars.map((char, i) => [char, audits[i].counts])),
    witnesses: audits.flatMap((audit) => audit.witnesses),
  });
}

async function fillRival(index, char) {
  const name = `rival-counterplay-snapshots-v3-char${char}`;
  const [pool, audit, data, policy] = await Promise.all([
    read(name),
    read(name + '-audit'),
    loadMatchData([char, 5]),
    loadModel(model(youmuPolicy)),
  ]);
  for (const [i, tag] of [
    'air_gap',
    'charged_3a_uncovered',
    'charged_3a_covered',
    '236c_gap',
    '236b_gap',
  ].entries()) {
    if (audit.counts[tag]) continue;
    const seed = 600 + char * 10 + i;
    const result = controlledCounterplay(char, tag, seed, data, policy, [
      getMainstreamOpponentDeck(char, 0),
      MAINSTREAM_YOUMU_DECKS[0],
    ]);
    console.log('Controlled rival', char, tag, result?.witness?.route ?? 'no witness');
    if (!result) continue;
    const replay = `v4-3-counterplay-${char}-${seed}`;
    const key = {
      targetChar: char,
      opponent: 5,
      set: replay,
      replay,
      side: 0,
      frame: result.state.frame,
      round: result.state.currentRound,
      category: tag,
      sha256: result.sha256,
    };
    pool.snapshots.push(pack(key, result.state));
    audit.witnesses.push({ ...key, setup: 'controlled', ...result.witness });
  }
  audit.counts = summarize(pool.snapshots);
  audit.overlap = index.verify(pool.snapshots);
  await save(name, pool);
  await save(name + '-audit', audit);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const index = await protectedReplayIndex();
  if (process.argv[2] === '--youmu' || !process.argv[2]) await youmu(index);
  if (process.argv[2] === '--rival')
    await rival(index, Number(process.argv[3]), Number(process.argv[4] ?? 12));
  if (process.argv[2] === '--fill-rival') await fillRival(index, Number(process.argv[3]));
  if (process.argv[2] === '--combine-rivals') await combineRivals(index);
}
