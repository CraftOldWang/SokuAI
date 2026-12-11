// 链路六 · 从人类对局证据和受控分支构造常规对手训练快照，记录每个类别的来源和验证结果。
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { fighting, guard, initialize, stepper } from './pressure-engine.mjs';
import { pack, restoreSnapshot, loadTrainingPool } from './training-snapshot-pool.mjs';
import {
  json,
  sha,
  loadFence,
  excluded,
  safeRead,
  names,
  out,
} from '../coach/replay-selection.mjs';
import { masterSources, saveMasterJson } from '../master-replay-pool.mjs';
// Install the engine observation hooks before modules that transitively load game rules.
const { dataFor } = await import('../forensic-v4-3.mjs');
const { parseReplayBinary } = await import('../../ml/export-dataset.mjs');

const evidence = join(out, 'human-playbooks-v3-3'),
  destination = join(out, 'v3-3-normal-rivals');
const groupFor = {
  big_recovery: 'punish',
  blocked_623c: 'punish',
  loop_escape: 'punish',
  post_2dd: 'post_escape',
  post_28: 'post_escape',
  post_6d: 'post_escape',
  initiative: 'initiative',
  hitconfirm: 'hitconfirm',
};
const trainingSet = (set) =>
  parseInt(sha('normal-rival-development/' + set).slice(0, 8), 16) % 5 !== 0;
const wordAt = (replay, state) => [
  replay.player1.inputWords[state.inputIndex] ?? 0,
  replay.player2.inputWords[state.inputIndex] ?? 0,
];
const stamp = (state) => [
  state.frame,
  state.inputIndex,
  state.matchState,
  state.currentRound,
  ...state.players.flatMap((p) => [
    p.characterId,
    p.actionId,
    p.sequenceId,
    p.poseId,
    p.currentFrame,
    p.positionX,
    p.positionY,
    p.hp,
    p.spirit,
    p.comboCount,
    p.realLimit,
  ]),
];
function envelope(char, source, state, tag, origin = 'human') {
  assert.equal(state.matchState, fighting);
  return {
    targetChar: char,
    opponent: state.players[1 - source.side].characterId,
    side: source.side,
    round: state.currentRound,
    frame: state.frame,
    category: groupFor[tag],
    tag,
    replay: source.id,
    sha256: source.sha256,
    set: source.set,
    origin,
  };
}
function restore(row) {
  const { packed, ...key } = row;
  return restoreSnapshot(Buffer.from(packed, 'base64'), key, row.targetChar).state;
}
function trial(state, replay, data, ticks, side) {
  const actions = [],
    hits = [],
    blocks = [];
  const step = stepper(state, data, {
    event(e) {
      if (e.kind === 'comboHit' && e.amount > 0)
        hits.push([state.frame + 1, e.side, e.actionId, e.amount]);
      if (e.kind === 'blockedContact') blocks.push([state.frame + 1, e.side, e.actionId]);
    },
  });
  const round = state.currentRound;
  // Keep only facts needed to match the prospective decision with the reference continuation.
  globalThis.pressureTap = {
    dispatch() {},
    spawn() {},
    sequence() {},
    block() {},
    action(ctx, p, id) {
      if (p.id === side) actions.push([state.frame + 1, id]);
    },
  };
  try {
    for (let i = 0; i < ticks && state.matchState === fighting && state.currentRound === round; i++)
      step(...wordAt(replay, state));
  } finally {
    globalThis.pressureTap = null;
  }
  return { actions, hits, blocks, end: stamp(state) };
}
function collectCandidates(main, primary, matchups, classicDP) {
  const sources = new Map([...primary, ...matchups].map((row) => [row.id, row]));
  const list = [];
  const add = (id, tag, frame, round, witness) => {
    const source = sources.get(id);
    if (trainingSet(source.set)) list.push({ source, tag, frame, round, witness });
  };
  for (const row of main) {
    const ex = row.examples;
    for (const x of ex.initiative ?? []) add(row.id, 'initiative', x.frame, x.round, x);
    for (const x of ex.hitconfirm ?? [])
      if (x.route.length > 1) add(row.id, 'hitconfirm', x.frame, x.round, x);
    for (const x of ex.recovery ?? [])
      if (x.hit && x.recoveryFrames >= 15) add(row.id, 'big_recovery', x.frame - 1, x.round, x);
    for (const x of ex.postEscape ?? []) {
      const tag = { HJ: 'post_28', BE: 'post_2dd', dash200: 'post_6d' }[x.kind];
      if (tag) add(row.id, tag, x.frame, x.round, x);
    }
  }
  for (const row of matchups) {
    for (const dp of row.dp.filter((d) => d.eligible))
      add(row.id, 'blocked_623c', dp.blocks.at(-1), dp.round, dp);
    for (const loop of row.loops) add(row.id, 'loop_escape', loop.cast, loop.round, loop);
    for (const e of row.escapes)
      if (e.firstAttack) {
        const tag = { '2dd': 'post_2dd', 28: 'post_28', '6D': 'post_6d' }[e.kind];
        add(row.id, tag, e.frame, e.round, {
          ...e,
          attack: e.firstAttack.id,
          attackFrame: e.firstAttack.frame,
        });
      }
  }
  if (classicDP)
    for (const e of classicDP.events)
      if (e.blocks.length && e.returnHits.length)
        add(classicDP.id, 'blocked_623c', e.blocks.at(-1), e.round, e);
  // Mix opponents before taking another example from the same set. Keep extra candidates
  // for state verification: some Round 1A BE/HJ entries used another direction or D+up.
  const byId = Object.groupBy(list, (r) => r.tag);
  const all = [];
  for (const [tag, rows] of Object.entries(byId)) {
    const groups = Map.groupBy(rows, (r) => r.source.opponent ?? 5);
    for (const group of groups.values())
      group.sort(
        (a, b) =>
          Number(!!b.witness.returnHit) - Number(!!a.witness.returnHit) ||
          sha(a.source.id + '/' + a.frame).localeCompare(sha(b.source.id + '/' + b.frame)),
      );
    const seen = new Set(),
      picked = new Set();
    let repeat = 0;
    while (repeat++ < 3) {
      for (const group of groups.values()) {
        for (const r of group) {
          if (seen.has(r.source.set) || picked.has(r)) continue;
          all.push(r);
          picked.add(r);
          seen.add(r.source.set);
          break;
        }
      }
      seen.clear();
    }
    if (tag === 'blocked_623c' || tag === 'loop_escape')
      all.push(...rows.filter((r) => !picked.has(r)));
  }
  return all;
}

function confirmedAtAnchor(c, state, history, events, side) {
  const p = state.players[side],
    q = state.players[1 - side],
    w = c.witness;
  switch (c.tag) {
    case 'initiative':
      return p.hp > 0 && q.hp > 0;
    case 'hitconfirm':
      return events.hits.some((h) => h[1] === side) && q.hp > 0 && p.comboCount > 0;
    case 'big_recovery':
      return q.actionId === w.opponentAction;
    case 'blocked_623c':
      return (
        q.characterId === 5 &&
        q.actionId === 521 &&
        events.blocks.some((b) => b[1] === side && b[2] === 521)
      );
    case 'loop_escape':
      return q.characterId === 5 && q.actionId === 560;
    case 'post_2dd':
      return (
        p.actionId === 220 &&
        events.border.includes(side) &&
        p.inputData.keyInput.horizontalAxis === 0
      );
    case 'post_28':
      return (
        p.actionId >= 208 &&
        p.actionId <= 212 &&
        !!(history.at(-1) & 1) &&
        !(history.at(-1) & 128) &&
        history.slice(-13, -1).some((w) => w & 2)
      );
    case 'post_6d':
      return (
        p.actionId === 200 &&
        !!(history.at(-1) & 128) &&
        !!(history.at(-1) & (p.direction === 1 ? 8 : 4))
      );
  }
}
function continuationOK(c, t, side) {
  if (c.tag === 'initiative')
    return t.actions.some(
      ([frame, id]) => frame === c.witness.attackFrame && id === c.witness.move,
    );
  if (c.tag.startsWith('post_'))
    return t.actions.some(
      ([frame, id]) => frame === c.witness.attackFrame && id === c.witness.attack,
    );
  if (c.tag === 'big_recovery') return t.hits.some((h) => h[1] === side);
  if (c.tag === 'hitconfirm') return t.hits.some((h) => h[1] === side);
  return true;
}
// Produce missing rare matchups with legal inputs from the opening state of a fenced Youmu replay.
// The actual source replay and branch-input prefix are independently auditable.
export function controlled(source, seedState, data, char, tag) {
  const state = structuredClone(seedState),
    side = source.side,
    other = 1 - side;
  const q = state.players[other],
    p = state.players[side],
    tape = [],
    receipts = [];
  let stage = 0,
    tick = 0,
    from = 0,
    blocks = [],
    cast = false,
    release = false,
    receivedHit = false;
  const step = stepper(state, data, {
    event(e) {
      if (e.kind === 'blockedContact' && e.side === side)
        blocks.push({ frame: state.frame + 1, id: e.actionId });
      if (e.kind === 'comboHit' && e.side === other && e.amount > 0) receivedHit = true;
    },
  });
  globalThis.pressureTap = {
    spawn() {},
    dispatch() {},
    sequence(n, obj, id) {
      if (obj.owner === other && obj.actionId === 899 && id === 8) release = true;
    },
    block() {},
    action(n, a, id) {
      if (a.id === other && id >= 300 && id < 690) receipts.push([state.frame + 1, id]);
    },
  };
  let record, at;
  try {
    for (; tick < 800 && state.matchState === fighting; tick++) {
      const forward = q.direction === 1 ? 8 : 4,
        back = p.direction === 1 ? 4 : 8;
      const dx = Math.abs(p.positionX - q.positionX);
      let attacker = 0,
        defender = back;
      if (stage === 0) {
        attacker = forward;
        if (
          dx < 50 &&
          Math.min(p.positionX - 40, 1240 - p.positionX) < 5 &&
          q.actionId <= 5 &&
          p.actionId <= 5
        ) {
          stage = 1;
          from = tick;
        }
      } else if (tag === 'blocked_623c') {
        attacker = [forward, 2, forward | 2 | 64][tick - from - 1] ?? 0;
      } else if (stage === 1) {
        defender = back | 2;
        attacker = tick === from + 1 ? 18 : 2;
      } else if (stage === 2) {
        defender = back;
        attacker = q.actionId <= 5 ? 16 : 0;
      } else if (stage === 3) {
        attacker = [2, 0, 34, 0][(tick - from - 1) % 4];
        defender = back | 2;
      }
      const words = side === 0 ? [defender, attacker] : [attacker, defender];
      tape.push(words);
      step(...words);
      if (tag === 'blocked_623c' && blocks.at(-1)?.id === 521 && q.actionId === 521) {
        // Choose landing commitment following the final blocked hit.
        // 623C 被防后取落地阶段，练习从可反击的位置开始。
        if (q.sequenceId >= 2 && !receivedHit) {
          if (!record) {
            at = tape.length;
            record = pack(
              { ...envelope(char, source, state, tag, 'controlled'), baseFrame: seedState.frame },
              state,
            );
          }
          if (q.actionId === 521 && q.sequenceId === 3) {
            cast = true;
            break;
          }
        }
      } else if (tag === 'loop_escape') {
        if (stage === 1 && [303, 311].includes(blocks.at(-1)?.id)) {
          stage = 2;
          from = tick;
        } else if (stage === 2 && [300, 301].includes(blocks.at(-1)?.id)) {
          stage = 3;
          from = tick;
        } else if (stage === 3 && q.actionId === 560 && !record) {
          record = pack(
            { ...envelope(char, source, state, tag, 'controlled'), baseFrame: seedState.frame },
            state,
          );
          at = tape.length;
        }
        if (record && release) {
          cast = true;
          break;
        }
      }
    }
  } finally {
    globalThis.pressureTap = null;
  }
  if (tag === 'loop_escape' && cast) {
    const ids = receipts.map(([, id]) => id);
    cast =
      ids.length === 3 &&
      [303, 311].includes(ids[0]) &&
      [300, 301].includes(ids[1]) &&
      ids[2] === 560 &&
      receipts[1][0] - receipts[0][0] <= 45 &&
      receipts[2][0] - receipts[1][0] <= 45;
  }
  if (!cast || !record) {
    if (process.env.NORMAL_BANK_DEBUG)
      console.log(
        tag,
        'stage',
        stage,
        'elapsed',
        tick,
        'positions',
        p.positionX,
        q.positionX,
        'actions',
        p.actionId,
        q.actionId,
        blocks.slice(-4),
        receipts.slice(-6),
      );
    return null;
  }
  const branch = structuredClone(seedState),
    replay = stepper(branch, data, { event() {} });
  for (const words of tape.slice(0, at)) replay(...words);
  assert.deepEqual(
    stamp(restore(record)),
    stamp(branch),
    'Controlled restore differs from replayed input prefix',
  );
  return {
    record,
    witness: {
      sourceFrame: seedState.frame,
      verifiedFrame: record.frame,
      blocks,
      attacks: receipts,
      myon22bAccepted: release,
      prefixLength: at,
      branchInputs: tape,
    },
  };
}
export async function build(char) {
  const name = names[char].toLowerCase(),
    fence = await loadFence(),
    pool = await masterSources(char, fence);
  const origin = new Map(
    [...pool.modern, ...pool.classic]
      .filter((row) => !excluded(row, fence))
      .map((r) => [resolve(r.file), r]),
  );
  const primary = await json(join(evidence, 'sources-' + name + '.json')),
    matchups = await json(join(evidence, 'youmu-human-' + name + '.json'));
  const main = (await readFile(join(evidence, 'human-' + name + '.jsonl'), 'utf8'))
    .trim()
    .split('\n')
    .map((s) => JSON.parse(s));
  const candidates = collectCandidates(
    main,
    primary,
    matchups,
    char === 0 ? await json(join(evidence, 'reimu-classic-623C.json')) : null,
  );
  const work = Map.groupBy(candidates, (r) => r.source.id),
    snapshots = [],
    witnesses = [],
    sources = new Map(),
    counts = {},
    seen = new Set();
  let rejected = 0;
  function accept(record, witness) {
    const key = [
      record.sha256,
      record.side,
      record.round,
      record.frame,
      record.tag,
      record.origin,
    ].join('/');
    if (seen.has(key)) return;
    seen.add(key);
    snapshots.push(record);
    witnesses.push({
      index: snapshots.length - 1,
      tag: record.tag,
      replay: record.replay,
      frame: record.frame,
      ...witness,
    });
    counts[record.tag] = (counts[record.tag] ?? 0) + 1;
  }
  const branches = [],
    additionalBorder = [];
  for (const [id, rows] of work) {
    const src = rows[0].source,
      base = origin.get(resolve(src.file));
    assert.ok(
      base?.verified?.ok &&
        !excluded({ ...base, sha256: src.sha256 }, fence) &&
        trainingSet(src.set),
    );
    assert.equal(String(base.set), String(src.set));
    assert.equal(base.id, id);
    assert.equal(base.characters[src.side], char);
    if (base.source !== 'classic') assert.ok(base.ratings[src.side] >= 2300);
    const read = await safeRead(base, fence);
    assert.equal(read.digest, src.sha256);
    const rep = parseReplayBinary(read.bytes);
    assert.equal(rep.frameCount, base.verified.frameCount);
    assert.deepEqual([rep.player1.character.id, rep.player2.character.id], base.characters);
    const data = await dataFor(base.characters),
      state = initialize(rep, data, {});
    const source = {
      id,
      file: base.file,
      set: base.set,
      sha256: read.digest,
      side: src.side,
      source: base.source,
      rating: base.ratings?.[src.side] ?? null,
    };
    const byFrame = Map.groupBy(rows, (x) => x.frame),
      history = [];
    let events, branchSeed;
    const step = stepper(state, data, {
      event(e) {
        if (e.kind === 'comboHit' && e.amount > 0)
          events.hits.push([state.frame + 1, e.side, e.actionId, e.amount]);
        if (e.kind === 'blockedContact') events.blocks.push([state.frame + 1, e.side, e.actionId]);
        if (e.kind === 'borderEscape') events.border.push(e.side);
      },
    });
    while (state.inputIndex < rep.frameCount && state.matchState !== 5) {
      if (
        !branchSeed &&
        base.characters.includes(5) &&
        branches.length < 3 &&
        state.matchState === fighting
      ) {
        branchSeed = structuredClone(state);
        branches.push({ source, state: branchSeed });
      }
      events = { hits: [], blocks: [], border: [] };
      const words = wordAt(rep, state);
      history.push(words[src.side]);
      if (history.length > 14) history.shift();
      step(...words);
      if (state.matchState !== fighting || state.players.some((p) => p.hp <= 0)) continue;
      // The 1A report retained at most three clips per replay. Inspect additional
      // straight-down BE receipts from those same approved games when the capped
      // candidate list misses a character's follow-up in the training fold.
      const learner = state.players[src.side];
      if (
        additionalBorder.length < 5 &&
        events.border.includes(src.side) &&
        learner.actionId === 220 &&
        learner.inputData.keyInput.horizontalAxis === 0
      ) {
        const rec = pack(envelope(char, source, state, 'post_2dd'), state);
        const continuation = trial(restore(rec), rep, data, 75, src.side);
        const next = continuation.actions.find(([, id]) => id >= 300 && id < 690);
        if (
          next &&
          !continuation.hits.some(([f, s]) => s !== src.side && f <= next[0]) &&
          !continuation.blocks.some(([f, s]) => s === src.side && f <= next[0])
        ) {
          assert.deepEqual(continuation, trial(structuredClone(state), rep, data, 75, src.side));
          additionalBorder.push({
            record: rec,
            witness: {
              inputIndex: state.inputIndex,
              reference: {
                kind: '2dd',
                attackFrame: next[0],
                attack: next[1],
                frame: state.frame,
                round: state.currentRound,
              },
              continuation,
            },
          });
        }
      }
      for (const c of byFrame.get(state.frame) ?? []) {
        if (
          state.currentRound !== c.round ||
          !confirmedAtAnchor(c, state, history, events, src.side)
        ) {
          rejected++;
          continue;
        }
        const row = pack(envelope(char, source, state, c.tag), state);
        const duration =
          c.tag === 'big_recovery'
            ? Math.min(180, c.witness.recoveryFrames + 3)
            : c.tag === 'hitconfirm'
              ? 100
              : c.tag === 'initiative'
                ? 3
                : c.tag.startsWith('post_')
                  ? 48
                  : 12;
        const actual = trial(restore(row), rep, data, duration, src.side);
        if (!continuationOK(c, actual, src.side)) {
          rejected++;
          continue;
        }
        const independent = trial(structuredClone(state), rep, data, duration, src.side);
        assert.deepEqual(actual, independent, 'Post-restore reference replay diverged');
        accept(row, { inputIndex: state.inputIndex, reference: c.witness, continuation: actual });
      }
    }
    const score = state.players.map((p) => p.score);
    assert.equal(Math.max(...score), 2);
    assert.deepEqual(score, main.find((r) => r.id === id)?.score ?? src.score);
    sources.set(id, { ...source, score });
  }
  if (!counts.post_2dd) for (const { record, witness } of additionalBorder) accept(record, witness);
  for (const tag of ['loop_escape', 'blocked_623c']) {
    for (const b of branches) {
      if ((counts[tag] ?? 0) >= 3) break;
      const data = await dataFor([char, 5]);
      const result = controlled(b.source, b.state, data, char, tag);
      if (result) accept(result.record, result.witness);
    }
  }
  for (const tag of Object.keys(groupFor))
    assert.ok(counts[tag], name + ' bank lacks verified ' + tag + ' ' + JSON.stringify(counts));
  const file = join(destination, 'snapshots-' + name + '.json');
  await mkdir(destination, { recursive: true });
  await saveMasterJson(file, { format: 'normal-rival/v1', targetChar: char, snapshots });
  const digest = sha(await readFile(file)),
    loaded = await loadTrainingPool(file, { normal: true, verifiedSha256: digest });
  for (const [index, row] of snapshots.entries())
    assert.equal(loaded.at(index).state.frame, row.frame);
  await saveMasterJson(
    join(destination, 'snapshots-' + name + '-audit.json'),
    {
      format: 'normal-rival-audit/v1',
      targetChar: char,
      poolSha256: digest,
      counts,
      rejected,
      heldOutOverlap: 0,
      split: 'SHA256(normal-rival-development/+set) mod 5 != 0; one development fold reserved',
      sources: [...sources.values()].filter((s) => snapshots.some((r) => r.replay === s.id)),
      witnesses,
    },
    2,
  );
  console.log(name, snapshots.length, digest, counts);
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await build(Number(process.argv[2]));
