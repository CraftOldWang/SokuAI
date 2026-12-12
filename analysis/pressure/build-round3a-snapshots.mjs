// 链路六 · 从开发对局和经核验的人类录像池构建 Round 3A 对手练习，按角色保存快照和来源审计。
import { inferenceModelPath } from '../../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, readdir, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fighting, guard, initialize, stepper, loadMatchData } from './pressure-engine.mjs';
import { loadTrainingPool, pack, restoreSnapshot } from './training-snapshot-pool.mjs';
import { proveEscape, provePunish } from './round3a-branches.mjs';
import { controlledCharge } from './round3a-charged.mjs';
const { controlled } = await import('./build-normal-rival-snapshots.mjs');
const { parseReplayBinary } = await import('../../ml/replay-io.mjs');
const { playerMetadata } = await import('../../ml/export-replay.mjs');
const { hasCoverShot } = await import('../../ml/myon.mjs');
const { verifySnapshotDecks } = await import('../../ml/youmu-decks.mjs');
const { getModernOpponentDeck } = await import('../../ml/opponent-decks.mjs');
const root = 'output/analysis/v3-4-normal-rivals',
  prior = 'output/analysis/v3-3-normal-rivals';
const chars = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const name = process.argv[2],
  char = chars[name],
  data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i));
const digest = (b) => createHash('sha256').update(b).digest('hex');
const read = async (f) => JSON.parse(await readFile(f, 'utf8'));
const save = async (f, x) => {
  await writeFile(f + '.partial', JSON.stringify(x) + '\n');
  await rename(f + '.partial', f);
};
const restore = ({ packed, ...key }) =>
  restoreSnapshot(Buffer.from(packed, 'base64'), key, char).state;
const rows = [],
  witnesses = [],
  sources = [],
  counts = {},
  rejections = {};
const add = (key, state, receipt) => {
  const record = pack(key, state),
    copy = restore(record);
  if (key.tag === 'blocked_623c')
    assert(
      copy.players[key.side].actionId <= 9 && !copy.players[key.side].hitstop,
      'Expected immediately free defender at 623C guard exit',
    );
  verifySnapshotDecks(data, copy, key.modernSnapshotDecks);
  rows.push(record);
  counts[key.tag] = (counts[key.tag] ?? 0) + 1;
  witnesses.push({
    index: rows.length - 1,
    replay: key.replay,
    tag: key.tag,
    frame: key.frame,
    receipt,
  });
};
const groups = {
  blocked_623c: 'punish',
  post_2dd: 'post_escape',
  post_28: 'post_escape',
  fake_gap_28: 'post_escape',
  uncovered_6a: 'post_escape',
  uncovered_3a: 'post_escape',
  hitconfirm: 'hitconfirm',
  initiative: 'initiative',
};
const modern = async (decks) =>
  decks.every((d, s) =>
    [0, 1, 2].some(
      (i) => JSON.stringify(getModernOpponentDeck([5, char][s], i)) === JSON.stringify(d),
    ),
  );
function confirm(seed, otherWords) {
  const s = structuredClone(seed),
    p = s.players[1];
  let event = null,
    stopped = false;
  const advance = stepper(s, data, {
    event(e) {
      if (
        (e.kind === 'comboReset' && e.side === 1) ||
        (e.kind === 'comboHit' && e.side === 0 && e.amount > 0)
      )
        stopped = true;
      if (!stopped && e.kind === 'comboHit' && e.side === 1 && e.amount > 0)
        event = { frame: s.frame + 1, id: e.actionId, damage: e.amount, hits: e.hits };
    },
  });
  for (
    let t = 0;
    t < 100 && !event && !stopped && s.matchState === fighting && p.comboCount > 0;
    t++
  )
    advance(...otherWords(s));
  return event;
}
async function harvest(file) {
  const bytes = await readFile(join(root, 'mining-tapes', file)),
    t = JSON.parse(bytes),
    k = t.key;
  assert.deepEqual(k.chars, [5, char]);
  assert(await modern(k.decks));
  assert.equal(t.stop, 'match-complete');
  assert(k.seed > 3000000);
  const sourceYoumu = file.startsWith('v51-') ? 'u420' : 'u200';
  const expected = 'youmu_ppo_macro_' + (sourceYoumu === 'u420' ? 'v5_1' : 'v5_2') + '_final';
  assert.deepEqual(k.paths.map(inferenceModelPath), [
    inferenceModelPath(expected),
    inferenceModelPath(name + '_ppo_macro_v3_3_normal_final'),
  ]);
  const input = Buffer.from(t.input, 'base64'),
    sha256 = digest(bytes);
  const word = (s, i) =>
    s.inputIndex * 4 + 3 < input.length ? input.readUInt16LE(s.inputIndex * 4 + 2 * i) : 0;
  const words = (s) => [word(s, 0), word(s, 1)],
    opp = (s) => word(s, 0),
    rep = {
      player1: playerMetadata(k.decks[0], 0, 5),
      player2: playerMetadata(k.decks[1], 1, char),
      stageId: 14,
      musicId: 43,
      postPlayer: 1,
      randomSeed: k.seed,
    };
  const state = initialize(rep, data, {}),
    [q, p] = state.players;
  const base = {
    targetChar: char,
    opponent: 5,
    side: 1,
    replay: file,
    set: 'dev-rollout-' + k.seed,
    sha256,
    origin: 'rollout',
    sourceYoumu,
    modernSnapshotDecks: k.decks,
  };
  const key = (s, tag) => ({
    ...base,
    round: s.currentRound,
    frame: s.frame,
    category: groups[tag],
    tag,
  });
  const cnt = {},
    last = {};
  let count = 0,
    opening = null,
    dp = null,
    block,
    hit,
    damage,
    dpHit,
    lastBlock = -Infinity,
    gap = null,
    chargeCovered = false,
    tried2dd = false;
  const keep = (s, tag, w, limit = 2) => {
    if ((cnt[tag] ?? 0) >= limit) return;
    add(key(s, tag), s, w);
    cnt[tag] = (cnt[tag] ?? 0) + 1;
    count++;
  };
  function closeDP(next) {
    if (dp?.anchor && !dp.combo && !dp.hitBefore && ![602, 605].includes(next)) {
      const proof = provePunish(dp.anchor, data, 1, opp);
      if (proof) {
        add(
          {
            ...key(dp.anchor, 'blocked_623c'),
            origin: dp.releaseInput ? 'neutral-release-rollout' : 'rollout',
          },
          dp.anchor,
          {
            start: dp.start,
            lastBlock: dp.block,
            guardExit: dp.anchor.frame,
            next,
            releaseInput: dp.releaseInput,
            originalPunish: dpHit,
            branch: proof,
          },
        );
        cnt.blocked_623c = (cnt.blocked_623c ?? 0) + 1;
        count++;
      } else rejections.unreachableNaturalDP = (rejections.unreachableNaturalDP ?? 0) + 1;
    }
    dp = null;
  }
  const advance = stepper(state, data, {
    event(e) {
      if (e.kind === 'blockedContact' && e.side === 1) {
        block = e.actionId;
        lastBlock = state.frame + 1;
        tried2dd = false;
        if (e.actionId === 521 && dp) {
          dp.block = lastBlock;
          dp.anchor = null;
        }
      }
      if (e.kind === 'comboHit' && e.amount > 0) {
        damage = true;
        if (e.side === 1)
          hit = { frame: state.frame + 1, id: e.actionId, damage: e.amount, hits: e.hits };
        else if (dp && !dp.block) dp.hitBefore = true;
      }
      if (e.kind === 'hit' && e.side === 1 && e.actionId === 521) dpHit = true;
    },
  });
  while (state.frame < t.finalFrame) {
    block = null;
    hit = null;
    damage = false;
    const oldGuard = guard(p.actionId),
      oldQ = q.actionId,
      prevCombo = q.comboCount > 0 && p.actionId >= 50 && p.actionId < 150;
    const preCover = [302, 304].includes(q.actionId) ? false : hasCoverShot(state, 0);
    if (state.matchState === fighting && !opening) opening = structuredClone(state);
    const preExit = dp?.block && oldGuard && !p.hitstop ? structuredClone(state) : null;
    const pair = words(state);
    advance(...pair);
    if (state.matchState !== fighting) {
      dp = null;
      gap = null;
      continue;
    }
    if (q.actionId === 521 && oldQ !== 521) {
      dp = { start: state.frame, combo: prevCombo, hitBefore: false };
      dpHit = false;
    }
    if (dp && q.actionId !== 521) closeDP(q.actionId);
    if (dp?.block && oldGuard && !guard(p.actionId) && q.actionId === 521 && !dp.anchor) {
      if (p.actionId <= 9 && !p.hitstop) {
        dp.anchor = structuredClone(state);
        dp.releaseInput = null;
      } else if (preExit) {
        const neutral = stepper(preExit, data, { event() {} });
        neutral(pair[0], 0);
        if (
          preExit.players[1].actionId <= 9 &&
          !preExit.players[1].hitstop &&
          preExit.players[0].actionId === 521
        ) {
          dp.anchor = preExit;
          dp.releaseInput = { original: pair, applied: [pair[0], 0], originalAction: p.actionId };
        }
      }
    }
    if (
      hit &&
      p.comboCount > 0 &&
      p.comboCount === hit.hits &&
      q.hp > 0 &&
      (cnt.hitconfirm ?? 0) < 3
    ) {
      const continuation = confirm(state, words);
      // 命中确认样本还需从该帧试出后续命中，当前连段计数只用于初筛。
      if (continuation) keep(state, 'hitconfirm', { starter: hit, continuation }, 3);
    }
    if (
      state.frame - lastBlock < 45 &&
      guard(p.actionId) &&
      !p.hitstop &&
      !tried2dd &&
      (cnt.post_2dd ?? 0) < 2
    ) {
      tried2dd = true;
      const proof = proveEscape(state, data, 1, '2dd', opp);
      if (proof) keep(state, 'post_2dd', { lastBlock, branch: proof });
    }
    if (
      oldGuard &&
      !guard(p.actionId) &&
      state.frame - lastBlock <= 90 &&
      [0, 1, 2, 3, 4, 5].includes(p.actionId)
    ) {
      if ((cnt.post_28 ?? 0) < 2 || (cnt.fake_gap_28 ?? 0) < 2) {
        const proof = proveEscape(state, data, 1, '28', opp);
        if (proof) {
          if ((cnt.post_28 ?? 0) < 2) keep(state, 'post_28', { lastBlock, branch: proof });
          gap = { s: structuredClone(state), lastBlock, proof };
        }
      }
    }
    if (damage) gap = null;
    if (gap && (block !== null || state.frame - gap.s.frame > 90)) {
      if (block !== null && state.frame - gap.s.frame >= 15 && state.frame - gap.s.frame <= 90)
        keep(gap.s, 'fake_gap_28', {
          lastBlock: gap.lastBlock,
          nextBlock: state.frame,
          gap: state.frame - gap.s.frame,
          branch: gap.proof,
        });
      gap = null;
    }
    if (q.actionId !== oldQ && [302, 304].includes(q.actionId))
      chargeCovered = preCover || hasCoverShot(state, 0);
    if (
      [302, 304].includes(q.actionId) &&
      q.sequenceId === 1 &&
      !chargeCovered &&
      !hasCoverShot(state, 0) &&
      state.frame - lastBlock < 100 &&
      Math.abs(p.positionX - q.positionX) < 350
    ) {
      const tag = q.actionId === 302 ? 'uncovered_6a' : 'uncovered_3a';
      if (!(cnt[tag] ?? 0) && state.frame - (last[tag] ?? -Infinity) >= 16) {
        last[tag] = state.frame;
        const proof = proveEscape(state, data, 1, guard(p.actionId) ? '2dd' : '28', opp);
        if (proof)
          keep(
            state,
            tag,
            { charged: q.actionId, sequence: q.sequenceId, lastBlock, branch: proof },
            1,
          );
      }
    }
  }
  assert.deepEqual(
    state.players.map((p) => p.score),
    t.score,
  );
  sources.push({
    file,
    sha256,
    seed: k.seed,
    sourceYoumu,
    hashes: k.hashes,
    score: t.score,
    finalFrame: state.frame,
    counts: cnt,
  });
  // Rare blocked DP opportunities also receive a legal input branch from this exact development fight.
  // Finish ordinary blockstun and retain only an actionable, multihit-verified state.
  if ((counts.blocked_623c ?? 0) < 4 && opening) {
    const c = controlled(
      { id: file, side: 1, set: base.set, sha256 },
      opening,
      data,
      char,
      'blocked_623c',
    );
    if (c) {
      // The older controlled record is anchored in landing sequence 2. The last
      // blockstun often ends in sequence 1, before that record even exists.
      const s = structuredClone(opening),
        [foe, me] = s.players,
        inputs = [];
      let lastContact = null,
        exit = null,
        split = 0,
        uncancelledNext = null,
        cast = null,
        hitBefore = false;
      const step = stepper(s, data, {
        event(e) {
          if (e.kind === 'blockedContact' && e.side === 1 && e.actionId === 521) {
            lastContact = s.frame + 1;
            exit = null;
          }
          if (e.kind === 'comboHit' && e.side === 0 && e.amount > 0 && lastContact === null)
            hitBefore = true;
        },
      });
      for (let i = 0; i < c.witness.branchInputs.length + 180 && s.matchState === fighting; i++) {
        const wasGuard = guard(me.actionId),
          was521 = foe.actionId === 521;
        const pair = c.witness.branchInputs[i] ?? [0, me.direction === 1 ? 4 : 8];
        step(...pair);
        inputs.push(pair);
        if (!was521 && foe.actionId === 521) cast = s.frame;
        if (wasGuard && !guard(me.actionId) && foe.actionId === 521 && lastContact !== null) {
          exit = structuredClone(s);
          split = inputs.length;
        }
        if (was521 && foe.actionId !== 521) {
          uncancelledNext = foe.actionId;
          break;
        }
      }
      if (
        exit &&
        !hitBefore &&
        cast !== null &&
        uncancelledNext !== null &&
        ![602, 605].includes(uncancelledNext)
      ) {
        const proof = provePunish(exit, data, 1, () => 0);
        if (proof) {
          add({ ...key(exit, 'blocked_623c'), origin: 'controlled-rollout' }, exit, {
            baseFrame: opening.frame,
            start: cast,
            inputPrefix: inputs.slice(0, split),
            lastBlock: lastContact,
            guardExit: exit.frame,
            ordinaryNext: uncancelledNext,
            baselineSuffix: inputs.slice(split),
            branch: proof,
          });
          count++;
        }
      }
    }
  }
  if (opening)
    for (const [id, tag] of [
      [304, 'uncovered_3a'],
      [302, 'uncovered_6a'],
    ]) {
      if (counts[tag]) continue;
      const result = controlledCharge(opening, data, 1, id);
      if (result) {
        add(
          { ...key(result.state, tag), origin: 'controlled-rollout' },
          result.state,
          result.receipt,
        );
        count++;
      }
    }
  console.log(name, file, count, cnt);
}
async function human() {
  const stem = join(prior, 'snapshots-' + name),
    a = await read(stem + '-audit.json'),
    pool = await loadTrainingPool(stem + '.json', { normal: true, verifiedSha256: a.poolSha256 });
  assert.equal(a.heldOutOverlap, 0);
  const seen = new Map();
  for (const [i, r] of pool.rows.entries()) {
    if (
      r.origin !== 'human' ||
      !['hitconfirm', 'post_2dd', 'post_28', 'initiative'].includes(r.tag)
    )
      continue;
    const src = a.sources.find((s) => s.id === r.replay && s.sha256 === r.sha256);
    if (!src || src.source === 'classic' || src.rating < 2300) continue;
    if (!seen.has(src.id)) {
      const payload = await readFile(src.file);
      assert.equal(digest(payload), src.sha256);
      const rep = parseReplayBinary(payload);
      const decks = [rep.player1.deck, rep.player2.deck];
      seen.set(src.id, decks.every((d) => d.length === 20) ? decks : null);
    }
    const decks = seen.get(src.id);
    if (!decks) continue;
    const idx = rows.filter((x) => x.origin === 'human' && x.tag === r.tag).length;
    if (idx >= 5) continue;
    const { packed, ...k } = r,
      state = pool.at(i).state;
    try {
      verifySnapshotDecks(data, state, decks);
    } catch {
      rejections.invalidHumanDeck = (rejections.invalidHumanDeck ?? 0) + 1;
      continue;
    }
    const { index, ...proof } = a.witnesses.find((w) => w.index === i);
    assert.equal(proof.frame, state.frame);
    add({ ...k, modernSnapshotDecks: decks }, state, {
      sourcePoolSha256: a.poolSha256,
      sourceIndex: i,
      sourceFile: src.file,
      sourceRating: src.rating,
      sourceCollection: src.source,
      reference: proof.reference,
      continuation: proof.continuation,
    });
  }
}
await mkdir(root, { recursive: true });
await human();
const files = (await readdir(join(root, 'mining-tapes')))
  .filter((f) => f.includes('-' + name + '-') && f.endsWith('.json'))
  .sort(
    (a, b) =>
      (Number(a.split('-').at(-1).split('.')[0]) % 100) -
        (Number(b.split('-').at(-1).split('.')[0]) % 100) || a.localeCompare(b),
  );
assert(files.some((f) => f.startsWith('v51-')) && files.some((f) => f.startsWith('v52-')));
for (const file of files) await harvest(file);
for (const tag of ['hitconfirm', 'blocked_623c', 'post_2dd', 'post_28'])
  assert(counts[tag] > 0, name + ' lacks ' + tag);
const dest = join(root, 'snapshots-' + name + '.json');
await save(dest, { format: 'normal-rival/v1', targetChar: char, snapshots: rows });
const poolSha256 = digest(await readFile(dest)),
  loaded = await loadTrainingPool(dest, { normal: true, verifiedSha256: poolSha256 });
for (const [i, r] of rows.entries()) assert.equal(loaded.at(i).state.frame, r.frame);
await save(dest.replace('.json', '-audit.json'), {
  format: 'round3a-snapshot-audit/v1',
  targetChar: char,
  poolSha256,
  counts,
  rejections,
  heldOutOverlap: 0,
  humanPoolPolicy:
    'Pinned Round 1B verified non-classic >=2300 Elo development sources, original complete 20-card decks.',
  origins: Object.fromEntries(
    Object.entries(Object.groupBy(rows, (r) => r.origin)).map(([k, v]) => [k, v.length]),
  ),
  sources,
  witnesses,
});
console.log(name, 'ready', poolSha256, counts);
