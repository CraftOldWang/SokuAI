// 链路六 · 按来源重建 Round 3A 快照，与训练采样器还原的状态对照，并复跑附带的分支证据。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { initialize, stepper, loadMatchData } from './pressure-engine.mjs';
import {
  loadSharedTrainingPool,
  attachTrainingPool,
  loadTrainingPool,
} from './training-snapshot-pool.mjs';
const { createEpisodeSampler } = await import('../../ml/pressure-episodes.mjs');
const { verifySnapshotDecks } = await import('../../ml/youmu-decks.mjs');
const { createMacroExecutor, extractMacroMasks, hasMacroDecision, MACRO_NAMES } =
  await import('../../ml/generic-macros.mjs');
const { GENERIC_MACRO_V3_SCHEMA } = await import('../../ml/features.mjs');
const { playerMetadata } = await import('../../ml/export-replay.mjs');
const { normalMatchReward } = await import('../../ml/normal-match-reward.mjs');
import { normalEscapeAction } from '../coach/normal-play.mjs';
const root = 'output/analysis/v3-4-normal-rivals';
const data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i));
const read = async (f) => JSON.parse(await readFile(f, 'utf8'));
const sha = (b) => createHash('sha256').update(b).digest('hex');
async function verifySources(name, bank, a, pool) {
  const earlier = join('output/analysis/v3-3-normal-rivals', 'snapshots-' + name);
  const old = await loadTrainingPool(earlier + '.json', {
    normal: true,
    verifiedSha256: (await read(earlier + '-audit.json')).poolSha256,
  });
  const groups = Map.groupBy(a.witnesses, (w) => w.replay),
    quality = [];
  for (const [src, witnesses] of groups) {
    const first = bank.snapshots[witnesses[0].index];
    if (first.origin === 'human') {
      for (const w of witnesses)
        assert.deepEqual(pool.at(w.index).state, old.at(w.receipt.sourceIndex).state);
      continue;
    }
    const t = await read(join(root, 'mining-tapes', src)),
      k = t.key,
      input = Buffer.from(t.input, 'base64');
    const words = (s) =>
      s.inputIndex * 4 + 3 < input.length
        ? [input.readUInt16LE(s.inputIndex * 4), input.readUInt16LE(s.inputIndex * 4 + 2)]
        : [0, 0];
    const s = initialize(
      {
        player1: playerMetadata(k.decks[0], 0, 5),
        player2: playerMetadata(k.decks[1], 1, a.targetChar),
        stageId: 14,
        musicId: 43,
        postPlayer: 1,
        randomSeed: k.seed,
      },
      data,
      {},
    );
    const look = Map.groupBy(witnesses, (w) => {
      const r = bank.snapshots[w.index];
      return r.origin === 'controlled-rollout'
        ? w.receipt.baseFrame
        : r.frame - (r.origin === 'neutral-release-rollout' ? 1 : 0);
    });
    const events = [];
    const advance = stepper(s, data, {
      event(e) {
        if ((e.kind === 'comboHit' && e.amount > 0) || e.kind === 'blockedContact')
          events.push({
            frame: s.frame + 1,
            kind: e.kind,
            side: e.side,
            amount: e.amount,
            id: e.actionId,
          });
      },
    });
    while (s.frame < t.finalFrame) {
      for (const w of look.get(s.frame) ?? []) {
        const r = bank.snapshots[w.index],
          ref = w.receipt;
        let expected = s;
        if (r.origin === 'controlled-rollout' || r.origin === 'neutral-release-rollout') {
          expected = structuredClone(s);
          const play = stepper(expected, data, { event() {} });
          const pairs =
            r.origin === 'controlled-rollout' ? ref.inputPrefix : [ref.releaseInput.applied];
          for (const pair of pairs) play(...pair);
        }
        assert.deepEqual(pool.at(w.index).state, expected, src + ' frame ' + r.frame);
      }
      advance(...words(s));
    }
    assert.deepEqual(
      s.players.map((p) => p.score),
      t.score,
    );
    for (const w of witnesses) {
      const ref = w.receipt;
      if (w.tag === 'hitconfirm')
        for (const h of [ref.starter, ref.continuation]) {
          assert(
            events.some(
              (e) =>
                e.frame === h.frame &&
                e.kind === 'comboHit' &&
                e.side === 1 &&
                e.amount === h.damage &&
                e.id === h.id,
            ),
          );
        }
      if (
        w.tag === 'fake_gap_28' &&
        events.some((e) => e.kind === 'comboHit' && e.frame > w.frame && e.frame <= ref.nextBlock)
      )
        quality.push({
          index: w.index,
          replay: src,
          frame: w.frame,
          detail: 'Baseline gap interrupted by a hit. Literal 28 escape remains verified.',
        });
    }
  }
  return quality;
}
for (const name of process.argv.slice(2)) {
  const path = join(root, 'snapshots-' + name + '.json'),
    bank = await read(path),
    a = await read(path.replace('.json', '-audit.json'));
  const pool = attachTrainingPool(
    await loadSharedTrainingPool(path, { normal: true, verifiedSha256: a.poolSha256 }),
  );
  const sample = createEpisodeSampler(false, true, async () => pool),
    checks = [],
    origins = {},
    tags = {};
  const char = a.targetChar;
  for (const s of a.sources)
    assert.equal(sha(await readFile(join(root, 'mining-tapes', s.file))), s.sha256);
  const qualifications = await verifySources(name, bank, a, pool);
  for (const w of a.witnesses) {
    const index = w.index,
      k = bank.snapshots[index],
      r = w.receipt;
    const {
      snapshot: { state, key },
    } = await sample({
      normalIndex: index,
      normalPoolSha256: a.poolSha256,
      snapshotPool: path,
      normalChar: char,
      oppChars: [k.opponent],
      opponent: { oppCharId: k.opponent },
    });
    const side = k.side;
    assert.deepEqual(
      key.modernSnapshotDecks,
      verifySnapshotDecks(data, state, key.modernSnapshotDecks),
    );
    const proof = r.branch;
    origins[k.origin] = (origins[k.origin] ?? 0) + 1;
    tags[k.tag] = (tags[k.tag] ?? 0) + 1;
    // 所有记录都统计来源和标签，只有附有分支输入的记录才继续复演。
    if (!proof) continue;
    const p = state.players[side],
      q = state.players[1 - side],
      events = [],
      at = [],
      moves = [];
    const reward =
      k.tag === 'blocked_623c'
        ? normalMatchReward('rival_normal_v3_3', side, data, state, key)
        : null;
    const oldTap = globalThis.pressureTap;
    let word = 0,
      previous = 0;
    globalThis.pressureTap = {
      spawn() {},
      block() {},
      dispatch() {},
      sequence() {},
      action(n, who, id) {
        if (who.id !== side) return;
        const literal = normalEscapeAction(
          id,
          word,
          who.direction,
          who.inputData.movementCombination,
          previous,
        );
        moves.push({ frame: state.frame + 1, id, literal });
      },
    };
    let firstLegal = null;
    const step = stepper(state, data, {
      event(e) {
        reward?.event(e, state);
        if (['hit', 'comboHit', 'comboReset', 'borderEscape', 'blockedContact'].includes(e.kind)) {
          const ev = {
            frame: state.frame + 1,
            kind: e.kind,
            side: e.side,
            id: e.actionId,
            amount: e.amount,
            hits: e.hits,
          };
          events.push(ev);
        }
      },
    });
    try {
      if (k.tag === 'blocked_623c') {
        assert.equal(q.actionId, 521);
        assert(!p.hitstop && p.actionId <= 9);
        const opts = {
          data,
          side,
          charId: char,
          macroSchema: GENERIC_MACRO_V3_SCHEMA,
          actionable: true,
        };
        const exec = createMacroExecutor({ ...opts, holdCadence: 4 });
        const masks = extractMacroMasks(state, side, opts);
        assert(exec.needsDecision(state) && hasMacroDecision(state, side, masks));
        firstLegal = Array.from(masks.macroMask).flatMap((v, i) =>
          v && i >= 28 && i < 51 ? [MACRO_NAMES[i]] : [],
        );
        assert(firstLegal.length);
      }
      for (const pair of proof.inputs) {
        previous = p.prevWord;
        word = pair[side];
        reward?.before(state);
        const before = reward && { players: state.players.map((p) => ({ ...p })) };
        step(...pair);
        if (reward) reward.frame(before, state, false, false);
        if (proof.receipt?.frame === state.frame)
          at.push({ action: p.actionId, horizontal: p.inputData.keyInput.horizontalAxis });
      }
      if (k.tag === 'blocked_623c') {
        const f = proof.first.frame;
        assert(
          events.some((e) => e.frame === f && e.side === side && e.kind === 'hit' && e.id === 521),
        );
        const times = [proof.first, proof.second].filter(Boolean);
        for (const h of times)
          assert(
            events.some(
              (e) =>
                e.frame === h.frame &&
                e.kind === 'comboHit' &&
                e.side === side &&
                e.amount === h.damage &&
                e.id === h.action,
            ),
          );
        if (proof.second)
          assert(
            !events.some(
              (e) =>
                e.kind === 'comboReset' &&
                e.side === side &&
                e.frame > f &&
                e.frame < proof.second.frame,
            ),
          );
        assert(proof.hits >= 2);
        assert(reward.ledger.punish[0].credited >= 1);
      } else {
        if (proof.kind === '28')
          assert(
            moves.some((m) => m.frame === proof.receipt.frame && m.literal === '28'),
            JSON.stringify({ index, proof: proof.receipt, at, moves }),
          );
        if (proof.kind === '2dd')
          assert(
            events.some(
              (e) =>
                e.kind === 'borderEscape' && e.side === side && e.frame === proof.receipt.frame,
            ) && at.some((x) => x.action === 220 && x.horizontal === 0),
          );
        assert(
          !events.some(
            (e) =>
              e.frame >= proof.receipt.frame &&
              e.frame <= proof.clearedAt &&
              ((e.kind === 'blockedContact' && e.side === side) ||
                (e.kind === 'comboHit' && e.side !== side && e.amount > 0)),
          ),
        );
        assert(
          proof.clearedAt - proof.receipt.frame >= 8 || proof.returnHit?.frame === proof.clearedAt,
        );
      }
    } finally {
      globalThis.pressureTap = oldTap;
    }
    checks.push({
      index,
      tag: k.tag,
      origin: k.origin,
      actionMacrosAtReset: firstLegal,
      verifiedPunishCredit: reward?.ledger.punish[0].credited,
      framesReplayed: proof.inputs.length,
    });
  }
  await writeFile(
    join(root, 'snapshot-verification-' + name + '.json'),
    JSON.stringify({
      poolSha256: a.poolSha256,
      rows: a.witnesses.length,
      sourceStateMatches: a.witnesses.length,
      trainSamplerRestores: a.witnesses.length,
      origins,
      tags,
      branchReplays: checks.length,
      qualifications,
      checks,
    }) + '\n',
  );
  console.log(name, a.poolSha256, tags, checks.length);
}
