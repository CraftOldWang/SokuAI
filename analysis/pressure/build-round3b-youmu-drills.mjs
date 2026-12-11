// 链路六 · 从开发对局挖掘 Round 3B 妖梦专项练习，导出补充池、采样索引和验证记录。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fighting, guard, initialize, loadMatchData, stepper, zone } from './pressure-engine.mjs';
import { pack, restoreSnapshot } from './training-snapshot-pool.mjs';
import { proveEscape } from './round3a-branches.mjs';

const { playerMetadata } = await import('../../ml/export-replay.mjs');
const { verifySnapshotDecks } = await import('../../ml/youmu-decks.mjs');
const auditRoot = 'output/analysis/v3-4-normal-rivals';
const output = 'output/analysis/v5-3-youmu';
const catalog = JSON.parse(
  await readFile('output/analysis/v5-2-youmu/deck-audit.json'),
).modernDecks;
const chars = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const data = await loadMatchData([5, ...Object.values(chars)]);
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const snapshots = [],
  anchors = [],
  witnesses = [];
const tags = ['post_guard_2dd', 'post_guard_28', 'corner_confirm', 'blocked_623c', 'spell_confirm'];
const counts = Object.fromEntries(tags.map((tag) => [tag, 0]));

// The engine accepts a dedicated spellcard input; a completed payment is recorded several ticks later.
function proveSpell(source, opponentWord, ids, requireHit) {
  const state = structuredClone(source),
    [p, q] = state.players;
  const selected = p.hand.cards[0]?.id,
    action = selected + 400;
  if (!ids.includes(action)) return;
  const usedBefore = p.hand.used.length,
    oldAction = p.actionId;
  let activated = null,
    paid = false,
    hit = false;
  const objects = new Set(),
    inputs = [];
  const advance = stepper(state, data, {
    event(e) {
      if (e.side !== 0) return;
      if (
        e.kind === 'spawn' &&
        ((!e.spawner && e.actionId === action) || objects.has(e.spawner?.handle))
      ) {
        objects.add(e.object.handle);
      }
      if (
        e.kind === 'comboHit' &&
        e.amount > 0 &&
        (e.object ? objects.has(e.object.handle) : e.actionId === action)
      )
        hit = true;
    },
  });
  for (let t = 0; t < 210 && state.matchState === fighting; t++) {
    const previous = p.actionId;
    const pair = [activated || t % 2 ? 0 : 512, opponentWord(state)];
    inputs.push(pair);
    advance(...pair);
    if (!activated && previous !== p.actionId) {
      if (p.actionId !== action) return;
      activated = state.frame;
    }
    paid ||= p.hand.used.slice(usedBefore).includes(selected);
    if (activated && paid && (!requireHit || hit)) {
      return { oldAction, action, activated, paid, hit, end: state.frame, inputs };
    }
    if ((!activated && t > 32) || (q.hp <= 0 && !hit)) return;
  }
}

// Controlled branches draw from the same unspent deck and keep the combined hand/deck card counts.
// Both the original and controlled card layouts are recorded alongside the actual accepted inputs.
function withSpell(source, opponentWord, ids, requireHit) {
  const original = proveSpell(source, opponentWord, ids, requireHit);
  // 先在原局面试放符卡；已有成功记录时可保留原始牌面。
  if (original) return { state: source, proof: original, setup: null };
  for (const action of ids) {
    const state = structuredClone(source),
      p = state.players[0],
      id = action - 400;
    const oldHand = p.hand.cards.map((c) => c.id),
      oldDeck = [...p.deck];
    let i = p.hand.cards.findIndex((c) => c.id === id);
    if (i < 0) {
      i = p.deck.indexOf(id);
      if (i < 0) continue;
      p.deck.splice(i, 1);
      if (p.hand.cards.length >= 5) p.deck.push(p.hand.cards.pop().id);
      p.hand.cards.unshift({ id, cost: data.cardTable(5).get(id).cost });
    } else p.hand.cards.unshift(...p.hand.cards.splice(i, 1));
    const cost = p.hand.cards[0].cost;
    while (p.hand.cards.length < cost && p.deck.length) {
      const draw = p.deck.shift();
      const card = data.cardTable(5).get(draw) ?? data.cardTable('common').get(draw);
      p.hand.cards.push({ id: draw, cost: card.cost });
    }
    const proof = proveSpell(state, opponentWord, [action], requireHit);
    if (proof)
      return {
        state,
        proof,
        setup: { oldHand, oldDeck, newHand: p.hand.cards.map((c) => c.id), newDeck: p.deck },
      };
  }
}

async function mine(name, src) {
  const bytes = await readFile(join(auditRoot, 'mining-tapes', src.file)),
    tape = JSON.parse(bytes);
  assert.equal(sha(bytes), src.sha256);
  const { chars: seats, decks, seed } = tape.key;
  assert.deepEqual(seats, [5, chars[name]]);
  assert.equal(tape.stop, 'match-complete');
  const deckIds = seats.map((c, i) =>
    catalog[c].findIndex(
      (d) =>
        d.witnessedInSelection > 0 &&
        d.cards.length === 20 &&
        JSON.stringify(d.cards) === JSON.stringify(decks[i]),
    ),
  );
  assert(deckIds.every((i) => i >= 0));
  const tapeBytes = Buffer.from(tape.input, 'base64');
  const word = (s, i) =>
    s.inputIndex * 4 + 3 < tapeBytes.length ? tapeBytes.readUInt16LE(s.inputIndex * 4 + i * 2) : 0;
  const opponentWord = (s) => word(s, 1);
  const state = initialize(
    {
      player1: playerMetadata(decks[0], 0, 5),
      player2: playerMetadata(decks[1], 1, chars[name]),
      stageId: 14,
      musicId: 43,
      postPlayer: 1,
      randomSeed: seed,
    },
    data,
    {},
  );
  const [p, q] = state.players,
    local = new Set();
  function add(tag, state, proof, setup = null) {
    verifySnapshotDecks(data, state, decks);
    const key = {
      tag,
      category: ['corner_confirm', 'spell_confirm'].includes(tag) ? 'combo_confirm' : 'situational',
      targetChar: 5,
      side: 0,
      opponent: q.characterId,
      replay: src.file,
      set: 'development-' + seed,
      sha256: src.sha256,
      frame: state.frame,
      round: state.currentRound,
    };
    const row = pack(key, state);
    restoreSnapshot(Buffer.from(row.packed, 'base64'), key, 5);
    const index = snapshots.length;
    snapshots.push(row);
    local.add(tag);
    counts[tag]++;
    anchors.push({
      index,
      sha256: src.sha256,
      frame: key.frame,
      side: 0,
      tag,
      decks,
      modernDeckIndices: deckIds,
    });
    witnesses.push({
      index,
      replay: src.file,
      round: key.round,
      frame: key.frame,
      tag,
      setup,
      proof,
    });
  }
  const needs = (tag) => counts[tag] < 8 && !local.has(tag);
  let lastBlock = -Infinity,
    hit = false,
    blockedDP = false,
    last2dd = -Infinity,
    lastSpell = -Infinity;
  const advance = stepper(state, data, {
    event(e) {
      if (e.kind === 'blockedContact' && e.side === 0) lastBlock = state.frame + 1;
      if (e.kind === 'blockedContact' && e.side === 1 && e.actionId === 521) blockedDP = true;
      if (e.kind === 'comboHit' && e.side === 0 && e.amount > 0) hit = true;
    },
  });
  while (state.frame < tape.finalFrame && local.size < tags.length) {
    const before = guard(p.actionId);
    hit = false;
    blockedDP = false;
    advance(word(state, 0), opponentWord(state));
    if (state.matchState !== fighting) continue;
    if (
      needs('post_guard_2dd') &&
      guard(p.actionId) &&
      !p.hitstop &&
      state.frame - lastBlock < 40 &&
      state.frame - last2dd > 12
    ) {
      last2dd = state.frame;
      const proof = proveEscape(state, data, 0, '2dd', opponentWord);
      if (proof) add('post_guard_2dd', state, { lastBlock, ...proof });
    }
    if (
      needs('post_guard_28') &&
      before &&
      !guard(p.actionId) &&
      p.actionId <= 9 &&
      state.frame - lastBlock < 90
    ) {
      const proof = proveEscape(state, data, 0, '28', opponentWord);
      if (proof) add('post_guard_28', state, { lastBlock, ...proof });
    }
    if (hit && q.actionId >= 50 && q.actionId < 100 && p.comboCount > 0 && q.hp > 0) {
      if (needs('corner_confirm') && zone(q.positionX) === 'corner') {
        const branch = structuredClone(state),
          inputs = [];
        let follow;
        const step = stepper(branch, data, {
          event(e) {
            if (e.kind === 'comboHit' && e.side === 0 && e.amount > 0)
              follow = { frame: branch.frame + 1, action: e.actionId, damage: e.amount };
          },
        });
        for (
          let i = 0;
          i < 100 && branch.matchState === fighting && branch.players[0].comboCount > 0 && !follow;
          i++
        ) {
          const pair = [word(branch, 0), opponentWord(branch)];
          inputs.push(pair);
          step(...pair);
        }
        if (follow)
          add('corner_confirm', state, {
            targetX: q.positionX,
            starterHits: p.comboCount,
            follow,
            inputs,
          });
      }
      if (needs('spell_confirm') && state.frame - lastSpell > 35) {
        lastSpell = state.frame;
        const result = withSpell(
          state,
          opponentWord,
          counts.spell_confirm % 2 ? [604, 603] : [603, 604],
          true,
        );
        if (result) add('spell_confirm', result.state, result.proof, result.setup);
      }
    }
    if (needs('blocked_623c') && blockedDP && p.actionId === 521) {
      const result = withSpell(
        state,
        opponentWord,
        counts.blocked_623c % 2 ? [605, 602] : [602, 605],
        false,
      );
      if (result) add('blocked_623c', result.state, result.proof, result.setup);
    }
  }
  console.log(src.file, counts);
}
const groups = await Promise.all(
  Object.keys(chars).map(async (name) => {
    const audit = JSON.parse(await readFile(join(auditRoot, 'snapshots-' + name + '-audit.json')));
    return audit.sources.map((src) => ({ name, src }));
  }),
);
for (
  let i = 0;
  i < Math.max(...groups.map((g) => g.length)) && Object.values(counts).some((c) => c < 8);
  i++
) {
  for (const group of groups) if (group[i]) await mine(group[i].name, group[i].src);
}
assert(
  Object.values(counts).every((c) => c > 0),
  JSON.stringify(counts),
);
const pool = JSON.stringify({ format: 'grpo-snapshots/v1', snapshots }) + '\n';
await writeFile(join(output, 'supplemental-pool.json'), pool);
await writeFile(
  join(output, 'supplemental-indices.json'),
  JSON.stringify({ poolSha256: sha(pool), indices: anchors.map((a) => a.index), anchors }),
);
await writeFile(join(output, 'supplemental-witnesses.json'), JSON.stringify({ counts, witnesses }));
console.log('verified', counts);
