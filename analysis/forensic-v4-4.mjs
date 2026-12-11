// V4.4 对局行为审计模块。
// auditCombat 从历史对局输入重建行为记录。
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';
import { dataFor, forensicExtension, forensicRevision } from './forensic-v4-3.mjs';
import { measureForensics } from './forensic-v4-2.mjs';
import { summarizeForensics } from './report-v4-3.mjs';
import { protectedReplayIndex } from './pressure/grpo-snapshot-pool.mjs';
import { BehaviorObserver, behaviorTotals, counterKeys } from '../ml/behavior-telemetry.mjs';
import { cloneSpell, cloneTimer, guard, hitstun, crush } from '../ml/youmu-combat-audit.mjs';
import { hasCoverShot } from '../ml/myon.mjs';
import { playerMetadata } from '../ml/export-replay.mjs';

function audit(replay, data, sides, last) {
  const base = forensicExtension({ includeFollowups: true });
  const traces = [0, 1].map((side) => {
    const counters = behaviorTotals();
    const telemetry = new BehaviorObserver(counters, side, true);
    telemetry.begin();
    return {
      actions: [],
      charges: [],
      pendingCharge: null,
      clone: null,
      counters,
      telemetry,
      clones: Object.fromEntries(
        [602, 605].map((id) => [
          id,
          {
            casts: 0,
            activeFrames: 0,
            damage: 0,
            ownDamageTaken: 0,
            netDamage: 0,
            guardCrushes: 0,
          },
        ]),
      ),
      crushed: 0,
      unassignedCloneFrames: 0,
    };
  });
  let tick = 0;
  let round = -1;
  const observe = {
    ...base,
    frameDetails: true,
    action(p, id, foe, old, frame, r) {
      base.action(p, id, foe, old, frame, r);
      tick = frame;
      round = r;
      if (id === p.actionId && old?.spell) return;
      traces[p.id].actions.push({ id, from: p.actionId, frame, round: r, y: p.positionY });
    },
    event(e, origin, frame, r, players, state) {
      base.event(e, origin, frame, r, players);
      for (const side of sides)
        if (players[side].characterId === 5) traces[side].telemetry.event(e, state);
      if (e.kind === 'guardCrush') traces[1 - e.side].crushed++;
    },
    frame(before, after, roundEnd) {
      base.frame(before, after, roundEnd);
      for (const side of sides) {
        const t = traces[side],
          old = before.players[side],
          p = after.players[side];
        const foe = before.players[1 - side],
          q = after.players[1 - side];
        if (p.characterId !== 5) continue;
        t.telemetry.frame(before, after, roundEnd);
        if (p.actionId === 304) {
          const entering =
            old.actionId !== 304 || (p.currentFrame < old.currentFrame && p.sequenceId === 0);
          if (entering) {
            const start = t.actions.findLast(
              (a) => a.id === 304 && a.frame === tick && a.round === round,
            );
            t.pendingCharge = {
              frame: start?.frame ?? after.frame,
              round,
              initialCover: hasCoverShot(after, side),
              inRange:
                Math.abs(p.positionX - q.positionX) <= 180 ||
                guard(foe.actionId) ||
                hitstun(foe.actionId) ||
                crush(foe.actionId),
            };
          }
          if (
            old.actionId === 304 &&
            old.sequenceId === 0 &&
            p.sequenceId === 1 &&
            t.pendingCharge
          ) {
            t.charges.push({
              ...t.pendingCharge,
              chargeFrame: after.frame,
              commitCover: hasCoverShot(after, side),
            });
            t.pendingCharge = null;
          }
        } else t.pendingCharge = null;
        const timer = cloneTimer(p);
        const priorTimer = cloneTimer(old);
        if (p.actionId !== old.actionId && cloneSpell(p.actionId, p.characterId)) {
          t.clones[p.actionId].casts++;
          t.pendingClone = p.actionId;
        }
        if (timer > 0 && (priorTimer <= 0 || timer > priorTimer) && t.pendingClone) {
          t.clone = t.pendingClone;
          t.pendingClone = null;
        }
        if (timer > 0 && t.clone) {
          const c = t.clones[t.clone];
          c.activeFrames++;
          c.damage += foe.hp - q.hp;
          c.ownDamageTaken += old.hp - p.hp;
          c.netDamage += foe.hp - q.hp - (old.hp - p.hp);
          c.guardCrushes += t.crushed;
        } else if (timer > 0) t.unassignedCloneFrames++;
        else if (!timer) t.clone = null;
        t.crushed = 0;
        if (roundEnd) {
          t.clone = t.pendingClone = t.pendingCharge = null;
        }
      }
    },
  };
  const normal = measureForensics(replay, data, sides, last, observe);
  const extension = base.collect(normal.sides, [
    replay.player1.character.id,
    replay.player2.character.id,
  ]);
  const upgraded = sides.map((side, i) => {
    const t = traces[side],
      x = extension[i],
      log = normal.sides[i];
    const crushes = x.crushes
      .filter((c) => c.id === 560)
      .map((c) => {
        const afterCrush = (a) =>
          a.round === c.round && a.frame >= c.frame && a.frame <= (c.first?.frame ?? c.frame);
        const jump =
          c.route === 'j2a_2c'
            ? t.actions.find((a) => afterCrush(a) && a.from === 560 && a.id >= 208 && a.id <= 210)
            : null;
        const opener =
          jump &&
          t.actions.find(
            (a) =>
              afterCrush(a) &&
              a.frame >= jump.frame &&
              a.id === 308 &&
              a.y > 0 &&
              a.frame === (c.first.start ?? a.frame),
          );
        const shot =
          opener &&
          t.actions.find(
            (a) =>
              a.round === c.round &&
              a.id === 412 &&
              a.frame >= c.first.frame &&
              a.y <= 0 &&
              c.followups.some((hit) => hit.id === 412 && hit.start === a.frame),
          );
        return {
          ...c,
          highJumpCancel: jump ?? null,
          highJumpJ2aTwoC: Boolean(shot),
          freshDirectTwoC:
            c.route === 'direct_2c' && c.first.start !== null && c.first.start >= c.frame,
        };
      });
    const charges = t.charges.map((charge) => ({
      ...charge,
      guardCrushes: x.crushes.filter(
        (c) =>
          c.id === 304 &&
          c.round === charge.round &&
          c.start === charge.frame &&
          c.frame >= charge.chargeFrame,
      ).length,
    }));
    const airLinks = log.links.filter((link) => link.next?.id === 415);
    const telemetry = Object.fromEntries(
      ['airJ6cContacts', 'airJ6cGapCount', 'charged3ATotal', 'uncoveredCharged3A'].map((key) => [
        key,
        t.counters[counterKeys.indexOf(key)],
      ]),
    );
    return {
      crushes,
      charges,
      airLinks,
      clones: t.clones,
      unassignedCloneFrames: t.unassignedCloneFrames,
      telemetry,
    };
  });
  return { ...normal, forensicRevision, step6Revision: 3, extension, upgraded };
}

export async function auditCombat(row) {
  const { p1Char, oppChar, decks } = row;
  const data = await dataFor([p1Char, oppChar]);
  return row.matchResults.map((match) => {
    const { inputPairs, seed, finalFrame } = match;
    assert.ok(inputPairs?.length);
    const replay = {
      player1: { ...playerMetadata(decks[0], 0, p1Char), inputWords: inputPairs.map((p) => p[0]) },
      player2: { ...playerMetadata(decks[1], 1, oppChar), inputWords: inputPairs.map((p) => p[1]) },
      frameCount: inputPairs.length,
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed: seed,
    };
    const result = audit(replay, data, [0], finalFrame);
    assert.equal(result.consumedInputs, inputPairs.length);
    assert.deepEqual(result.score, match.rounds.at(-1).score);
    assert.equal(result.sides[0].counts.fightingFrames, match.fightingFrames);
    assert.equal(result.extension[0].crushes.length, match.p2Spirit.selfGuardCrushes);
    return { seed, ...result };
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [mode, ...inputs] = process.argv.slice(2);
  if (!inputs.length || !['--combat', '--replay-id'].includes(mode)) {
    throw Error(
      'Usage: node analysis/forensic-v4-4.mjs --combat <simulation JSON...> | --replay-id <eligible replay ID...>',
    );
  }
  const rows = [];
  if (mode === '--combat') {
    for (const path of inputs)
      rows.push(...(await auditCombat(JSON.parse(await readFile(path, 'utf8')))));
  } else {
    const index = await protectedReplayIndex();
    const { parseReplayBinary } = await import('../ml/export-dataset.mjs');
    for (const id of inputs) {
      const { row, payload } = await index.read(id);
      const sides = [0, 1].filter((side) => row.characters[side] === 5);
      rows.push({
        replay: id,
        ...audit(parseReplayBinary(payload), await dataFor(row.characters), sides),
      });
    }
  }
  console.log(JSON.stringify({ summary: summarizeForensics(rows), matches: rows }, null, 2));
}
