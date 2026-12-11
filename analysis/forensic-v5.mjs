// V5 对局取证模块。
// 重放整场输入，记录妖梦蓄力、符卡与有效命中事件。
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

await import('./pressure/pressure-engine.mjs');
const { measureForensics } = await import('./forensic-v4-2.mjs');
const { dataFor, forensicExtension, forensicRevision } = await import('./forensic-v4-3.mjs');
const { playerMetadata } = await import('../ml/export-replay.mjs');
const { hasCoverShot } = await import('../ml/myon.mjs');
const { cloneSpell, cloneTimer, crush, guard } = await import('../ml/youmu-combat-audit.mjs');
const { Hm: signed } = await import('../battle/game-rules.mjs');

export const revision = 1;
const chargeNormal = (id) => id === 302 || id === 304;
const neutral = (id) => id < 50 || id >= 200;
const passive = (id) => id <= 5;
const knockdown = new Set([88, 89, 96, 97, 98, 197, 198, 199]);
const wakeup = new Set([98, 197, 198, 199]);
const reboundPhase = (p) =>
  p.actionId === 564 ? 'rebound' : p.actionId === 560 && p.sequenceId === 5 ? 'landing' : null;
const fields = (names) => Object.fromEntries(names.map((name) => [name, 0]));

function audit(replay, data, finalFrame) {
  const base = forensicExtension({ includeFollowups: true });
  const actions = [],
    charges = [],
    guardCrushes = [],
    remiliaRecovery = [],
    oki = [];
  const clones = Object.fromEntries(
    [602, 605].map((id) => [
      id,
      fields(['casts', 'activeFrames', 'damage', 'ownDamageTaken', 'netDamage', 'guardCrushes']),
    ]),
  );
  const movement = fields([
    'fightingFrames',
    'flightFrames',
    'neutralFrames',
    'neutralBackWalkFrames',
    'standoffFrames',
  ]);
  const spends = fields(['allCount', 'allSpirit', 'limit100Count', 'limit100Spirit']);
  let ownAction,
    charge,
    pendingClone,
    clone,
    unassignedCloneFrames = 0;
  let spiritDrain = false,
    pendingCrush = false,
    crushCount = 0;
  let remiliaMove,
    bout,
    round = -1;

  function registerCharge(p) {
    if (p.sequenceId !== 1 || !chargeNormal(p.actionId) || charge?.id !== p.actionId) return null;
    if (!charge.committed) {
      charge.committed = true;
      charges.push(charge);
    }
    return charge;
  }

  function contact(kind, frame) {
    if (!bout) return;
    let counted = false;
    for (const anchor of ['knockdown', 'wakeup']) {
      const window = bout[anchor];
      if (window && frame > window.frame && frame - window.frame <= 90) {
        window[kind]++;
        counted = true;
      }
    }
    if (counted) bout[kind]++;
  }

  const observe = {
    ...base,
    frameDetails: true,
    action(p, id, foe, old, frame, r) {
      base.action(p, id, foe, old, frame, r);
      if (r !== round) {
        round = r;
        ownAction = charge = remiliaMove = bout = null;
      }
      if (p.id === 1 && p.characterId === 6) {
        if (id === 560) {
          remiliaMove = {
            round,
            frame,
            landing: false,
            rebound: false,
            landingHits: 0,
            reboundHits: 0,
          };
          remiliaRecovery.push(remiliaMove);
        }
        if (id === 564 && remiliaMove && p.actionId === 560) remiliaMove.rebound = true;
        if (id !== 560 && id !== 564) remiliaMove = null;
      }
      if (p.id !== 0 || (id === p.actionId && old?.spell)) return;
      ownAction = { id, from: p.actionId, frame, round, y: p.positionY };
      if (id === 560 || id === 308 || id === 412 || (id >= 208 && id <= 210))
        actions.push(ownAction);
      charge = chargeNormal(id)
        ? {
            id,
            frame,
            round,
            initialCover: false,
            commitCover: false,
            committed: false,
            hit: false,
            block: false,
            instantCrushes: 0,
            drainCrushes: 0,
          }
        : null;
    },
    event(e, origin, frame, r, players, state) {
      base.event(e, origin, frame, r, players, state);
      const [p, q] = players;
      if (e.side === 1) {
        if (e.kind === 'spiritBlocked') spiritDrain ||= e.amount > 0 || signed(q.spirit) < 0;
        if (e.kind === 'guardCrush') {
          pendingCrush = true;
          crushCount++;
        }
        // The pressure tap calls block() before the engine emits blockedContact.
        if (e.kind === 'blockedContact') spiritDrain = pendingCrush = false;
        return;
      }
      if (e.kind === 'spiritSpent' && e.amount > 0 && e.actionId >= 400 && e.actionId <= 599) {
        spends.allCount++;
        spends.allSpirit += e.amount;
        if (signed(q.realLimit) >= 100) {
          spends.limit100Count++;
          spends.limit100Spirit += e.amount;
        }
      }
      if (e.kind !== 'comboHit' || e.amount <= 0) return;
      if (!e.object && origin?.id === p.actionId) {
        const attempt = registerCharge(p);
        if (attempt) attempt.hit = true;
      }
      const phase = q.characterId === 6 && reboundPhase(q);
      if (phase && remiliaMove) {
        remiliaMove[phase] = true;
        remiliaMove[phase + 'Hits'] += e.hits;
      }
      contact('hits', frame);
    },
    block(attacker, target, origin, frame, r) {
      base.block(attacker, target, origin, frame, r);
      if (target.id !== 1 || (attacker.owner ?? attacker.id) !== 0) return;
      if (!guard(target.actionId) && !crush(target.actionId)) return;
      const attempt = attacker.handle === undefined ? registerCharge(attacker) : null;
      if (attempt) attempt.block = true;
      if (pendingCrush && crush(target.actionId)) {
        const type = spiritDrain ? 'spiritDrain' : attempt ? 'chargedInstant' : 'otherInstant';
        if (attempt && spiritDrain) attempt.drainCrushes++;
        if (attempt && !spiritDrain) attempt.instantCrushes++;
        guardCrushes.push({ type, id: origin?.id ?? attacker.actionId });
      }
      contact('guardContacts', frame);
    },
    frame(before, after, roundEnd) {
      base.frame(before, after, roundEnd);
      const [old, foe] = before.players,
        [p, q] = after.players;
      movement.fightingFrames++;
      movement.flightFrames += Number(old.actionId === 214);
      if (neutral(old.actionId) && neutral(foe.actionId)) {
        movement.neutralFrames++;
        movement.neutralBackWalkFrames += Number(old.actionId === 5);
        movement.standoffFrames += Number(
          Math.abs(old.positionX - foe.positionX) > 400 &&
            passive(old.actionId) &&
            passive(foe.actionId),
        );
      }
      if (charge && ownAction?.frame === after.frame && p.actionId === charge.id) {
        charge.initialCover = hasCoverShot(after, 0);
      }
      if (p.sequenceId === 1 && (old.sequenceId !== 1 || old.actionId !== p.actionId)) {
        const attempt = registerCharge(p);
        if (attempt) attempt.commitCover = hasCoverShot(after, 0);
      }
      const phase = q.characterId === 6 && reboundPhase(q);
      if (phase && remiliaMove) remiliaMove[phase] = true;
      if (!roundEnd && q.hp > 0 && knockdown.has(q.actionId)) {
        if (!knockdown.has(foe.actionId) || !bout) {
          bout = {
            round: after.currentRound,
            hits: 0,
            guardContacts: 0,
            knockdown: { frame: after.frame, hits: 0, guardContacts: 0 },
          };
          oki.push(bout);
        }
        if (wakeup.has(q.actionId))
          bout.wakeup ??= { frame: after.frame, hits: 0, guardContacts: 0 };
      }
      const timer = cloneTimer(p),
        priorTimer = cloneTimer(old);
      if (p.actionId !== old.actionId && cloneSpell(p.actionId, p.characterId)) {
        clones[p.actionId].casts++;
        pendingClone = p.actionId;
      }
      if (timer > 0 && (priorTimer <= 0 || timer > priorTimer) && pendingClone) {
        clone = pendingClone;
        pendingClone = null;
      }
      if (timer > 0 && clone) {
        const row = clones[clone];
        row.activeFrames++;
        row.damage += foe.hp - q.hp;
        row.ownDamageTaken += old.hp - p.hp;
        row.netDamage += foe.hp - q.hp - (old.hp - p.hp);
        row.guardCrushes += crushCount;
      } else if (timer > 0) unassignedCloneFrames++;
      else clone = null;
      spiritDrain = pendingCrush = false;
      crushCount = 0;
      if (roundEnd) clone = pendingClone = charge = remiliaMove = bout = null;
    },
  };
  const result = measureForensics(replay, data, [0], finalFrame, observe);
  const extension = base.collect(result.sides, [5, replay.player2.character.id]);
  const conversions = extension[0].crushes
    .filter((row) => row.id === 560)
    .map((row) => {
      const inWindow = (a) =>
        a.round === row.round && a.frame >= row.frame && a.frame <= (row.first?.frame ?? row.frame);
      const jump =
        row.route === 'j2a_2c' &&
        actions.find((a) => inWindow(a) && a.from === 560 && a.id >= 208 && a.id <= 210);
      const opener =
        jump &&
        actions.find(
          (a) =>
            inWindow(a) &&
            a.frame >= jump.frame &&
            a.id === 308 &&
            a.y > 0 &&
            a.frame === (row.first.start ?? a.frame),
        );
      const shot =
        opener &&
        actions.find(
          (a) =>
            a.round === row.round &&
            a.id === 412 &&
            a.frame >= row.first.frame &&
            a.y <= 0 &&
            row.followups.some((hit) => hit.id === 412 && hit.start === a.frame),
        );
      return {
        damage: row.damage,
        route: row.route,
        highJumpJ2aTwoC: Boolean(shot),
        freshDirectTwoC:
          row.route === 'direct_2c' && row.first.start !== null && row.first.start >= row.frame,
      };
    });
  return {
    ...result,
    extension,
    forensicRevision,
    revision,
    details: {
      conversions,
      charges,
      guardCrushes,
      remiliaRecovery,
      oki,
      spends,
      movement,
      clones,
      unassignedCloneFrames,
    },
  };
}

export async function auditCombat(batch) {
  const { p1Char, oppChar, decks } = batch;
  assert.equal(p1Char, 5);
  const data = await dataFor([p1Char, oppChar]);
  return batch.matchResults.map((match) => {
    const { inputPairs, seed, finalFrame } = match;
    assert.ok(inputPairs?.length, 'Missing BO3 inputs at seed ' + seed);
    const replay = {
      player1: {
        ...playerMetadata(decks[0], 0, p1Char),
        inputWords: inputPairs.map((pair) => pair[0]),
      },
      player2: {
        ...playerMetadata(decks[1], 1, oppChar),
        inputWords: inputPairs.map((pair) => pair[1]),
      },
      frameCount: inputPairs.length,
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed: seed,
    };
    const row = audit(replay, data, finalFrame);
    assert.equal(row.consumedInputs, inputPairs.length);
    assert.deepEqual(row.score, match.rounds.at(-1).score);
    assert.equal(row.sides[0].counts.fightingFrames, match.fightingFrames);
    assert.equal(row.details.movement.flightFrames, match.flightFrames);
    assert.equal(row.extension[0].crushes.length, match.p2Spirit.selfGuardCrushes);
    assert.equal(row.details.guardCrushes.length, row.extension[0].crushes.length);
    assert.equal(
      row.details.charges.filter((charge) => charge.id === 304).length,
      row.extension[0].charged3A.total,
    );
    return { seed, ...row };
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const paths = process.argv.slice(2);
  assert.ok(paths.length, 'Usage: node analysis/forensic-v5.mjs <combat JSON...>');
  for (const path of paths) {
    const record = JSON.parse(await readFile(path, 'utf8'));
    console.log(JSON.stringify({ path, matches: await auditCombat(record.batch ?? record) }));
  }
}
