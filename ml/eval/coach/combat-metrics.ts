import {
  isAirTechAvailable,
  isHitOrKnockdownAction,
  moveSequences,
} from '../../../battle/queries/index.ts';
import { HitLandedEvents } from '../../../battle/events.ts';
import type { PlayerState, BattleData, BattleState, Side } from '../../../battle/types.ts';
// 链路五 · 逐帧回放录像或 BO3 输入，把伤害、防御和出招事件归入各方的教练指标与片段。
import assert from 'node:assert/strict';
import { initialize, stepper, fighting, guard, crush } from '../benchmarks/pressure-engine.ts';
import { recoveryLeft } from '../../../battle/queries/recovery.ts';
import {
  blocked623Outcome,
  escapeObserver,
  neutralObserver,
  normalEscapeAction,
  freeInputFrame,
  passiveInput,
} from './normal-play.ts';
import { escapeBranch, punishBranch } from './normal-branches.ts';
import { attributedStarterAction, ComboObserver } from './combo-opportunities.ts';
export { normalPlayMetrics } from './normal-play.ts';
export { recoveryLeft };
const { signedLimit: signed } = await import('../../../battle/queries/replay.ts');
const { cloneTimer } = await import('../../analyzers/combat-audit.ts');
const { hasCoverShot } = await import('../../../macro/mechanics/myon.ts');
const { playerMetadata } = await import('../match.ts');
const attack = (id: number) => id >= 300 && id < 690;
const forcedRebound = (char: number, id: number) => char === 6 && id === 564;
const comboLimit = (value: number) => (value << 16) >> 16;
const stunned = (id: number) => id >= 50 && id < 90;
const down = (id: number) => [88, 89, 96, 97, 98, 197, 198, 199].includes(id);
const hj = (id: number) => id >= 208 && id <= 212;
const b236 = (id: number) => [500, 505, 510].includes(id),
  c236 = (id: number) => [501, 506, 511].includes(id);
const myon: Record<number, number> = {
  410: 2,
  414: 2,
  411: 3,
  415: 3,
  412: 5,
  416: 5,
  560: 8,
  561: 8,
  565: 9,
  566: 9,
  570: 10,
  571: 10,
  572: 10,
  573: 10,
};
export const gapBucket = (n: number) =>
  n <= 0 ? 'gapless' : n <= 5 ? 'frametrap' : n <= 14 ? 'escapable' : 'fake';
export const spellCast = (id: number, foe: number) => ({
  id,
  confirm: stunned(foe),
  hits: 0,
  blocks: 0,
  groundCrush: 0,
  airCrush: 0,
});
export const chargeKind = (id: number, seq: number) =>
  seq === 1 ? { 302: '6[A]', 304: '3[A]' }[id] : undefined;
export const stateBucket = (own: number, opp: number, air: boolean) =>
  stunned(opp)
    ? 'hitconfirm'
    : guard(own) || crush(own) || stunned(own)
      ? 'defense'
      : air
        ? 'air'
        : guard(opp) || attack(own)
          ? 'offense'
          : 'neutral';
export const whiffKey = (a: any, b: any, c: any, dx: number) =>
  [a ?? '-', b ?? '-', c].join(' → ') +
  ' @ ' +
  (dx < 100 ? '0–99' : dx < 200 ? '100–199' : dx < 350 ? '200–349' : '350+') +
  'px';
const increment = (obj: Record<string, number>, key: string | number, n = 1) => {
  obj[key] = (obj[key] ?? 0) + n;
};
export interface Clip {
  matchLabel: string;
  round: number;
  startFrame: number;
  endFrame: number;
  spacingPx: number;
  summary: string;
  score: number;
}
const near = (p: PlayerState, q: PlayerState) =>
  Math.abs(p.positionX - q.positionX) <= 350 && Math.abs(p.positionY - q.positionY) <= 160;
export function topClips(list: Clip[], clip: Clip) {
  const old = list.find(
    (c) =>
      c.matchLabel === clip.matchLabel &&
      c.round === clip.round &&
      c.startFrame === clip.startFrame &&
      c.summary === clip.summary,
  );
  if (old && clip.score > old.score) list.splice(list.indexOf(old), 1);
  if (!old || clip.score > old.score) {
    list.push(clip);
    list.sort(
      (a, b) =>
        b.score - a.score ||
        a.startFrame - b.startFrame ||
        a.matchLabel.localeCompare(b.matchLabel),
    );
    if (list.length > 5) list.pop();
  }
}
function logSide(charId: number): Record<string, any> {
  return {
    charId,
    frames: 0,
    counts: {
      normalCombos: 0,
      normalMulti: 0,
      comboDamageTotal: 0,
      multiDamageTotal: 0,
      passiveInput: 0,
      freeInputFrames: 0,
    },
    hist: {},
    clips: {},
    clusters: {},
    punish: {},
    spellTables: {},
  };
}
function roundState(counts: Record<string, number>): Record<string, any> {
  return {
    moves: [],
    objects: new Map(),
    recent: new Map(),
    combos: [],
    exits: [],
    contacts: [],
    jumps: [],
    escape: escapeObserver(counts),
    probeEscape: false,
    probeGap: false,
    dpWindows: [],
    normalWindows: new Map(),
    lastContact: -Infinity,
    guardExit: null,
    crush: null,
    priorMoves: [],
    lastAny: -Infinity,
  };
}
export function punishResult(w: Record<string, any>) {
  return w.hit ? 'punished' : w.attempt ? 'attempted' : w.passive ? 'missedPassive' : 'other';
}
// 认定这条破防路线需要先空中 j.2A、后地面 2C，且破防到首击之间有跳取消。
export function exactCrushRoute(
  crushFrame: number,
  combo: { moves: ({ air: boolean; frame: number; id: number } | undefined)[] } | null,
  jumpCancels: number[] = [],
) {
  const first = combo?.moves[0],
    second = combo?.moves.find((move) => move && move !== first);
  return Boolean(
    first?.id === 308 &&
    first.air &&
    second?.id === 412 &&
    !second.air &&
    second.frame >= first.frame &&
    jumpCancels.some((f) => f >= crushFrame && f <= first.frame),
  );
}
export function analyzeReplay(
  replay: import('../../../types/soku.d.ts').ParsedReplay,
  data: BattleData,
  matchLabel: string,
  finalFrame: number | undefined,
  {
    collectClips = true,
    macroCountsBySide,
    requireActionHooks = false,
    onBlocked623C,
  }: Record<string, any> = {},
) {
  const state = initialize(replay, data, {}),
    sides = state.players.map((p) => logSide(p.characterId));
  const comboObservers = [new ComboObserver(), new ComboObserver()] as const;
  const projectileOrigins = [new Map<number, number>(), new Map<number, number>()] as const;
  const hitEvents = new HitLandedEvents();
  let rs: Record<string, any>[] = [],
    neutral = neutralObserver([]),
    threat = false,
    active = false,
    frame: number,
    round: number,
    dx = 0,
    standoff = 0,
    contactThisFrame = false,
    firstFrame: number;
  const offensiveActions = new Map();
  function hasAttack(char: number, id: number) {
    const key = char * 2000 + id;
    if (!offensiveActions.has(key))
      offensiveActions.set(
        key,
        (moveSequences(data, char, id) ?? []).some((seq) =>
          seq.poses.some((p: Record<string, any>) => p.hitBoxes.length),
        ),
      );
    return offensiveActions.get(key);
  }
  const spellIds = state.players.map(
    (p) =>
      new Set(
        [...data.cardTable!(p.characterId)!]
          .filter(([, v]) => v.type === 2)
          .map(([id]) => 400 + id),
      ),
  );
  const clip = (
    s: Record<string, any>,
    key: string,
    start: number,
    end: number,
    summary: string,
    score = 1,
    spacing = dx,
  ) => {
    if (!collectClips) return;
    const row = {
      matchLabel,
      round,
      startFrame: Math.max(firstFrame, start),
      endFrame: end,
      spacingPx: Math.round(spacing),
      summary,
      score,
    };
    topClips((s.clips[key] ??= []), row);
  };
  function resolveMove(side: Side, origin?: Record<string, any>) {
    return origin?.handle != null ? rs[side].objects.get(origin.handle) : rs[side].move;
  }
  function recordContact(side: Side, move: Record<string, any>, type: any) {
    const s = rs[side],
      contact: Record<string, any> = { frame, type, move };
    s.contacts.push(contact);
    s.lastContact = frame;
    contactThisFrame = true;
    if (move) {
      move.first ??= contact;
      move[type]++;
      move.last = frame;
    }
    if (s.oki && frame > s.oki.start && frame <= s.oki.end && !s.oki.converted) {
      s.oki.converted = true;
      increment(sides[side].counts, 'okiConverted');
    }
    return contact;
  }
  function finishWindow(i: number) {
    const s = rs[i],
      w = s.window;
    if (!w) return;
    s.window = null;
    if (w.left < 15 && w.ticks < 15) return;
    if (w.cast?.dp) {
      s.dpWindows.push(w);
      return;
    }
    recordWindow(i, w);
  }
  function recordWindow(i: number, w: Record<string, any>) {
    const s = rs[i];
    const result = punishResult(w),
      key = w.char + '/' + w.id,
      row = sides[i];
    increment((row.punish[key] ??= {}), result);
    increment(row.counts, 'punishWindows');
    if (w.verified || w.hit) {
      const cast = w.cast ?? w;
      s.normalWindows.set(cast, Boolean(s.normalWindows.get(cast) || w.hit));
    }
    if (result === 'missedPassive') increment(row.counts, 'punishMiss');
    clip(row, 'punish.' + key, w.start, w.end, 'vs ' + key + ' ' + result, w.left, w.dx);
    if (result === 'missedPassive') {
      clip(
        row,
        'punishMiss',
        w.start,
        w.end,
        'vs ' + key + ' ' + result,
        w.end - w.start + 1,
        w.dx,
      );
      clip(
        row,
        'miss.' + key,
        w.start,
        w.end,
        'vs ' + key + ' ' + result,
        w.end - w.start + 1,
        w.dx,
      );
    }
  }
  const tap = {
    dispatch() {},
    airTech(context: { state: BattleState; data: BattleData }, player: PlayerState) {
      if (active && isAirTechAvailable(context, player))
        comboObservers[1 - player.id].airTechAvailable(frame);
    },
    action(n: any, p: PlayerState, id: number) {
      if (!active) return;
      const side = p.id,
        s = rs[side],
        r = sides[side],
        q = state.players[1 - side],
        old = p.actionId;
      comboObservers[1 - side].action(old, id);
      if (attack(old) && isHitOrKnockdownAction(id)) s.tradeStarter = { frame, actionId: old };
      if (id === old && id >= 600 && s.move?.id === id) return;
      if (old === 521 && s.move?.dp && s.move.dp.next == null) {
        s.move.dp.next = id;
        s.move.dp.end = frame;
        if ([602, 605].includes(id)) s.cancelCandidate = s.move.dp;
      }
      if (s.cancelCandidate && [602, 605].includes(old) && id !== old) s.cancelCandidate = null;
      const esc = normalEscapeAction(
        id,
        s.word,
        p.direction,
        p.inputData.movementCombination,
        s.oldWord,
      );
      if (esc && id !== old) s.escape.attempt(esc, frame);
      const bucket = stateBucket(old, q.actionId, p.positionY > 0);
      if (
        !forcedRebound(p.characterId, id) &&
        (attack(id) || id < 50 || (id >= 200 && id < 300) || id === 690)
      ) {
        increment((r.hist[bucket] ??= {}), id);
        if (collectClips) {
          const key = bucket + '.' + id,
            recent = s.recent.get(key) ?? [];
          while (recent.length && recent[0] < frame - 89) recent.shift();
          recent.push(frame);
          s.recent.set(key, recent);
          clip(
            r,
            'action.' + key,
            recent[0],
            frame,
            'Action ' + id + ' in ' + bucket,
            recent.length,
            dx,
          );
        }
        clip(
          r,
          'state.' + bucket,
          frame,
          frame,
          'Opportunity in ' + bucket + '; selected ' + id,
          1,
          dx,
        );
      }
      if (guard(old) && !guard(id)) {
        s.guardExit = frame;
        s.exits.push(frame);
        s.probeGap = true;
        const dp = rs[1 - side].move?.dp;
        if (onBlocked623C && dp?.blocked) dp.guardExit ??= frame;
      }
      if (guard(id) && !guard(old)) {
        increment(r.counts, 'guardSequences');
        clip(r, 'defense', frame, frame, 'Entered guard ' + id);
      }
      if (hj(id) && !hj(old))
        s.jumps.push({
          frame,
          motion28: frame - s.lastDown <= 12 && Boolean(s.word & 1) && !(s.word & 128),
        });
      if (s.move) s.move.end = frame;
      s.move = null;
      if (!attack(id)) return;
      if (!forcedRebound(p.characterId, id)) {
        neutral.attack(side);
        s.escape.ownAttack(frame);
        const oppMove = rs[1 - side].move;
        if (oppMove?.dp?.blocked) oppMove.dp.attempt = true;
      }
      const move: Record<string, any> = {
        id,
        frame,
        end: frame,
        dx,
        from: old,
        bucket,
        air: p.positionY > 0,
        hits: 0,
        blocks: 0,
        groundCrush: 0,
        airCrush: 0,
        prior: s.priorMoves.slice(-2),
        since: frame - s.lastContact,
        foe: q.actionId,
      };
      if (id >= 600) Object.assign(move, spellCast(id, q.actionId));
      if (p.characterId === 5 && id === 521)
        move.dp = {
          comboAtEntry: p.comboCount > 0 && q.actionId >= 50 && q.actionId < 150,
          passive: true,
          blocked: false,
          hitBeforeBlock: false,
          hit: false,
          attempt: false,
          paid: false,
        };
      if (p.characterId === 5 && id === 560) {
        const [a, b] = s.moves.slice(-2);
        if (
          a &&
          b &&
          [303, 311].includes(a.id) &&
          [300, 301].includes(b.id) &&
          b.frame - a.frame <= 45 &&
          frame - b.frame <= 45
        ) {
          const index = s.moves.length;
          increment(r.counts, 'sequence2A5A22B');
          if (s.previous2A5A22B?.index === index - 3 && a.frame - s.previous2A5A22B.frame <= 45)
            increment(r.counts, 'consecutive2A5A22B');
          s.previous2A5A22B = { index, frame };
          if (a.blocks && b.blocks) rs[1 - side].escape.openLoop(frame);
        }
      }
      if (p.characterId === 5 && [302, 304].includes(id))
        move.initialCover = hasCoverShot(state, side);
      s.move = move;
      s.moves.push(move);
      if (!forcedRebound(p.characterId, id)) s.priorMoves.push(id);
      if (s.window && !forcedRebound(p.characterId, id)) s.window.attempt = true;
    },
    spawn(n: any, o: Record<string, any>, parent: any) {
      if (!active) return;
      const s = rs[o.owner],
        source = resolveMove(o.owner, parent);
      if (source) {
        s.objects.set(o.handle, source);
        if (hasAttack(state.players[o.owner].characterId, o.actionId)) source.released = true;
      } else s.objects.delete(o.handle);
    },
    sequence(n: any, o: Record<string, any>, id: number) {
      if (!active || state.players[o.owner].characterId !== 5 || o.customData?.[2] !== 0) return;
      const s = rs[o.owner],
        m = s.lastWrite ?? s.move;
      if (id === 0) s.objects.delete(o.handle);
      else if (id === 6 && [602, 605].includes(s.move?.id)) s.objects.set(o.handle, s.move);
      else if (o.sequenceId === 0 && myon[m?.id] === id) {
        s.objects.set(o.handle, m);
        m.released = true;
      }
    },
    block(n: any, a: Record<string, any>, q: PlayerState) {
      if (!active) return;
      const i = a.owner ?? a.id;
      if (i === q.id) return;
      const move = resolveMove(i, a),
        s = rs[i],
        v = rs[q.id],
        row = sides[i];
      const c = recordContact(i, move, 'blocks');
      c.exit = v.guardExit;
      v.escape.block(frame);
      v.probeEscape = true;
      if (move?.dp && guard(q.actionId)) {
        const dp = move.dp;
        dp.firstBlock ??= frame;
        dp.lastBlock = frame;
        dp.blocked = true;
        if (onBlocked623C) dp.guardExit = null;
      }
      increment(sides[q.id].counts, 'blocks');
      if (v.pendingCrush && crush(q.actionId)) {
        c.crush = true;
        increment(
          row.counts,
          v.drain
            ? 'spiritDrainCrush'
            : a.handle === undefined && chargeKind(a.actionId, a.sequenceId)
              ? 'chargedInstantCrush'
              : 'otherInstantCrush',
        );
        if (move) {
          move[q.actionId === 145 ? 'airCrush' : 'groundCrush']++;
          if (a.handle === undefined && chargeKind(a.actionId, a.sequenceId))
            move[v.drain ? 'drainCrush' : 'instantCrush'] =
              (move[v.drain ? 'drainCrush' : 'instantCrush'] ?? 0) + 1;
        }
        if (move?.id === 560 && row.charId === 5) s.crush = { frame, move };
      }
      v.pendingCrush = v.drain = false;
    },
  };
  const step = stepper(state, data, {
    event(e) {
      if (e.kind === 'spawn') {
        const { manager, handle } = e.object;
        const id = e.spawner
          ? (rs[e.spawner.manager]?.objects.get(e.spawner.handle)?.id ??
            projectileOrigins[e.spawner.manager].get(e.spawner.handle))
          : e.actionId;
        if (id === undefined) projectileOrigins[manager].delete(handle);
        else projectileOrigins[manager].set(handle, id);
      }
      if (!active) return;
      const i = e.side,
        s = rs[i],
        other = rs[1 - i],
        r = sides[i],
        p = state.players[i],
        q = state.players[1 - i];
      if (e.kind === 'hit') {
        s.hitReceipt = {
          frame,
          victim: e.actionId,
          cast: other.move,
          defenderX: q.positionX,
          defenderY: q.positionY,
        };
      }
      if (e.kind === 'comboReset') {
        s.combo = null;
        comboObservers[i].finish();
      }
      if (e.kind === 'counterHit' || e.kind === 'comboHit') {
        const landed = hitEvents.observe(e);
        if (landed) {
          const handle = e.object?.handle;
          const source = e.object
            ? (resolveMove(i, e.object)?.id ??
              projectileOrigins[e.object.manager].get(e.object.handle))
            : undefined;
          const receipt = s.hitReceipt?.frame === frame ? s.hitReceipt : undefined;
          comboObservers[i].hit(landed, {
            starterActionId: attributedStarterAction(
              e.actionId,
              handle,
              source,
              s.tradeStarter?.frame === frame ? s.tradeStarter.actionId : undefined,
            ),
            defenderX: receipt?.defenderX ?? q.positionX,
            defenderY: receipt?.defenderY ?? q.positionY,
            frame,
            hits: e.hits,
            limit: comboLimit(q.realLimit),
          });
        }
      }
      if (e.kind === 'chip' && e.amount > 0) {
        const move = resolveMove(i, e.object);
        if (move) move.chip = (move.chip ?? 0) + e.amount;
      }
      if (e.kind === 'spiritBlocked') s.drain = e.amount > 0 || signed(p.spirit) < 0;
      if (e.kind === 'guardCrush') {
        s.pendingCrush = true;
        increment(r.counts, 'selfCrush');
      }
      if (e.kind === 'blockedContact') {
        s.pendingCrush = s.drain = false;
      }
      if (e.kind === 'borderEscape') {
        increment(r.counts, 'allBE');
        if (p.actionId === 220 && p.inputData.keyInput.horizontalAxis === 0) {
          increment(r.counts, 'BE');
          s.escape.attempt('2dd', frame);
          clip(r, 'BE', frame - 8, frame, '2DD border escape');
        }
      }
      if (e.kind === 'counterHit') increment(sides[1 - i].counts, 'counterTaken');
      if (
        e.kind === 'spiritSpent' &&
        e.amount > 0 &&
        e.actionId !== undefined &&
        e.actionId >= 400 &&
        e.actionId < 600
      ) {
        increment(r.counts, 'spends');
        if (signed(q.realLimit) >= 100) {
          increment(r.counts, 'waste');
          clip(r, 'waste', frame, frame, 'Limit 100 spirit spend ' + e.actionId, e.amount);
        }
        if (myon[e.actionId!] && s.move?.id === e.actionId) s.lastWrite = s.move;
      }
      if (e.kind !== 'comboHit' || e.amount <= 0) return;
      const move = resolveMove(i, e.object),
        c = recordContact(i, move, 'hits');
      s.hitTick ??= [];
      if (move) s.hitTick.push(move);
      increment(sides[1 - i].counts, 'hitsTaken', e.hits);
      const receipt = s.hitReceipt?.frame === frame ? s.hitReceipt : null;
      if (
        s.window &&
        receipt?.victim === s.window.id &&
        (!s.window.cast || receipt.cast === s.window.cast)
      )
        s.window.hit = true;
      const punishedDP =
        receipt?.victim === 521 && receipt.cast?.dp?.blocked ? receipt.cast.dp : null;
      if (punishedDP) punishedDP.hit = true;
      if (move?.dp && !move.dp.blocked) move.dp.hitBeforeBlock = true;
      s.hitReceipt = null;
      s.escape.hit(frame);
      other.escape.injured();
      if (!s.combo) {
        const id = move?.id ?? e.actionId;
        const starter =
          crush(q.actionId) || (s.crush && s.crush.frame === frame)
            ? 'guardCrush'
            : s.window?.hit && Math.max(s.window.left, s.window.ticks) >= 15
              ? 'punish'
              : move?.air
                ? 'air'
                : [300, 301, 303, 311, 330].includes(id)
                  ? '5A/2A'
                  : [305, 408, 418].includes(id)
                    ? '66A/dash'
                    : 'other';
        s.combo = { starter, hits: 0, damage: 0, limit: 0, start: frame, dx, moves: [] };
        s.combos.push(s.combo);
        if (s.crush && crush(q.actionId)) s.crush.move.conversion = s.combo;
      }
      if (onBlocked623C && punishedDP && !punishedDP.combo) {
        punishedDP.combo = s.combo;
        punishedDP.hitFrame = frame;
        punishedDP.hitAction = move?.id ?? e.actionId;
        punishedDP.priorHits = s.combo.hits;
        punishedDP.priorDamage = s.combo.damage;
      }
      s.combo.hits += e.hits;
      s.combo.damage += e.amount;
      s.combo.end = frame;
      s.combo.moves.push(move);
      s.combo.limit = Math.max(s.combo.limit, signed(q.realLimit));
      c.combo = s.combo;
    },
  });
  function endRound(censored = false) {
    if (!rs.length) return;
    neutral.end();
    for (const observer of comboObservers) observer.finish(true);
    for (let i = 0; i < 2; i++) {
      finishWindow(i);
      const s = rs[i],
        r = sides[i],
        c = r.counts;
      for (const m of rs[1 - i].moves) {
        if (!m.dp) continue;
        const dp = m.dp;
        dp.cancelCensored = Boolean(rs[1 - i].cancelCandidate === dp);
        const outcome = blocked623Outcome(dp);
        if (!outcome) continue;
        if (onBlocked623C) {
          onBlocked623C({
            defender: i,
            round,
            castFrame: m.frame,
            firstBlock: dp.firstBlock,
            lastBlock: dp.lastBlock,
            guardExit: dp.guardExit ?? null,
            castEnd: dp.end ?? null,
            nextAction: dp.next ?? null,
            paid: dp.paid,
            outcome,
            hitFrame: dp.hitFrame ?? null,
            hitAction: dp.hitAction ?? null,
            chainHits: dp.combo ? dp.combo.hits - dp.priorHits : 0,
            chainDamage: dp.combo ? dp.combo.damage - dp.priorDamage : 0,
            chainEnd: dp.combo?.end ?? null,
          });
        }
        if (outcome === 'cancelled' || outcome === 'censored') {
          increment(c, 'blocked623C' + (outcome === 'cancelled' ? 'Cancelled' : 'Censored'));
          continue;
        }
        increment(c, 'blocked623CWindows');
        if (dp.hit) increment(c, 'blocked623CHits');
        recordWindow(i, {
          id: 521,
          char: 5,
          start: dp.firstBlock,
          end: dp.end ?? frame,
          dx: m.dx,
          left: Math.max(0, (dp.end ?? frame) - dp.lastBlock),
          cast: m,
          verified: true,
          hit: dp.hit,
          attempt: dp.attempt,
          passive: dp.passive,
        });
      }
      for (const w of s.dpWindows) if (!blocked623Outcome(w.cast.dp)) recordWindow(i, w);
      for (const hit of s.normalWindows.values()) {
        increment(c, 'bigRecoveryWindows');
        if (hit) increment(c, 'bigRecoveryHits');
      }
      if (s.move) s.move.end = frame;
      for (const m of s.moves) {
        const ex = (key: string, msg: any, score = 1) =>
          clip(r, key, m.frame, Math.max(m.end, m.last ?? 0), msg, score, m.dx);
        // Startup interruptions, clone installations and forced recovery have no whiffing strike.
        const pressureAttempt =
          (m.active || m.released || m.first) &&
          !forcedRebound(r.charId, m.id) &&
          !(r.charId === 5 && [602, 605].includes(m.id));
        if (pressureAttempt && !m.first && m.since <= 30) {
          const key = whiffKey(...[m.prior.at(-2), m.prior.at(-1), m.id, m.dx]);
          increment(r.clusters, key);
          increment(c, 'midWhiffs');
          ex('midWhiffs', key, m.dx);
          ex('cluster.' + key, key, m.dx);
        }
        if (pressureAttempt && m.since <= 30) increment(c, 'midStarts');
        if (m.charge) {
          const k = m.charge;
          increment(c, k);
          const miss = !m.first && !m.initialCover && !m.commitCover;
          if (!m.initialCover && !m.commitCover) increment(c, k + 'Uncovered');
          if (miss) increment(c, k + 'Miss');
          if (m.hits && !stunned(m.foe)) increment(c, k + 'RawHit');
          increment(c, k + 'Instant', m.instantCrush ?? 0);
          increment(c, k + 'Drain', m.drainCrush ?? 0);
          ex(
            k,
            k + ' ' + (miss ? 'uncovered whiff' : m.hits ? 'hit' : m.first ? 'blocked' : 'whiff'),
            miss ? m.dx : 1,
          );
        }
        if (r.charId === 5 && (b236(m.id) || c236(m.id))) {
          increment(c, 'casts' + m.id);
          increment(c, b236(m.id) ? 'all236B' : 'all236C');
          ex('casts' + m.id, 'Cast ' + m.id);
          if (c236(m.id)) ex('all236C', '236C action ' + m.id);
        }
        if (r.charId === 5 && m.id === 560 && m.groundCrush + m.airCrush) {
          increment(c, 'crush22', m.groundCrush + m.airCrush);
          const combo = m.conversion;
          increment(c, 'conv22', Number(Boolean(combo)));
          increment(c, 'damage22', combo?.damage ?? 0);
          const route = exactCrushRoute(m.lastCrush, combo, s.jumpCancels);
          increment(c, 'route22', Number(Boolean(route)));
          ex(
            'crush22',
            '22B crush ' + (route ? 'HJC j.2A → 2C' : combo ? 'other conversion' : 'dropped'),
            route ? 0 : 1,
          );
        }
        if (spellIds[i].has(m.id) && !(r.charId === 5 && [602, 605].includes(m.id))) {
          if (r.charId !== 5 && !m.hits && !m.blocks && !m.released && !hasAttack(r.charId, m.id)) {
            increment(c, 'unclassifiedSpell.' + m.id);
            continue;
          }
          const k = 'spell' + m.id,
            tab = (r.spellTables[m.id] ??= {});
          for (const key of [k, 'attackSpell']) {
            increment(c, key);
            increment(c, key + 'Confirm', Number(m.confirm));
            increment(c, key + 'Raw', Number(!m.confirm));
            const outcome = m.trueHit
              ? 'Hit'
              : m.groundCrush + m.airCrush
                ? 'Crush'
                : m.blocks
                  ? 'Blocked'
                  : m.hits
                    ? 'DamageOnly'
                    : 'Whiff';
            increment(c, key + outcome);
            if (outcome === 'Blocked') increment(c, key + (m.chip ? 'ChipOnly' : 'EmptyBlock'));
            increment(c, key + 'GroundCrush', m.groundCrush);
            increment(c, key + 'AirCrush', m.airCrush);
            if (key === k) increment(tab, (m.confirm ? 'confirm' : 'raw') + outcome);
            ex(
              key,
              (m.confirm ? 'confirmed ' : 'raw ') + m.id + ' ' + outcome,
              outcome === 'Whiff' ? 3 : outcome === 'Blocked' ? 2 : 1,
            );
          }
        }
      }
      for (const combo of s.combos) {
        increment(c, 'combos');
        increment(c, combo.hits === 1 ? 'singles' : 'multi');
        const victim = state.players[1 - i];
        if (
          censored &&
          s.combo === combo &&
          victim.hp > 0 &&
          victim.actionId >= 50 &&
          victim.actionId < 150
        )
          increment(c, 'censoredCombos');
        else {
          increment(c, 'normalCombos');
          increment(c, 'normalMulti', Number(combo.hits >= 2));
          increment(c, 'comboDamageTotal', combo.damage);
          if (combo.hits >= 2) increment(c, 'multiDamageTotal', combo.damage);
        }
        increment(c, 'limitCombos', Number(combo.limit >= 100));
        increment(c, 'starter.' + combo.starter);
        increment(c, 'damage.' + combo.starter, combo.damage);
        clip(
          r,
          'singles',
          combo.start,
          combo.end,
          combo.starter + ' ' + combo.hits + ' hit(s)',
          combo.hits === 1 ? 2 : 1,
          combo.dx,
        );
      }
      let prev: Record<string, any> | undefined;
      for (const contact of s.contacts) {
        const m = contact.move;
        if (
          prev?.type === 'blocks' &&
          m &&
          m !== prev.move &&
          m.frame - prev.frame <= 30 &&
          m.frame >= prev.move?.frame
        ) {
          const exit = rs[1 - i].exits.find((f: number) => f >= prev!.frame && f <= contact.frame);
          const gap = exit === undefined ? 0 : Math.max(0, contact.frame - exit);
          const group = gapBucket(gap);
          increment(c, 'links');
          increment(c, 'gap.' + group);
          clip(
            r,
            'pressure',
            prev.frame,
            contact.frame,
            m.id + ' ' + group + ' ' + gap + 'f',
            gap,
            m.dx,
          );
          if (r.charId === 5 && b236(m.id)) {
            const key = '236B';
            increment(c, key + 'Links');
            increment(c, key + 'Gap', Number(gap > 0));
            clip(r, key, prev.frame, contact.frame, key + ' gap ' + gap + 'f', gap, m.dx);
          }
        }
        prev = contact;
      }
      if (r.charId === 5)
        for (const [index, m] of s.moves.entries()) {
          const next = s.moves[index + 1];
          if (m.id !== 307 || !m.blocks || next?.id !== 415) continue;
          const block = s.contacts.findLast(
            (e: Record<string, any>) =>
              e.move === m && e.type === 'blocks' && e.frame <= next.frame,
          );
          if (!block || next.frame - block.frame > 45) continue;
          increment(c, 'airLinkAttempts');
          if (!next.first) {
            increment(c, 'airLinkWhiffs');
            continue;
          }
          const gap = rs[1 - i].exits.some((f: number) => f >= block.frame && f < next.first.frame);
          increment(c, 'airLinkLinks');
          increment(c, 'airLinkGap', Number(gap));
          clip(
            r,
            'airLink',
            block.frame,
            next.first.frame,
            'Guarded j.6A → j.6C ' + (gap ? 'gapped' : 'gapless'),
            gap ? 2 : 1,
            m.dx,
          );
        }
      // Each guard exit supplies one opportunity if eight free frames follow.
      for (const exit of s.exits) {
        const incoming = rs[1 - i].contacts.find((x: Record<string, any>) => x.frame >= exit);
        if ((incoming?.frame ?? frame) - exit < 8) continue;
        increment(c, 'hjGaps');
        const jump = s.jumps.find(
          (j: Record<string, any>) =>
            j.frame >= exit && j.frame < Math.min(exit + 30, incoming?.frame ?? frame + 1),
        );
        increment(c, 'hjEscapes', Number(Boolean(jump)));
        increment(c, 'hj28', Number(Boolean(jump?.motion28)));
        clip(
          r,
          'hjEscapes',
          exit,
          jump?.frame ?? exit + 7,
          jump
            ? jump.motion28
              ? 'Post-guard 28 HJ'
              : 'Post-guard HJ'
            : 'Post-guard gap without HJ',
          jump ? 0 : 1,
        );
      }
    }
    rs = [];
  }
  globalThis.pressureTap = tap;
  try {
    while (
      finalFrame == null
        ? state.inputIndex < replay.frameCount && state.matchState !== 5
        : state.frame < finalFrame
    ) {
      assert.ok(state.frame < replay.frameCount + 10000, 'Stalled replay');
      active = state.matchState === fighting;
      frame = state.frame + 1;
      hitEvents.startFrame();
      const index = state.inputIndex;
      if (active) {
        if (!rs.length) {
          round = state.currentRound;
          firstFrame = frame;
          rs = sides.map((r) => roundState(r.counts));
          neutral = neutralObserver(sides.map((r) => r.counts));
          standoff = 0;
        }
        const [a, b] = state.players;
        dx = Math.abs(a.positionX - b.positionX);
        contactThisFrame = false;
        threat = state.objectManagers.some((manager, i) =>
          manager.order.some((h) => {
            const o = manager.slots[h & 65535],
              q = state.players[1 - i];
            if (
              !o ||
              o.collisionLimit <= 0 ||
              o.collisionType === 3 ||
              Math.abs(o.positionX - q.positionX) > 220 ||
              Math.abs(o.positionY - q.positionY) > 130
            )
              return false;
            const seq = (moveSequences(data, state.players[i].characterId, o.actionId) ?? [])[
              o.sequenceId
            ];
            return Boolean(seq?.poses[o.poseId]?.hitBoxes.length);
          }),
        );
        for (const i of [0, 1] as const) {
          const p = state.players[i];
          const q = state.players[1 - i],
            s = rs[i],
            foe = rs[1 - i],
            r = sides[i],
            c = r.counts;
          r.frames++;
          s.oldHP = p.hp;
          s.oldFoeHP = q.hp;
          s.oldAction = p.actionId;
          s.oldUsed = p.hand.used.length;
          s.oldX = p.positionX;
          s.oldY = p.positionY;
          s.oldWord = p.prevWord;
          s.word = (i ? replay.player2 : replay.player1).inputWords[index] ?? 0;
          if (s.word & 2) s.lastDown = frame;
          if (freeInputFrame(p)) {
            increment(c, 'freeInputFrames');
            if (passiveInput(s.word, p.direction)) increment(c, 'passiveInput');
          }
          if (foe.move?.dp?.blocked)
            foe.move.dp.passive &&= (p.actionId <= 5 && p.actionId !== 4) || guard(p.actionId);
          if (s.probeEscape && !p.hitstop) {
            s.probeEscape = false;
            if (
              s.escape.needs('2dd') &&
              p.actionId >= 150 &&
              p.actionId <= 157 &&
              escapeBranch('2dd', state, data, replay, i)
            )
              s.escape.eligible('2dd');
          }
          if (s.probeGap && !p.hitstop) {
            s.probeGap = false;
            for (const kind of ['28', '6D'])
              if (s.escape.needs(kind) && escapeBranch(kind, state, data, replay, i))
                s.escape.eligible(kind);
          }
          if (p.actionId === 5) increment(c, 'backwalk');
          if (p.actionId === 214) increment(c, 'flight');
          if (p.hand.cards.length === 5 && p.actionId <= 5) increment(c, 'capIdle');
          if (p.hand.cards.length === 5) increment(c, 'capFrames');
          if (s.window && (q.actionId !== s.window.id || s.window.cast !== foe.move || !near(p, q)))
            finishWindow(i);
          if (attack(q.actionId) && !q.hitstop) {
            const poses = (moveSequences(data, q.characterId, q.actionId) ?? [])[q.sequenceId]
              ?.poses;
            const pose = poses?.[q.poseId];
            if (pose?.hitBoxes.length && foe.move) foe.move.active = true;
            const released =
              foe.move?.active ||
              foe.move?.released ||
              (q.characterId === 6 &&
                (q.actionId === 564 || (q.actionId === 560 && q.sequenceId === 5)));
            const left = recoveryLeft(poses, q.poseId, q.poseFrame, released);
            if (s.window && left <= 0) finishWindow(i);
            if (
              !s.window &&
              near(p, q) &&
              left > 0 &&
              !(stunned(p.actionId) || guard(p.actionId) || crush(p.actionId))
            ) {
              s.window = {
                id: q.actionId,
                char: q.characterId,
                start: frame,
                end: frame,
                left,
                dx,
                passive: true,
                ticks: 0,
                cast: foe.move,
                verified:
                  left >= 15 &&
                  !foe.move?.dp?.blocked &&
                  punishBranch(state, data, replay, i, left),
              };
            }
            if (s.window) {
              s.window.ticks++;
              s.window.left = Math.max(s.window.left, left);
            }
          }
          if (s.window) {
            s.window.end = frame;
            s.window.passive &&= (p.actionId <= 5 && p.actionId !== 4) || guard(p.actionId);
            if (attack(p.actionId) && !forcedRebound(p.characterId, p.actionId)) {
              const pose = (moveSequences(data, p.characterId, p.actionId) ?? [])[p.sequenceId]
                ?.poses[p.poseId];
              s.window.attempt ||= Boolean(pose?.hitBoxes.length);
            }
          }
        }
      }
      step(replay.player1.inputWords[index] ?? 0, replay.player2.inputWords[index] ?? 0);
      if (!active) continue;
      neutral.frame(
        frame,
        state.players.map((p, i) => ({
          x: p.positionX,
          y: p.positionY,
          approached: (p.positionX - rs[i].oldX) * Math.sign(rs[1 - i].oldX - rs[i].oldX) > 0.5,
        })),
        rs.map((s) => s.oldAction),
        threat,
        contactThisFrame,
      );
      standoff = !contactThisFrame && dx >= 200 && dx <= 600 ? standoff + 1 : 0;
      for (const i of [0, 1] as const) {
        const p = state.players[i];
        const q = state.players[1 - i],
          s = rs[i],
          r = sides[i],
          c = r.counts,
          m = s.move;
        s.escape.frame(frame, p.actionId);
        if (
          s.cancelCandidate &&
          p.hand.used.length > s.oldUsed &&
          p.hand.used.slice(s.oldUsed).includes(s.cancelCandidate.next - 400)
        )
          s.cancelCandidate.paid = true;
        if (s.hitTick) {
          if (stunned(q.actionId) || (down(q.actionId) && q.actionId <= 89))
            for (const move of s.hitTick) move.trueHit = true;
          s.hitTick = null;
        }
        if (s.combo) s.combo.limit = Math.max(s.combo.limit, signed(q.realLimit));
        comboObservers[i].frame(q.actionId, comboLimit(q.realLimit), q.hp);
        if (s.oki && frame === s.oki.end)
          clip(
            r,
            'oki',
            s.oki.start,
            frame,
            'Knockdown ' + (s.oki.converted ? 'converted' : 'no follow-up contact'),
            s.oki.converted ? 0 : 2,
          );
        if (standoff >= 90) {
          increment(c, 'standoff', standoff === 90 ? 90 : 1);
          if (standoff % 90 === 0)
            clip(r, 'standoff', frame - standoff + 1, frame, 'No contact at 200–600px', standoff);
        }
        if (s.oldAction !== p.actionId && [5, 214].includes(p.actionId))
          clip(
            r,
            p.actionId === 5 ? 'backwalk' : 'flight',
            frame,
            frame,
            'Entered movement ' + p.actionId,
          );
        if (p.hand.cards.length === 5 && p.actionId <= 5 && frame % 30 === 0)
          clip(r, 'capIdle', frame, frame, 'Idle with five cards');
        if (r.charId === 5 && m && !m.charge) {
          m.charge = chargeKind(p.actionId, p.sequenceId);
          if (m.charge) m.commitCover = hasCoverShot(state, i);
        }
        if (s.oldAction === 560 && hj(p.actionId)) (s.jumpCancels ??= []).push(frame);
        if (s.crush?.frame === frame) s.crush.move.lastCrush = frame;
        if (s.crush && !crush(q.actionId)) s.crush = null;
        if (down(q.actionId) && !down(rs[1 - i].oldAction) && q.hp > 0) {
          s.oki = { start: frame, end: frame + 90 };
          increment(c, 'oki');
          clip(r, 'oki', frame, frame, 'Knockdown opportunity');
        }
        if (r.charId === 5 && [602, 605].includes(p.actionId) && p.actionId !== s.oldAction) {
          s.clone = p.actionId;
          increment(c, 'clone' + s.clone);
          clip(r, 'clone' + s.clone, frame, frame, 'Clone cast ' + s.clone);
        }
        if (s.clone && cloneTimer(p) > 0) {
          increment(c, 'clone' + s.clone + 'Active');
          increment(c, 'clone' + s.clone + 'Net', s.oldFoeHP - q.hp - s.oldHP + p.hp);
        } else if (p.actionId !== s.clone) s.clone = null;
        if (p.hand.used.length > s.oldUsed) {
          const k = p.actionId === 690 ? 'skill54' : 'cast51';
          increment(c, k);
          clip(r, k, frame, frame, 'Card use ' + p.actionId);
        }
      }
      if (state.matchState !== fighting) endRound();
    }
    endRound(true);
    for (const i of [0, 1] as const) sides[i].comboOpportunities = comboObservers[i].opportunities;
    if (requireActionHooks)
      assert.ok(
        sides.every((side) => Object.keys(side.hist).length),
        'Coach action hooks missing: load combat-metrics before importing the engine in this process',
      );
    for (const [i, counts] of (macroCountsBySide ?? []).entries()) {
      if (!counts) continue;
      assert.ok(
        counts.length === 55 && counts.every((x: number) => Number.isSafeInteger(x) && x >= 0),
        'Invalid macro choice histogram',
      );
      sides[i].counts.policyDecisions = counts.reduce((n: any, x: any) => n + x, 0);
      sides[i].counts.totalDecisions = sides[i].counts.policyDecisions;
      sides[i].counts.passiveDecisions = counts[0] + counts[2] + counts[4];
    }
    return {
      matchLabel,
      score: state.players.map((p) => p.score),
      consumed: state.inputIndex,
      frames: state.frame,
      sides,
    };
  } finally {
    globalThis.pressureTap = null;
  }
}
export function analyzeBO3(
  batch: Record<string, any>,
  m: Record<string, any>,
  data: BattleData,
  label: string,
  options?: Record<string, any>,
) {
  assert.ok(m.inputPairs?.length && m.stop === 'match-complete');
  const replay: Record<string, any> = {
    postPlayer: 1,
    stageId: 14,
    musicId: 43,
    randomSeed: m.seed,
    frameCount: m.inputPairs.length,
  };
  for (const i of [0, 1] as const)
    replay['player' + (i + 1)] = {
      ...playerMetadata(batch.decks[i], i, [batch.p1Char, batch.oppChar][i]),
      inputWords: m.inputPairs.map((p: Record<string, any>) => p[i]),
    };
  const result = analyzeReplay(
    replay as import('../../../types/soku.d.ts').ParsedReplay,
    data,
    label,
    m.finalFrame,
    { macroCountsBySide: m.macroCounts?.length ? [m.macroCounts] : undefined, ...options },
  );
  assert.deepEqual(result.score, m.rounds.at(-1).score);
  assert.equal(result.consumed, replay.frameCount);
  assert.equal(result.sides[0].frames, m.fightingFrames);
  for (const [i, side] of result.sides.entries()) {
    const damage = i === 0 ? m.dmgDealt : m.dmgTaken;
    if (damage != null) {
      side.counts.damageDealt = damage;
      side.counts.rounds = m.rounds.length;
      side.counts.roundWins = result.score[i];
    }
  }
  return result;
}
