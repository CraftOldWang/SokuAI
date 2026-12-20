import { cardTarget } from './cards.ts';
import {
  ayaFollowup,
  ayaFollowups,
  submerged,
  submergedMove,
  leagueMoves,
} from './league-moves.ts';
import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
import { fromEgoWord } from '../../../battle/queries/index.ts';
import type { MacroPlan } from '../../../contracts/index.ts';
import { inRange, downed } from '../../mechanics/generic.ts';
import { DELAY_BUCKETS, MACRO_COUNT } from '../../vocabulary.ts';
import { extractBattleFacts, type PlannerFacts } from './facts.ts';
import { buildMoveTable, skillTarget, type MoveTable } from './move-table.ts';
import { motionAllowed } from './input.ts';
import { buildTimeline, type StaticTimeline, type PoseTick } from './timeline.ts';
import { normalWords as normal, motions, bufferedAirDash } from '../generic-input.ts';

const hold: MacroPlan = Object.freeze({ hold: true });
const border = [2, 6, 8, 4];
const fly = [6, 2, 10, 4, 8, 5, 1, 9];

function recipe(f: PlannerFacts, m: number) {
  const world = (w: number) => fromEgoWord(w, f.facing);
  let w = 0;
  if (m < 11) return [world([1, 9, 5][(m - 5) % 3] | (m >= 8 ? 128 : 0))];
  if (m <= 12) {
    const dir = world(m === 11 ? 8 : 4);
    if (!f.grounded) return [0, dir, 0, dir];
    w = dir | 128;
  } else if (m <= 20) w = world(fly[m - 13] | 128);
  else if (m <= 27) {
    if (m === 27) return [0];
    const face = f.grounded ? f.facing : Math.sign(f.relativeX) || f.facing;
    return [
      (face > 0 === (m === 25) ? 8 : 4) | (!(f.prevWord & 16) ? 16 : !(f.prevWord & 32) ? 32 : 128),
    ];
  } else if (m <= 39) w = world(normal[m - 28]);
  else if (m <= 42) {
    w = world(8 | (16 << (m - 40)));
    if (f.actionId !== 200) {
      const startup = leagueMoves[f.characterId]?.dashStart[m - 40] ?? 1;
      return [world(136), ...Array<number>(Math.max(0, startup - 1)).fill(world(8)), w];
    }
  } else if (m <= 50) {
    const [x, y, z] = motions[(m - 43) >> 1];
    return [world(x), world(y), world(z | (m % 2 ? 32 : 64))];
  } else if (m === 52) w = 256;
  else return [512 | (m === 54 ? f.prevWord & 14 || 2 : 0)];
  return w & f.prevWord & 1008 ? [0, w] : [w];
}

function target(f: PlannerFacts, t: MoveTable, tick: PoseTick, m: number, offset: number) {
  const { lock, high, cancel, grounded: ground, released, sequence } = tick;
  const id = released ? 0 : f.actionId;
  const contact = id < 300 || tick.contact;
  const c = f.characterId;
  const turned = tick.turned;
  if (
    turned &&
    (m < 43 || f.actionId === 214) &&
    [6, 7, 9, 10, 11, 12, 29, 31, 32, 36, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48].includes(m)
  )
    return 0;
  if (inRange(id, 50, 149) && !ground) {
    if (m >= 43 && m <= 50 && id === 70 && (f.sequenceId > 0 || f.currentFrame >= 16)) return 0;
    if (
      !f.untech &&
      tick.tech &&
      f.realLimit < 100 &&
      ((m >= 13 && m <= 20 && m !== 14 && m !== 19) || [32, 39, 36].includes(m))
    )
      return 0;
  }
  if (m >= 25 && m <= 27) {
    if (f.grounded && downed(id))
      return m === 27
        ? f.techChoice === 1 || f.techChoice === 2
          ? 0
          : 199
        : f.weather !== 15
          ? 197 + m - 25
          : 0;
    return m < 27 && !ground && inRange(id, 50, 149) && !f.untech && f.realLimit < 100 && tick.tech
      ? 180 + m - 25
      : 0;
  }
  if (!cancel && !high) return 0;
  if (m >= 5 && m <= 10) {
    if (!ground) return 0;
    if (id === 200 && sequence === 1) return m === 8 || m === 9 ? m + 203 : 0;
    if (m < 8) {
      // Neutral, down, up within twenty samples is a high jump.
      if (id === 1 && f.history.slice(-19).includes(0)) return 0;
      return lock === 0 && id < 50 ? m + 1 : 0;
    }
    return high || (contact && lock <= 9) ? m + 200 : 0;
  }
  if (m <= 20) {
    if (!contact) return 0;
    if (ground) {
      if (m > 12) return 0;
      return m === 11 ? (id !== 204 && lock <= 5 ? 200 : 0) : lock <= 5 || high ? 201 : 0;
    }
    if (tick.lowRise || f.airDashCount >= (f.weather === 10 ? 3 : 2) || (lock > 5 && !high))
      return 0;
    // 诹访子向下飞行会进入 218/219，当前飞行宏只接收 214。
    if (m >= 13) return leagueMoves[c]?.downFlight === false && m <= 15 ? 0 : 214;
    const dash = m + 191;
    return id === dash && sequence < 2 ? 0 : dash;
  }
  if (!cancel || f.attackLock) return 0;
  if (ayaFollowup(c, id, sequence)) {
    const follow = ayaFollowups.find((x) => x.macro === m);
    if (follow)
      return f.sequenceId === sequence &&
        f.currentFrame + offset >= 8 &&
        f.ayaFollowupLevel >= follow.level &&
        f.ayaFollowupLevel < 128 &&
        t.ids[554]
        ? 554
        : 0;
  }
  if (m === 51 || m === 54) return contact ? cardTarget(f, t, tick, m) : 0;
  if (m >= 34 && m <= 39 && tick.spirit < 200) return 0;
  if (m >= 43) {
    if (f.skillLock || tick.spirit < 200 || !contact) return 0;
    const move = skillTarget(f, t, m, f.grounded);
    if (!move || (ground !== f.grounded && move !== skillTarget(f, t, m, ground))) return 0;
    const slot = t.slots[(m - 43) >> 1];
    return lock <= 50 || (id >= 500 && !f.usedSkills[slot]) ? move : 0;
  }
  if (ground !== f.grounded) return 0;
  if (c === 19 && id === 200 && (m < 40 || sequence !== 1)) return 0;
  if (c === 19 && ground && m < 40 && submerged(id, f.currentFrame + offset)) {
    const move = submergedMove(m, 0);
    return contact && lock <= (t.locks[move] ?? -1) ? move : 0;
  }
  let move = (ground ? t.ground : t.air)[m - 28];
  if (c === 5 && ground && m === 30 && Math.abs(f.relativeX + f.relativeSpeedX * offset) > 80)
    move = 311;
  if (!move) return 0;
  if (m >= 40) return ground ? move : 0;
  if (!contact) return 0;
  if (
    id === 200 &&
    ground &&
    sequence === 1 &&
    (c === 13 || f.techChoice >= 5) &&
    [28, 29, 30, 34, 35, 37, 38].includes(m)
  )
    return move;
  // Remilia chains j.A into 325 on contact, including during hitstop
  // once the delay has advanced to an actionable frame.
  if (m === 28 && !ground && c === 6 && id === 306 && t.ids[325]) return 325;
  if (m === 28 && ground) {
    const chain = id === 300 ? 320 : inRange(id, 320, 328) ? id + 1 : 0;
    if (chain && t.locks[chain] !== undefined) return chain;
    if (
      Math.abs(f.relativeX + f.relativeSpeedX * offset) > t.farNormalDistance &&
      t.locks[301] !== undefined
    )
      move = 301;
  }
  return lock <= (t.locks[move] ?? -1) || (id === move && move === 330 && c !== 7 && c !== 13)
    ? move
    : 0;
}

export function planGenericStatic(f: PlannerFacts, t: MoveTable, timeline: StaticTimeline) {
  if (f.characterId !== t.characterId) throw Error('Static macro character mismatch');
  const macroMask = new Uint8Array(MACRO_COUNT),
    delayMask = new Uint16Array(MACRO_COUNT);
  const plans = new Array<(MacroPlan | undefined)[] | undefined>(MACRO_COUNT);
  const result = { macroMask, delayMask, plans, legalMacroCount: 0, isCancelContext: false };
  function add(m: number, b: number, plan: MacroPlan, delayed = false) {
    if (!macroMask[m]) {
      macroMask[m] = 1;
      result.legalMacroCount++;
    }
    delayMask[m] |= 1 << b;
    (plans[m] ??= [])[b] = plan;
    result.isCancelContext ||= delayed;
  }
  add(0, 0, hold);
  if (!f.fighting) return result;
  const { ticks, freeze, wake } = timeline;
  const id = f.actionId,
    cancel = inRange(id, 300, 599),
    guard = inRange(id, 150, 166),
    ground = f.grounded;
  if (f.charge) add(53, 0, hold);
  if (f.handSize > 1 && !f.cardLocked && id <= 599 && freeze === 0) {
    const words = recipe(f, 52);
    add(52, 0, { words, wait: 0, elapsed: words.length, expected: id });
  }
  if (cancel && !f.poseCancellable && !f.highJumpCancellable && f.poseFrame + 2 < f.poseDuration)
    return result;
  const free = id <= 5 || id === 9;
  if (ground && free) {
    add(1, 0, hold);
    add(3, 0, hold);
  }
  if (free || guard || inRange(id, 6, 9) || inRange(id, 180, 299)) {
    add(2, 0, hold);
    add(4, 0, hold);
  }
  if (id === 200) add(11, 0, hold);
  if (id === 214 && f.sequenceId < 5 && f.spirit > 0)
    for (let m = 13; m <= 20; m++) add(m, 0, hold);
  const low = f.prevWord & 2 || inRange(id, 154, 157) || id >= 163;
  const guardWord = ((Math.sign(f.relativeX) || f.facing) > 0 ? 4 : 8) | (low ? 2 : 0);
  if (
    inRange(id, 150, 158) &&
    !f.borderLocked &&
    !inRange(f.opponentAction, 600, 689) &&
    (f.maxSpirit >= 200 || f.weather === 0)
  ) {
    for (let b = 0; b < DELAY_BUCKETS.length; b++) {
      const offset = DELAY_BUCKETS[b],
        wait = offset ? offset + freeze : 0;
      const held = !wait && !!(f.prevWord & 128);
      const pressed = f.history.slice(-Math.max(1, 14 - wait)).some((x) => (x & 240) === 128);
      const prefix = pressed && !held ? [] : held ? [guardWord] : [128 | guardWord, guardWord];
      const end = offset + prefix.length - (wait ? 0 : freeze);
      if (end < 0 || !ticks[end] || ticks[end].released) continue;
      for (let m = ground ? 21 : 23; m <= 24; m++) {
        const words = [...prefix, 128 | fromEgoWord(border[m - 21], f.facing)];
        const expected = ground ? [220, 222, 223, 224][m - 21] : m === 23 ? 226 : 225;
        add(
          m,
          b,
          { words, wait, waitWord: guardWord, elapsed: wait + words.length, expected },
          true,
        );
      }
    }
  }
  for (let m = 5; m < MACRO_COUNT; m++) {
    if (macroMask[m] || m === 52 || m === 53 || inRange(m, 21, 24)) continue;
    if (
      (m <= 10 && !ground) ||
      (inRange(m, 13, 20) && ground) ||
      (inRange(m, 25, 27) && !inRange(id, 50, 149)) ||
      (m === 51 && f.card < 0) ||
      (m === 54 && !inRange(f.card, 100, 199))
    )
      continue;
    const base = recipe(f, m);
    const guardJump = guard && inRange(m, 8, 10),
      delayed = cancel || guardJump;
    for (let b = 0; b < (delayed ? DELAY_BUCKETS.length : 1); b++) {
      const offset = DELAY_BUCKETS[b];
      if (offset && ticks[offset - 1]?.released) continue;
      const wait = offset ? offset + freeze : 0;
      const immediate = offset - (wait ? 0 : freeze);
      let words = base;
      const bufferedAttack =
        !wait &&
        inRange(m, 28, 42) &&
        base.length === 2 &&
        base[0] === 0 &&
        f.bufferTimer > 0 &&
        base[1] & f.buffered & 112;
      const bufferedDash =
        !ground && inRange(m, 11, 12) && bufferedAirDash(f.history, base[1], wait);
      if (
        (bufferedAttack || bufferedDash) &&
        ticks[immediate] &&
        target(f, t, ticks[immediate], m, immediate)
      )
        words = [base[1]];
      const index = offset + words.length - 1 - (wait ? 0 : freeze);
      const tick = ticks[index];
      if (!tick) continue;
      if (!ground && tick.grounded && inRange(id, 50, 149)) continue;
      if (
        inRange(m, 11, 12) &&
        words.length === 4 &&
        !motionAllowed(f, t, m, words, wait, tick.lock, (j) => {
          const earlier = ticks[index - 3 + j];
          return !!earlier && !!target(f, t, earlier, m, index - 3 + j);
        })
      )
        continue;
      if (m >= 40 && m <= 42 && id !== 200) {
        const first = ticks[index - words.length + 1];
        if (!first?.cancel || first.lock > 5 || !first.grounded || first.turned) continue;
      }
      if (tick.contactTick >= offset && tick.contactTick >= 0 && !tick.released) continue;
      // A landing can turn the fighter before a directional motion finishes.
      if (inRange(m, 43, 48) && tick.turned && ticks[index - 1]?.turned) continue;
      const expected = target(f, t, tick, m, index);
      if (expected && inRange(m, 43, 50) && !motionAllowed(f, t, m, words, wait, tick.lock))
        continue;
      if (!expected) continue;
      const elapsed = wait + (inRange(m, 25, 27) && ground ? wake + freeze : words.length);
      add(
        m,
        b,
        {
          words,
          wait,
          elapsed,
          expected,
          ids: t.ids[expected],
          ...(guardJump && wait ? { waitWord: guardWord } : {}),
        },
        delayed,
      );
    }
  }
  return result;
}
export function genericStaticMask(state: BattleState, side: Side, data: BattleData) {
  const f = extractBattleFacts(state, side, data);
  return planGenericStatic(f, buildMoveTable(data, f.characterId), buildTimeline(f, data));
}
