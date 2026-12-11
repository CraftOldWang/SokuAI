// 链路 4 · 妖梦宏动作。extractMacroMasks 从当前帧筛选可执行的宏及延迟，hasMacroDecision 判定是否询问策略。
// createMacroExecutor 将选择还原为逐帧输入，并按引擎实际接受的动作或换牌信号记录结果。
import { youmuReplayPlan } from './macro-timeline.mjs';
import { deliveryAllowed, MYON_FEATURES, writeMyonFeatures } from './myon.mjs';
import { loadDefaultMacroMatchData } from './macro-match-data.mjs';
import {
  canCycleCardNow,
  canScheduleCardCycle,
  MACRO_V4_CARD_DIM,
  writeMacroV4CardFeatures,
} from './features.mjs';
import { advance } from '../battle/engine.mjs';
import { cloneYoumuTrainingFrame } from '../battle/advance-frame.mjs';
import { cloneForecastFrame, forecastTimeline } from './generic-macro-timeline.mjs';
import {
  Ca as onGround,
  Ha as fighting,
  W as timeStop,
  y as readPlayerI16,
  ba as weatherOffset,
} from '../battle/game-rules.mjs';

import {
  MACRO_NAMES,
  MACRO_COUNT,
  MACRO_OUTCOME,
  DELAY_BUCKETS,
  DELAY_COUNT,
  DEFAULT_HOLD_CADENCE,
  MACRO_EXTRA_DIM,
  CARD_ONLY_CADENCE,
} from './macro-vocabulary.mjs';
export {
  MACRO_NAMES,
  MACRO_COUNT,
  DELAY_BUCKETS,
  DELAY_COUNT,
  DEFAULT_HOLD_CADENCE,
  MACRO_EXTRA_DIM,
  CARD_ONLY_CADENCE,
};

const defaultData = await loadDefaultMacroMatchData();
const DOWN = 2,
  BACK = 4,
  FORWARD = 8,
  A = 16,
  B = 32,
  C = 64,
  D = 128,
  AB = 256,
  BC = 512;
const PAD = [0, 6, 2, 10, 4, 0, 8, 5, 1, 9];
const FLY = [6, 2, 10, 4, 8, 5, 1, 9];
const JUMP = [1, 9, 5];
const BE_WORD = [DOWN, DOWN | BACK, FORWARD, BACK];
// 表项是引擎 actionId。例如宏 A（28）在地面对应 300、空中对应 306；A 连段还要查 CHAIN。
const BE_GROUND = [220, 222, 223, 224];
const GROUND_NORMAL = [300, 330, 303, 304, 302, 0, 400, 402, 401, 410, 412, 411];
const AIR_NORMAL = [306, 0, 308, 0, 307, 309, 404, 406, 0, 414, 416, 415];
const NORMAL_WORD = [
  A,
  BACK | A,
  DOWN | A,
  DOWN | FORWARD | A,
  FORWARD | A,
  1 | A,
  B,
  DOWN | B,
  FORWARD | B,
  C,
  DOWN | C,
  FORWARD | C,
];
const CHAIN = { 300: 320, 320: 321, 321: 322, 322: 323 };
const DASH_ATTACK = [305, 408, 418];
const SKILL_BASE = [500, 520, 540, 560];
const MOTION = [
  [2, 3, 6],
  [6, 2, 3],
  [2, 1, 4],
  [2, 5, 2],
];
const SPECIAL_PRIORITY = [1, 2, 0, 3];
const SPELL = {
  200: 600,
  201: 601,
  202: 602,
  203: 603,
  204: 604,
  205: 605,
  206: 606,
  207: 607,
  208: 608,
  212: 612,
};
const SYSTEM = {
  0: 695,
  1: 694,
  2: 691,
  3: 200,
  4: 691,
  5: 691,
  6: 691,
  7: 691,
  8: 697,
  9: 692,
  10: 691,
  11: 698,
  13: 696,
  14: 691,
  15: 693,
  16: 691,
  17: 691,
  18: 691,
  19: 691,
  20: 691,
};
const TIMELINE = 24;
// Named offsets from the ported Youmu and common player programs.
// 以下为角色 mem 的字节偏移。2000 记录受身选择，2036 是蓄力标志；short 按小端读取有符号 16 位值。
const TECH_CHOICE = 2000,
  CHARGE_LATCH = 2036,
  USED_SKILL = 2048,
  BORDER_LOCK = 2062;
const CARD_LOCK = 2102,
  PENNY_LATCH = 2108,
  ATTACK_LOCK = 2124,
  SKILL_LOCK = 1316;
const VAPOR_SHUFFLED = 1228;
const RELEASE_POSE = {
  400: 3,
  401: 4,
  402: 4,
  404: 4,
  406: 4,
  411: 5,
  412: 5,
  415: 4,
  500: 3,
  505: 6,
  506: 6,
  540: 4,
  541: 4,
  560: 5,
  561: 5,
};
const RELEASE_SEQUENCE = new Set([410, 414, 416, 565, 566, 570, 571, 572, 573]);
const GUARD = (id) => id >= 150 && id <= 166;
const HIT = (id) => id >= 50 && id < 150;
const GROUND_TECH = (id) => id === 97 || id === 98;
const SKILL = (id) => id >= 500 && id < 600;
const isJumpStartup = (id) =>
  (id >= 6 && id <= 8) || (id >= 208 && id <= 212) || id === 220 || id === 222;
const isHold = (id) => id <= 4 || id === 53;
const isFlight = (id) => id >= 13 && id <= 20;
const isSpecial = (id) => id >= 43 && id <= 50;
const isDashAttack = (id) => id >= 40 && id <= 42;
const byte = (p, offset) => p.mem?.[offset] ?? 0;
const short = (p, offset) => ((byte(p, offset) | (byte(p, offset + 1) << 8)) << 16) >> 16;
const moveWeather = (p) => short(p, weatherOffset);
function freeze(p, opp) {
  const spell = Math.max(0, short(opp, timeStop));
  // The last spell-stop tick also decrements self hitstop in end-of-frame timers.
  return p.hitstop + spell - Number(p.hitstop > 0 && spell > 0);
}

function world(word, facing) {
  return facing < 0 ? (word & ~12) | ((word & BACK) << 1) | ((word & FORWARD) >> 1) : word;
}

function away(p, opp) {
  return opp.positionX < p.positionX
    ? FORWARD
    : opp.positionX > p.positionX
      ? BACK
      : world(BACK, p.direction);
}

function fallback(p, opp) {
  return GUARD(p.actionId)
    ? away(p, opp) | ((p.actionId >= 154 && p.actionId <= 157) || p.actionId >= 163 ? DOWN : 0)
    : 0;
}

function skillVariant(p, slot) {
  return byte(p, 1708 + slot) >= 1 && byte(p, 1708 + slot) < 128
    ? 2
    : byte(p, 1704 + slot) >= 1 && byte(p, 1704 + slot) < 128
      ? 1
      : 0;
}

function chargeButton(p) {
  if (!byte(p, CHARGE_LATCH)) return 0;
  const id = p.actionId;
  const button =
    id < 300 || id >= 600 ? 0 : id < 400 ? A : id <= 408 ? B : id < 500 ? C : p.prevWord & (B | C);
  return button && (button & (button - 1)) === 0 && p.prevWord & button ? button : 0;
}

// 2036 is shared by several move initializers, including shots whose update
// never branches on it. Only expose a held button before a charge branch.
function meaningfulCharge(p) {
  const { actionId: id, sequenceId: sequence, poseId: pose } = p;
  if (id === 302 || id === 304)
    return sequence === 0 && pose < (id === 302 ? 4 : 5) ? chargeButton(p) : 0;
  if (id === 525 || id === 526) return sequence === 0 && pose < 7 ? chargeButton(p) : 0;
  if (id >= 550 && id <= 553) return sequence < 3 ? chargeButton(p) : 0;
  return 0;
}

function sequenceRing(data, action) {
  return data.actionSequences(5, action).sequences;
}

function moveLock(data, action) {
  return sequenceRing(data, action)?.[0]?.moveLock ?? -1;
}

function flagAge(ring, p, flag) {
  const poses = ring?.[p.sequenceId % ring.length]?.poses;
  if (!poses?.[p.poseId]?.[flag]) return 0;
  let age = p.poseFrame + 1;
  for (let i = p.poseId - 1; i >= 0 && poses[i][flag]; i--) age += poses[i].duration;
  return Math.min(age, 60) / 60;
}

// Per-perspective clock. Observe every engine frame, including forced spans and holds.
export function createCancelClock() {
  let frame,
    round,
    action,
    sequence,
    animation,
    age = null,
    frozen;
  return (state, side) => {
    const p = state.players[side];
    if (frame === state.frame && round === state.currentRound) return age ?? 0;
    if (
      round !== state.currentRound ||
      frame + 1 !== state.frame ||
      action !== p.actionId ||
      (sequence === p.sequenceId && animation > p.currentFrame)
    )
      age = null;
    if (p.actionId < 300 || p.actionId >= 700) age = null;
    else if (age !== null) age += Number(!frozen);
    else if (
      p.poseCancellable &&
      p.collisionType !== 0 &&
      p.collisionType !== 3 &&
      !short(p, ATTACK_LOCK) &&
      !freeze(p, state.players[1 - side])
    )
      age = 0;
    frame = state.frame;
    round = state.currentRound;
    action = p.actionId;
    sequence = p.sequenceId;
    animation = p.currentFrame;
    frozen = freeze(p, state.players[1 - side]) > 0;
    return age ?? 0;
  };
}

export function extractMacroExtraFeatures(
  state,
  side,
  { v5 = false, v4 = v5, v3 = v4, actionable = v3, data = defaultData, cancelContactAge = 0 } = {},
  out,
) {
  const p = state.players[side];
  const legacyDim = MACRO_EXTRA_DIM + (v3 ? MYON_FEATURES : 0);
  const result = out ?? new Float32Array(legacyDim + (v4 ? MACRO_V4_CARD_DIM : 0) + (v5 ? 4 : 0));
  if (out && v3) out.fill(0, MACRO_EXTRA_DIM, legacyDim);
  for (let slot = 0; slot < 4; slot++) {
    const variant = skillVariant(p, slot);
    result[slot] = variant / 2;
    result[slot + 4] = Math.min(4, byte(p, 1700 + 4 * variant + slot)) / 4;
  }
  const airLimit = moveWeather(p) === 10 ? 3 : 2;
  result[8] = Math.max(0, airLimit - p.airDashCount) / 3;
  result[9] = p.actionId === 214 ? Math.min(p.sequenceId + 1, 7) / 7 : 0;
  result[10] = (actionable ? meaningfulCharge(p) : chargeButton(p)) ? 1 : 0;
  const ring = p.actionId >= 300 ? sequenceRing(data, p.actionId) : undefined;
  result[11] = flagAge(ring, p, 'cancellable');
  result[12] = flagAge(ring, p, 'highJumpCancellable');
  result[13] = Math.min(1, freeze(p, state.players[1 - side]) / 60);
  result[14] = Math.min(1, (p.inputData?.bufferTimer ?? 0) / 10);
  result[15] = GROUND_TECH(p.actionId) ? short(p, TECH_CHOICE) / 2 : 0;
  if (v3) writeMyonFeatures(result, MACRO_EXTRA_DIM, state, side, data, cancelContactAge);
  if (v4) writeMacroV4CardFeatures(result, legacyDim, state, side);
  if (v5) {
    const cloneTimer = p.mem ? readPlayerI16(p, 2262) : 0;
    const active = cloneTimer > 0;
    result.set(
      [
        +active,
        Math.max(0, Math.min(1, cloneTimer / 600)),
        +(active && Boolean(p.mem?.[2264])),
        +(active || Boolean(p.mem?.[2257])),
      ],
      legacyDim + MACRO_V4_CARD_DIM,
    );
  }
  return result;
}

// The dispatcher changes a fresh dedicated AB press or physical A+B chord
// from 1 to 4 on receipt. An uneven A/B hold can carry a stale 4 forward.
export function didCycleHand(old, p) {
  if (old.hand.cards.length < 2 || p.inputData.keyInput.changeCard !== 4) return false;
  const { a, b, changeCard } = p.inputManager;
  const chord =
    p.simultaneousButtonsOff === 0
      ? Math.abs(a - b) < 2
        ? Math.min(a, b)
        : old.inputData.keyInput.changeCard
      : 0;
  return Math.max(changeCard, chord) === 1;
}

function canPlanCardCycle(state, side) {
  if (!canScheduleCardCycle(state, side)) return false;
  const p = state.players[side];
  // Keeping a charged A or B held can preserve the consumed chord's value.
  // Releasing the charge for a fresh edge would alter the move.
  return (
    p.simultaneousButtonsOff !== 0 ||
    p.inputData.keyInput.changeCard < 2 ||
    !(meaningfulCharge(p) & (A | B))
  );
}

function createScratch() {
  return {
    flags: new Uint8Array(TIMELINE),
    locks: new Int16Array(TIMELINE),
    poses: new Uint8Array(TIMELINE),
    sequences: new Uint16Array(TIMELINE),
    spirit: new Int16Array(TIMELINE),
    // A guard-held forecast can wait 180 wall frames during spell stop.
    words: new Uint16Array(5),
    accepted: new Int16Array(DELAY_COUNT),
    planWords: new Uint16Array(DELAY_COUNT * 5),
    lengths: new Uint8Array(DELAY_COUNT),
    expected: new Int16Array(DELAY_COUNT),
  };
}

const shared = createScratch();

// Predict the poses seen by input dispatch, which runs after animation update.
// Stop at an action ring exit. Live execution revalidates branch/landing changes.
// 最多前瞻 24 个动画更新，按输入判定时能见到的姿势记录取消标志、动作锁与剩余灵力。
function fillTimeline(ctx) {
  const { p, data, flags, locks, poses, sequences, spirit } = ctx;
  const ring = sequenceRing(data, p.actionId);
  flags.fill(0);
  if (!ring?.length) return 0;
  let sequence = p.sequenceId % ring.length;
  let pose = p.poseId;
  let frame = p.poseFrame;
  let availableSpirit = p.spirit;
  const releasePose = RELEASE_POSE[p.actionId];
  const releaseSequence = RELEASE_SEQUENCE.has(p.actionId);
  for (let index = 0; index < TIMELINE; index++) {
    const oldPose = ring[sequence].poses[pose];
    if (!oldPose) return index;
    // Phosphoric Slash charges at the start of the update, before X advances.
    if ((p.actionId === 510 || p.actionId === 511) && sequence === 0 && pose === 6 && frame === 0) {
      availableSpirit -= 200;
    }
    if (++frame >= oldPose.duration) {
      frame = 0;
      if (++pose === ring[sequence].poses.length) {
        pose = 0;
        if (!ring[sequence].isLoop && ++sequence === ring.length) return index;
        // Charged shots and several air normals change sequence on release or landing.
        // A delay offer never relies on a speculative later sequence for these moves.
        if (
          !ring[sequence].isLoop &&
          sequence !== p.sequenceId % ring.length &&
          (p.actionId === 302 ||
            p.actionId === 304 ||
            p.actionId === 305 ||
            p.actionId === 307 ||
            p.actionId === 308 ||
            p.actionId === 411 ||
            p.actionId === 540 ||
            p.actionId === 541)
        )
          return index;
      }
      if (
        (sequence === 0 && pose === releasePose) ||
        (releaseSequence && sequence === 1 && pose === 0)
      ) {
        availableSpirit -= 200;
      }
    }
    const current = ring[sequence].poses[pose];
    const engineFlags =
      index === 0 && p.framePoseId != null && frame !== 0
        ? (ring[sequence].poses[p.framePoseId] ?? current)
        : current;
    flags[index] =
      Number(engineFlags.cancellable) |
      (Number(engineFlags.highJumpCancellable) << 1) |
      (engineFlags.flags.flipVelocity ? 4 : 0);
    locks[index] = ring[sequence].actionLock;
    poses[index] = pose;
    sequences[index] = sequence;
    spirit[index] = Math.max(0, availableSpirit);
  }
  return TIMELINE;
}

function recoveryBoundary(p, ground) {
  const id = p.actionId;
  return (
    (p.poseId + 1 >= p.sequenceLength && p.poseFrame + 1 >= p.poseDuration && id > 3) ||
    (id === 214 && p.sequenceId > 0 && p.sequenceId < 5 && short(p, 2006) >= 10) ||
    (ground && id >= 300 && AIR_NORMAL.includes(id)) ||
    (!ground && canLandWithin(p, 1) && p.speedY < 0)
  );
}

function prepare(
  state,
  side,
  data,
  ctx,
  actionable = false,
  advanceOptions,
  v4 = false,
  defensePlanVersion = 2,
) {
  const p = state.players[side],
    opp = state.players[1 - side];
  ctx.p = p;
  ctx.side = side;
  ctx.opp = opp;
  ctx.state = state;
  ctx.data = data;
  ctx.advanceOptions = advanceOptions;
  ctx.id = p.actionId;
  ctx.ground = !!onGround(ctx, p);
  ctx.contact = p.collisionType !== 0 && p.collisionType !== 3;
  ctx.freeze = freeze(p, opp);
  ctx.weather = moveWeather(p);
  ctx.facing = p.direction;
  ctx.range = Math.abs(opp.positionX - p.positionX);
  ctx.front = opp.positionX === p.positionX ? p.direction : Math.sign(opp.positionX - p.positionX);
  ctx.guard = GUARD(ctx.id);
  ctx.free = ctx.id <= 5 || (ctx.id === 9 && !ctx.ground);
  ctx.cancel = ctx.id >= 300 && ctx.id < 600;
  ctx.fighting = state.matchState === fighting && p.hp > 0;
  ctx.charge = actionable ? meaningfulCharge(p) : chargeButton(p);
  ctx.actionable = actionable;
  ctx.v4 = v4;
  ctx.defensePlanVersion = defensePlanVersion;
  ctx.timeline = ctx.fighting ? fillTimeline(ctx) : 0;
  ctx.airMoves =
    p.airDashCount < (ctx.weather === 10 ? 3 : 2) && !(p.speedY > 0 && p.positionY <= 100);
  ctx.hand = p.hand.cards;
  ctx.card = ctx.hand[0]?.id ?? -1;
  ctx.affordable =
    ctx.card >= 0 &&
    (ctx.weather === 11 ||
      ctx.hand.length >= Math.max(1, ctx.hand[0].cost - (ctx.weather === 2 ? 1 : 0)));
  // Mountain Vapor replaces the hand before inputs on its opening tick.
  ctx.handStable = ctx.weather !== 11 || byte(p, VAPOR_SHUFFLED) !== 0;
  ctx.skillCard = ctx.card >= 100 && ctx.card <= 111;
  ctx.checkRecovery = actionable && ctx.fighting && !ctx.freeze && recoveryBoundary(p, ctx.ground);
  return ctx;
}

function canLandWithin(p, ticks) {
  return (
    ticks > 0 &&
    p.speedY <= 0 &&
    p.positionY + p.speedY * ticks - (Math.max(0, p.gravityY) * ticks * (ticks + 1)) / 2 <= 0
  );
}

function normalTarget(ctx, macro, lock, tick) {
  const { id, ground, data, p } = ctx;
  const i = macro - 28;
  let target = (ground ? GROUND_NORMAL : AIR_NORMAL)[i];
  if (!target || (!ground && canLandWithin(p, tick + 1))) return 0;
  if (i >= 6 && ctx.spirit[tick] < 200) return 0;
  if (id >= 300 && !ctx.contact) return 0;
  if (ground && macro === 28 && CHAIN[id] && ctx.contact) return CHAIN[id];
  if (ground && (macro === 28 || macro === 30) && ctx.range > (macro === 28 ? 90 : 80)) {
    const far = macro === 28 ? 301 : 311;
    if (lock <= moveLock(data, far) && (id < 300 || ctx.contact)) target = far;
  }
  if ((target === 303 && id === 303) || (target === 330 && id === 330)) return target;
  return lock <= moveLock(data, target) ? target : 0;
}

function specialTarget(ctx, macro, tick) {
  const { id, p, ground, data } = ctx;
  const lock = ctx.locks[tick];
  const slot = (macro - 43) >> 1;
  const c = (macro - 43) & 1;
  const variant = skillVariant(p, slot);
  if (ctx.spirit[tick] < 200 || (id >= 300 && !ctx.contact)) return 0;
  if (!ground && (slot !== 3 || variant !== 2)) return 0;
  if (slot === 0 && c && variant === 0) return 0;
  const base = SKILL_BASE[slot] + 5 * variant + (!ground ? 2 : 0);
  const target = base + c;
  const limit = moveLock(data, target === 551 ? 550 : target);
  return lock <= limit || (SKILL(id) && byte(p, USED_SKILL + slot) === 0) ? target : 0;
}

function cardTarget(ctx, macro, lock) {
  const { card, id, data, p, ground } = ctx;
  if (!ctx.handStable || !ctx.affordable || byte(p, CARD_LOCK) || (id >= 300 && !ctx.contact))
    return 0;
  if (macro === 54) return ground && ctx.skillCard && lock <= moveLock(data, 690) ? 690 : 0;
  if (card === 12) return id >= 150 && id <= 158 && !byte(p, PENNY_LATCH) && ground ? -12 : 0;
  if (ctx.skillCard && lock <= 50) {
    const slot = (card - 100) % 4;
    return ground ? SKILL_BASE[slot] + 5 * Math.floor((card - 100) / 4) : card === 111 ? 572 : 0;
  }
  if (!ground) return 0;
  if (SPELL[card]) return lock <= 100 ? SPELL[card] : 0;
  if (card === 13) return id >= 150 && id <= 157 && lock <= moveLock(data, 696) ? 696 : 0;
  if (card === 0) return lock <= moveLock(data, 695) ? 695 : 0;
  if ([2, 4, 5, 6, 10, 14, 18, 19].includes(card)) return lock <= 0 ? SYSTEM[card] : 0;
  return lock <= 50 ? (SYSTEM[card] ?? 0) : 0;
}

function targetAt(ctx, macro, tick) {
  const { id, ground, p, flags, locks, data } = ctx;
  const flag = flags[tick],
    lock = locks[tick];
  if (macro === 52) return ctx.handStable && id <= 599 && ctx.hand.length > 1 ? -52 : 0;
  if (macro >= 21 && macro <= 24) {
    if (
      !(flag & 3) ||
      byte(p, BORDER_LOCK) ||
      (ctx.opp.actionId >= 600 && ctx.opp.actionId <= 689) ||
      (p.maxSpirit < 200 && ctx.weather !== 0)
    )
      return 0;
    if (!ground) return id === 158 && macro >= 23 ? (macro === 23 ? 226 : 225) : 0;
    return id >= 150 && id <= 157 ? BE_GROUND[macro - 21] : 0;
  }
  if (macro >= 25 && macro <= 27) {
    if (GROUND_TECH(id) && ground) {
      if (macro === 27 && short(p, TECH_CHOICE)) return 0;
      if (ctx.weather === 15 && macro !== 27) return 0;
      return 197 + macro - 25;
    }
    return macro < 27 &&
      HIT(id) &&
      !ground &&
      p.untech === 0 &&
      p.realLimit < 100 &&
      !(flag & 4) &&
      !canLandWithin(p, tick + 1)
      ? 180 + macro - 25
      : 0;
  }
  if (HIT(id) || (ctx.guard && macro !== 51)) return 0;
  if (macro >= 5 && macro <= 7) return ground && ctx.free ? macro + 1 : 0;
  if (macro >= 8 && macro <= 10) {
    if (!ground || !(flag & 3)) return 0;
    if (id === 200 && macro < 10 && ctx.sequences[tick] === 1) return 211 + macro - 8;
    if (flag & 2 && lock >= 10) return 208 + macro - 8;
    return (id < 300 || ctx.contact) && (lock <= moveLock(data, 208 + macro - 8) || flag & 2)
      ? 208 + macro - 8
      : 0;
  }
  if (macro === 11 || macro === 12 || isFlight(macro)) {
    if (!(flag & 3) || (id >= 300 && !ctx.contact)) return 0;
    const target = isFlight(macro) ? 214 : (ground ? 200 : 202) + macro - 11;
    if (ground) {
      if (target === 214 || (target === 200 && id === 204)) return 0;
    } else if (
      !ctx.airMoves ||
      (id === target && target !== 214 && ctx.sequences[tick] < 2) ||
      (target === 214 && p.spirit <= 0) ||
      canLandWithin(p, tick + 1)
    )
      return 0;
    return lock <= moveLock(data, target) || (target !== 200 && flag & 2) ? target : 0;
  }
  if (!(flag & 1) || short(p, ATTACK_LOCK)) return 0;
  if (macro >= 28 && macro <= 39) return normalTarget(ctx, macro, lock, tick);
  if (isDashAttack(macro)) {
    if (!ground) return 0;
    const target = DASH_ATTACK[macro - 40];
    if (id === 200 && lock <= moveLock(data, target)) return target;
    return macro === 40 &&
      id === 305 &&
      ctx.contact &&
      ctx.sequences[tick] === 0 &&
      ctx.poses[tick] <= 5
      ? 305
      : 0;
  }
  if (short(p, SKILL_LOCK)) return 0;
  if (isSpecial(macro)) return specialTarget(ctx, macro, tick);
  return cardTarget(ctx, macro, lock);
}

// Internal motion history uses L/R/U/D = 1/2/4/8 and stores A-D press edges.
function historyDirection(word) {
  return ((word & 4) >> 2) | ((word & 8) >> 2) | ((word & 1) << 2) | ((word & 2) << 2);
}

function heldKey(p, button) {
  const input = p.inputManager;
  return button === A
    ? input.a
    : button === B
      ? input.b
      : button === C
        ? input.c
        : button === D
          ? input.d
          : button === AB
            ? input.changeCard
            : button === BC
              ? input.spellcard
              : 0;
}

function bufferedButtons(p) {
  const b = p.inputData.bufferedKeyInput;
  return (b.a ? A : 0) | (b.b ? B : 0) | (b.c ? C : 0) | (b.spellcard ? BC : 0);
}

const BE_PATTERN = [D, D];
const DASH_PATTERN = [
  [5, 6, 5, 6],
  [5, 4, 5, 4],
];
const HIGH_JUMP_PATTERN = [
  [5, 0, 8],
  [5, 0, 9],
  [5, 0, 7],
];

function historyWord(ctx, list, padding, index) {
  const saved = ctx.p.inputData.commandInputBuffer;
  const count = saved.length;
  if (index < count) return saved[index] ?? 0;
  const idx = index - count - padding;
  if (idx < 0) return 0;
  const word = list[idx] ?? 0;
  const previous = idx > 0 ? list[idx - 1] : padding ? 0 : ctx.p.prevWord;
  const facing = ctx.facing;
  return historyDirection(world(word, facing)) | (word & ~previous & 240);
}

// Mirrors the motion matcher for just the command families emitted here.
function matchMotion(ctx, list, length, padding, pattern, special = false, window = 15) {
  const end = ctx.p.inputData.commandInputBuffer.length + padding + length;
  let step = 0;
  for (let i = end - window; i < end; i++) {
    const input = historyWord(ctx, list, padding, i);
    if (pattern === BE_PATTERN) {
      if ((input & 240) === D && ++step === 2) return 1;
      continue;
    }
    if (step === pattern.length) {
      const buttons = input & 240;
      if (buttons) return buttons & -buttons;
      continue;
    }
    if (pattern[step] === 0) {
      if (input & 8) step++;
      continue;
    }
    if ((input & 15) !== historyDirection(world(PAD[pattern[step]], ctx.facing))) {
      if (input & 240) step = 0;
      continue;
    }
    if (++step === pattern.length) {
      if (!special) return 1;
      const buttons = input & 240;
      if (buttons) return buttons & -buttons;
    }
  }
  return 0;
}

function specialCommand(ctx, length, padding, tick) {
  for (const slot of SPECIAL_PRIORITY) {
    const button = matchMotion(ctx, ctx.words, length, padding, MOTION[slot], true);
    if (button !== B && button !== C) continue;
    const alternate = slot !== 0 || skillVariant(ctx.p, 0) !== 0;
    const macro = 43 + slot * 2 + Number(button === C && alternate);
    if (specialTarget(ctx, macro, tick)) return macro;
  }
  return 0;
}

function movementCommand(ctx, length, padding, tick) {
  const { words, id, locks, flags, data, p } = ctx;
  const flag = flags[tick];
  if (!(flag & 3) || ctx.guard || HIT(id)) return 0;
  const lock = locks[tick];
  const word = words[length - 1];
  const horizontal = word & (FORWARD | BACK);
  const vertical = word & (1 | DOWN);
  const up = vertical === 1;
  const dashHeld = !!(word & D);
  const contact = id < 300 || ctx.contact;
  const history = p.inputData.movementCombination;
  if (ctx.ground) {
    const dir = horizontal === FORWARD ? 1 : horizontal === BACK ? 2 : 0;
    if (id === 200 && ctx.sequences[tick] === 1 && up) return dir === 1 ? 212 : 211;
    if (up && flag & 2 && lock >= 10) return 208 + dir;
    if (!contact) return 0;
    if (up || history & 28) {
      for (let j = 0; j < 3; j++) {
        if (
          (lock <= moveLock(data, 208 + j) || flag & 2) &&
          ((up && dir === j && (dashHeld || lock >= 40)) ||
            matchMotion(ctx, words, length, padding, HIGH_JUMP_PATTERN[j], false, 20))
        )
          return 208 + j;
      }
    }
    if (
      id !== 204 &&
      lock <= moveLock(data, 200) &&
      ((dashHeld && !vertical && horizontal === FORWARD) ||
        ((horizontal === FORWARD || history & 3) &&
          matchMotion(ctx, words, length, padding, DASH_PATTERN[0])))
    )
      return 200;
    if (
      (lock <= moveLock(data, 201) || flag & 2) &&
      ((dashHeld && !vertical && horizontal === BACK) ||
        ((horizontal === BACK || history & 3) &&
          matchMotion(ctx, words, length, padding, DASH_PATTERN[1])))
    )
      return 201;
    return 0;
  }
  if (!contact || !ctx.airMoves || canLandWithin(p, tick + 1)) return 0;
  for (let j = 0; j < 2; j++) {
    const dash = 202 + j;
    if (
      (horizontal === (j ? BACK : FORWARD) || history & 3) &&
      (id !== dash || ctx.sequences[tick] >= 2) &&
      (lock <= moveLock(data, dash) || flag & 2) &&
      matchMotion(ctx, words, length, padding, DASH_PATTERN[j])
    )
      return dash;
  }
  return dashHeld && (horizontal || vertical) && (lock <= moveLock(data, 214) || flag & 2)
    ? 214
    : 0;
}

function movementMatches(ctx, macro, target, length, padding, tick) {
  if ((macro >= 21 && macro <= 27) || macro === 52) return true;
  const movement = movementCommand(ctx, length, padding, tick);
  return movement ? movement === target : macro < 8 || macro > 20;
}

function buttonFor(word) {
  return word & (A | B | C | D | AB | BC);
}

function makeRecipe(ctx, macro, target, wall, tick) {
  const { p, words, ground } = ctx;
  let pattern,
    button = 0,
    word;
  if (macro >= 5 && macro <= 10)
    word = JUMP[(macro - 5) % 3] | (macro >= 8 && target < 211 ? D : 0);
  else if (macro === 11 || macro === 12) {
    word = macro === 11 ? FORWARD : BACK;
    if (ground) word |= D;
    else pattern = DASH_PATTERN[macro - 11];
  } else if (isFlight(macro)) word = D | FLY[macro - 13];
  else if (macro >= 21 && macro <= 24) {
    word = D | BE_WORD[macro - 21];
    pattern = BE_PATTERN;
  } else if (!ground && (macro === 25 || macro === 26)) {
    // Air recovery reads the direction and any attack button directly.
    const button = !(p.prevWord & A) ? A : !(p.prevWord & B) ? B : D;
    words[0] = (macro === 25 ? FORWARD : BACK) | button;
    return 1;
  } else if (macro >= 25 && macro <= 27)
    word = macro === 27 ? 0 : (macro === 25 ? FORWARD : BACK) | A;
  else if (macro >= 28 && macro <= 39) word = NORMAL_WORD[macro - 28];
  else if (isDashAttack(macro)) word = FORWARD | (A << (macro - 40));
  else if (isSpecial(macro)) {
    pattern = MOTION[(macro - 43) >> 1];
    button = (macro - 43) & 1 ? C : B;
    word = PAD[pattern[2]] | button;
  } else if (macro === 52) word = AB;
  else if (macro === 54) word = DOWN | BC;
  else word = BC | (target === -12 ? world(fallback(p, ctx.opp), p.direction) : 0);

  if (!pattern) {
    const key = buttonFor(word);
    const release = key !== D && heldKey(p, key) && wall === 0;
    if (release) return 0;
    words[0] = word;
    if (ground && (macro === 11 || macro === 12 || (macro >= 8 && macro <= 10))) {
      words[0] = word & ~D;
      if (movementCommand(ctx, 1, wall, tick) === target) return 1;
      words[0] = word;
    }
    // A directional normal can complete a motion left in the world-space deque.
    // Skills dispatch ahead of normals, including dash normals.
    if (
      (key === A || key === B || key === C) &&
      (key !== A || p.inputData.commandCombination) &&
      specialCommand(ctx, 1, wall, tick)
    )
      return 0;
    return movementMatches(ctx, macro, target, 1, wall, tick) ? 1 : 0;
  }
  const maximum = pattern === BE_PATTERN ? 3 : pattern.length;
  for (let length = 1; length <= maximum + 1 && length <= wall + 1; length++) {
    for (let j = 0; j < length - 1; j++) {
      const index = maximum - length + j;
      words[j] =
        index < 0 ? 0 : pattern === BE_PATTERN ? (index === 0 ? D : 0) : PAD[pattern[index]];
    }
    words[length - 1] = word;
    const padding = wall + 1 - length;
    if (
      button
        ? specialCommand(ctx, length, padding, tick) !== macro
        : !matchMotion(ctx, words, length, padding, pattern)
    )
      continue;
    if (movementMatches(ctx, macro, target, length, padding, tick)) return length;
  }
  return 0;
}

function compileForecast(ctx, macro) {
  ctx.accepted.fill(-1);
  const { p, id, cancel, freeze: frozen } = ctx;
  let earliest = -1;
  const nearGround = ctx.ground && ctx.free;
  if (
    macro !== 52 &&
    ctx.ground &&
    (isJumpStartup(id) || (id >= 197 && id <= 199) || (nearGround && ctx.front !== ctx.facing))
  )
    return false;
  if (isDashAttack(macro) && nearGround) {
    if (!(ctx.flags[0] & 1) || p.inputData.movementCombination || bufferedButtons(p)) return false;
    const hasButton = !!heldKey(p, A << (macro - 40));
    ctx.accepted[0] = hasButton && !frozen ? 2 : 1;
    ctx.expected[0] = DASH_ATTACK[macro - 40];
    ctx.lengths[0] = 2;
    ctx.planWords[0] = D | FORWARD;
    ctx.planWords[1] = FORWARD | (A << (macro - 40));
    return true;
  }
  if (macro >= 5 && macro <= 7 && !nearGround) return false;
  // The wake-up latch is read before the final downed pose advances.
  const timeline =
    macro >= 25 && macro <= 27 && GROUND_TECH(id) ? Math.max(1, ctx.timeline) : ctx.timeline;
  const last = Math.min(timeline, cancel ? TIMELINE : 5);
  for (let tick = 0; tick < last; tick++) {
    const target = targetAt(ctx, macro, tick);
    if (!target) continue;
    // 首个可接受时点定义桶 0。后续桶相对它计时，生成实际按键序列时再加回冻结帧。
    const delay = earliest === -1 ? 0 : tick - earliest;
    const bucket = DELAY_BUCKETS.indexOf(delay);
    if (bucket < 0 || (!cancel && earliest >= 0) || (macro === 52 && bucket !== 0)) continue;
    const wall = tick + frozen;
    const length = makeRecipe(ctx, macro, target, wall, tick);
    if (!length) continue;
    // A stale attack buffer can fire before a new pulse; an immediate fresh
    // trigger replaces it. Mask plans that would have to cross that race.
    if (
      tick > 0 &&
      p.inputData.bufferTimer > frozen &&
      bufferedButtons(p) &&
      ctx.flags[0] & 1 &&
      macro !== 52 &&
      !(macro >= 21 && macro <= 27)
    )
      continue;
    if (earliest === -1) earliest = tick;
    ctx.accepted[bucket] = tick;
    ctx.expected[bucket] = target;
    ctx.lengths[bucket] = length;
    for (let i = 0; i < length; i++) ctx.planWords[bucket * 5 + i] = ctx.words[i];
    if (!cancel || macro === 52) break;
  }
  return earliest >= 0;
}

const oneTickCache = new WeakMap();
const probeOptions = { cloneFrame: cloneForecastFrame };

function nextPlayer(ctx, word) {
  let cached = oneTickCache.get(ctx.state);
  if (!cached || cached.data !== ctx.data || cached.frame !== ctx.state.frame) {
    cached = {
      data: ctx.data,
      frame: ctx.state.frame,
      sides: [new Map(), new Map()],
      timelines: [],
    };
    oneTickCache.set(ctx.state, cached);
  }
  const cache = cached.sides[ctx.side];
  const options = ctx.advanceOptions;
  const key =
    options &&
    Object.keys(options).some(
      (name) =>
        name !== 'cloneFrame' ||
        (options.cloneFrame !== cloneYoumuTrainingFrame &&
          options.cloneFrame !== cloneForecastFrame),
    )
      ? options
      : probeOptions;
  let words = cache.get(key);
  if (!words) cache.set(key, (words = new Map()));
  if (!words.has(word)) {
    let next;
    if (key === probeOptions) {
      const timeline = (cached.timelines[ctx.side] ??= forecastTimeline(
        ctx.state,
        ctx.side,
        ctx.data,
      ));
      // Card cycling reads the resulting key state as well as the action.
      next =
        word & AB
          ? timeline.child(timeline.root, word).state
          : timeline.receipt(timeline.root, word);
    } else
      next =
        ctx.side === 0
          ? advance(ctx.state, word, 0, ctx.data, key)
          : advance(ctx.state, 0, word, ctx.data, key);
    // Keep a compact receipt for subsequent lookups.
    const p = next.players[ctx.side];
    words.set(word, {
      id: p.actionId,
      sequence: p.sequenceId,
      frame: p.currentFrame,
      pose: p.poseId,
      poseFrame: p.poseFrame,
      airDashCount: p.airDashCount,
      cycle: p.inputData.keyInput.changeCard,
      penny: byte(p, PENNY_LATCH),
    });
  }
  return words.get(word);
}

function receiptMatches(ctx, macro, next) {
  const { id, p } = ctx;
  if (macro === 52)
    return next.cycle === 4 && ctx.hand.length > 1 && p.inputManager.changeCard === 0 ? -52 : 0;
  if (macro === 51 && ctx.card === 12) return next.penny && !byte(p, PENNY_LATCH) ? -12 : 0;
  if (
    next.id === id &&
    !(
      next.frame === 0 &&
      next.pose === 0 &&
      next.poseFrame === 0 &&
      (p.currentFrame > 0 || next.sequence !== p.sequenceId)
    ) &&
    !(next.id === 214 && next.airDashCount > p.airDashCount)
  )
    return 0;
  const target = next.id;
  let matches = false;
  if (macro >= 28 && macro <= 39) {
    matches =
      target === GROUND_NORMAL[macro - 28] ||
      target === AIR_NORMAL[macro - 28] ||
      (macro === 28 && (target === 301 || target === CHAIN[id])) ||
      (macro === 30 && target === 311);
  } else if (isDashAttack(macro)) matches = target === DASH_ATTACK[macro - 40];
  else if (isSpecial(macro)) {
    const slot = (macro - 43) >> 1,
      variant = skillVariant(p, slot),
      c = (macro - 43) & 1;
    const ground = SKILL_BASE[slot] + variant * 5 + c;
    matches =
      (target === ground && !(ground === 501)) ||
      (slot === 3 && variant === 2 && target === ground + 2) ||
      (slot === 2 &&
        variant === 0 &&
        id >= 540 &&
        id <= 541 &&
        target === 540 &&
        next.sequence !== p.sequenceId);
  } else if (macro >= 5 && macro <= 7) matches = target === macro + 1;
  else if (macro >= 8 && macro <= 10)
    matches = target === macro + 200 || (macro < 10 && target === macro + 203);
  else if (macro === 11) matches = target === 200 || target === 202;
  else if (macro === 12) matches = target === 201 || target === 203;
  else if (isFlight(macro)) matches = target === 214;
  else if (macro === 54) matches = target === 690 && ctx.skillCard;
  else if (macro === 51) {
    const skill = ctx.skillCard
      ? SKILL_BASE[(ctx.card - 100) % 4] + 5 * Math.floor((ctx.card - 100) / 4)
      : -1;
    matches =
      target === SPELL[ctx.card] ||
      target === SYSTEM[ctx.card] ||
      target === skill ||
      (ctx.card === 111 && target === 572);
  }
  return matches && target ? target : 0;
}

// Youmu updates before polling input. Recovery, landing, flight release, and
// held presses already in the engine buffer can accept a command on that tick.
// Probe only those boundary cases and share each input trial across the mask.
function compileInstant(ctx, macro) {
  if (!ctx.actionable || !ctx.fighting || ctx.freeze || (macro >= 21 && macro <= 27)) return false;
  const { p, id } = ctx;
  let egoWord = 0;
  if (macro >= 28 && macro <= 39) egoWord = NORMAL_WORD[macro - 28];
  else if (isDashAttack(macro)) egoWord = FORWARD | (A << (macro - 40));
  else if (isSpecial(macro))
    egoWord = PAD[MOTION[(macro - 43) >> 1][2]] | ((macro - 43) & 1 ? C : B);
  else if (macro >= 5 && macro <= 10) egoWord = JUMP[(macro - 5) % 3] | (macro >= 8 ? D : 0);
  else if (macro === 11 || macro === 12) egoWord = D | (macro === 11 ? FORWARD : BACK);
  else if (isFlight(macro)) egoWord = D | FLY[macro - 13];
  else if (macro === 51 || macro === 54) egoWord = BC | (macro === 54 ? DOWN : 0);
  else if (macro === 52) egoWord = AB;
  if (!egoWord) return false;
  const button = buttonFor(egoWord);
  const buffered = bufferedButtons(p);
  const livePose = ctx.flags[0] & 1 || p.poseCancellable;
  const reuse =
    livePose &&
    ((button & (A | B | C) &&
      heldKey(p, button) &&
      (heldKey(p, button) === 1 || buffered & button)) ||
      (isSpecial(macro) && p.inputData.commandCombination));
  if (!ctx.checkRecovery && !reuse) return false;
  if (((macro === 51 || macro === 54) && !ctx.affordable) || (macro === 52 && ctx.hand.length <= 1))
    return false;
  if (isSpecial(macro) && !p.inputData.commandCombination && !reuse) return false;
  if (
    (ctx.ground && isFlight(macro)) ||
    (!ctx.ground && macro >= 5 && macro <= 10 && !ctx.checkRecovery)
  )
    return false;
  if (id === 214 && macro > 20 && macro < 28) return false;
  const primary = world(egoWord, p.direction);
  const alternative = world(egoWord, ctx.front);
  let target = receiptMatches(ctx, macro, nextPlayer(ctx, primary));
  let selected = primary;
  if (!target && alternative !== primary) {
    target = receiptMatches(ctx, macro, nextPlayer(ctx, alternative));
    selected = alternative;
  }
  if (!target && (reuse || (isSpecial(macro) && p.inputData.commandCombination))) {
    target = receiptMatches(ctx, macro, nextPlayer(ctx, 0));
    selected = 0;
  }
  if (!target) return false;
  ctx.accepted.fill(-1);
  ctx.accepted[0] = 0;
  ctx.expected[0] = target;
  ctx.lengths[0] = 1;
  ctx.planWords[0] = selected;
  ctx.instant = true;
  return true;
}

function compile(ctx, macro, myonDeliveryGate) {
  ctx.instant = false;
  ctx.replayPlan = null;
  const cardHeld = ctx.p.inputData.keyInput.spellcard || ctx.p.inputData.bufferedKeyInput.spellcard;
  if (
    ctx.v4 &&
    ctx.defensePlanVersion >= 2 &&
    ((ctx.guard && ((macro >= 8 && macro <= 10) || (macro >= 21 && macro <= 24))) ||
      (ctx.skillCard && macro === 54) ||
      (ctx.card >= 0 && cardHeld && macro === 51))
  ) {
    const plan = youmuReplayPlan(ctx.state, ctx.side, ctx.data, macro);
    if (!plan) return false;
    ctx.replayPlan = plan;
    ctx.accepted.fill(-1);
    for (const [bucket, command] of plan.row.entries()) {
      if (!command) continue;
      ctx.accepted[bucket] = command.wait;
      ctx.expected[bucket] = command.expected;
      ctx.lengths[bucket] = 0;
    }
    return true;
  }
  if (macro === 52 && ctx.v4) {
    if (!canPlanCardCycle(ctx.state, ctx.side)) return false;
    ctx.accepted.fill(-1);
    ctx.accepted[0] = 0;
    ctx.expected[0] = -52;
    ctx.lengths[0] = 1;
    ctx.planWords[0] = AB;
    return true;
  }
  const scheduled = compileForecast(ctx, macro);
  const legal = ((!scheduled || ctx.accepted[0] > 0) && compileInstant(ctx, macro)) || scheduled;
  if (
    !legal ||
    !myonDeliveryGate ||
    !((macro >= 37 && macro <= 39) || macro === 49 || macro === 50)
  )
    return legal;
  // 启用半灵送达检查时，C 系射击和 22B/C 逐桶验证；某一延迟被剔除后，其他延迟仍可保留。
  for (let b = 0; b < DELAY_COUNT; b++) {
    if (ctx.accepted[b] >= 0 && !deliveryAllowed(ctx, ctx.expected[b], ctx.accepted[b]))
      ctx.accepted[b] = -1;
  }
  return ctx.accepted.some((tick) => tick >= 0);
}

function airAttackOpen(ctx) {
  if (ctx.ground || ctx.freeze) return false;
  return [32, 28, 30, 33, 34, 35, 37, 38, 39].some(
    (macro) => compile(ctx, macro) && ctx.accepted[0] === 0,
  );
}

function holdAllowed(ctx, macro) {
  if (macro === 0) return true;
  if (!ctx.fighting) return false;
  const { id, ground, free, p } = ctx;
  if (macro === 1 || macro === 3) return free && ground;
  if (macro === 2 || macro === 4)
    return ctx.guard || free || (id >= 6 && id <= 9) || (id >= 180 && id < 300);
  if (macro === 11) return id === 200;
  if (macro === 53) return !!ctx.charge;
  return isFlight(macro) && id === 214 && !ground && p.sequenceId < 5 && p.spirit > 0;
}

// delayMask is a byte per macro. Bit i refers to DELAY_BUCKETS[i].
// Pass caller-owned arrays in options to reuse them across frames.
// WAIT 始终开放。macroMask 每宏占一项，delayMask 同一项的第 b 位表示该宏可选第 b 个延迟桶。
export function extractMacroMasks(state, side, options = {}) {
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT);
  const delayMask = options.delayMask ?? new Uint8Array(MACRO_COUNT);
  macroMask.fill(0);
  delayMask.fill(0);
  macroMask[0] = delayMask[0] = 1;
  const v4 = options.v4 || options.v5;
  const ctx = prepare(
    state,
    side,
    options.data ?? defaultData,
    shared,
    options.actionable ?? (options.v3 || v4),
    options.advanceOptions,
    v4,
    options.defensePlanVersion,
  );
  let isCancelContext = false;
  let legalMacroCount = 1;
  if (ctx.fighting) {
    for (let macro = 1; macro < MACRO_COUNT; macro++) {
      if (holdAllowed(ctx, macro)) {
        macroMask[macro] = delayMask[macro] = 1;
        legalMacroCount++;
        continue;
      }
      if (isHold(macro)) continue;
      if (!compile(ctx, macro, options.myonDeliveryGate ?? (options.v3 || v4))) continue;
      macroMask[macro] = 1;
      legalMacroCount++;
      for (let bucket = 0; bucket < DELAY_COUNT; bucket++) {
        if (ctx.accepted[bucket] >= 0) delayMask[macro] |= 1 << bucket;
      }
      if ((ctx.cancel && macro !== 52) || ctx.replayPlan?.cancel) isCancelContext = true;
    }
  }
  const masks = { macroMask, delayMask, isCancelContext, legalMacroCount };
  if (v4) masks.comboCardDecision = Boolean(macroMask[52] && ctx.cancel);
  return masks;
}

// Cycling is legal through many locked frames. Sample this isolated choice
// at action onset and periodically, without creating four-frame WAIT labels.
// 仅有 WAIT 时跳过采样；若唯一替代项是换牌，连段换牌可立即决策，其余只在未冻结的指定节拍开放。
export function hasMacroDecision(state, side, masks) {
  if (masks.legalMacroCount <= 1) return false;
  if (masks.legalMacroCount !== 2 || !masks.macroMask[52] || masks.comboCardDecision) return true;
  const p = state.players[side];
  return !freeze(p, state.players[1 - side]) && p.currentFrame % CARD_ONLY_CADENCE === 0;
}

const EMPTY_OUTCOME = {
  active: false,
  macroId: null,
  delayBucket: 0,
  elapsedFrames: 0,
  committed: false,
  interrupted: false,
  interruptReason: null,
};

export function createMacroExecutor({
  side,
  holdCadence = DEFAULT_HOLD_CADENCE,
  data = defaultData,
  v5 = false,
  v4 = v5,
  v3 = v4,
  actionable = v3,
  myonDeliveryGate = v3,
  exactHold = true,
  advanceOptions,
  defensePlanVersion,
}) {
  if (side !== 0 && side !== 1) throw new RangeError('side must be 0 or 1');
  if (!Number.isInteger(holdCadence) || holdCadence < 1)
    throw new RangeError('holdCadence must be positive');
  const scratch = createScratch();
  let plan = null;
  let outcome = EMPTY_OUTCOME;
  let observed;
  let emitted;
  let word = 0;

  function finish(reason = null) {
    outcome = {
      active: false,
      macroId: plan.macro,
      delayBucket: plan.delay,
      elapsedFrames: plan.elapsed,
      committed: plan.committed,
      interrupted: reason !== null,
      interruptReason: reason,
    };
    plan = null;
  }

  // 每个观察只结算一次。elapsed 计经过的帧，activeTicks 只计未冻结的输入判定；发出按键后仍须核对动作或卡牌反馈。
  function sync(state) {
    if (state === observed) return;
    observed = state;
    if (!plan || !emitted) return;
    if (state.frame < emitted.frame || state.inputIndex < emitted.inputIndex)
      return finish('timeline-reset');
    const p = state.players[side],
      old = emitted.players[side];
    const opp = state.players[1 - side];
    const wasFrozen = freeze(old, emitted.players[1 - side]) > 0;
    plan.elapsed += Math.max(1, state.frame - emitted.frame);
    if (!wasFrozen) plan.activeTicks++;
    const hold = plan.hold;
    const isTech = plan.macro >= 25 && plan.macro <= 27;
    const reset =
      p.actionId !== old.actionId ||
      p.currentFrame < old.currentFrame ||
      p.sequenceId !== old.sequenceId;
    const cardAccepted =
      (plan.expected === -52 &&
        (v4 ? didCycleHand(old, p) : p.inputData.keyInput.changeCard === 4)) ||
      (plan.expected === -12 && byte(p, PENNY_LATCH) && !byte(old, PENNY_LATCH));
    const sameNormal =
      (plan.macro === 28 &&
        (p.actionId === 300 || p.actionId === 301) &&
        (plan.expected === 300 || plan.expected === 301)) ||
      (plan.macro === 30 &&
        (p.actionId === 303 || p.actionId === 311) &&
        (plan.expected === 303 || plan.expected === 311));
    if (
      plan.triggered &&
      (cardAccepted || ((p.actionId === plan.expected || sameNormal) && reset))
    ) {
      plan.committed = true;
      if (!hold) return finish();
    }
    if (
      isTech &&
      plan.triggered &&
      p.actionId !== old.actionId &&
      (p.actionId === 180 || p.actionId === 181 || (p.actionId >= 197 && p.actionId <= 199))
    ) {
      return finish('tech-direction-changed');
    }
    if (state.matchState !== fighting || state.currentRound !== emitted.currentRound)
      return finish('round-change');
    if (p.hitstop > old.hitstop && GUARD(p.actionId)) return finish('guardstun');
    if (p.actionId !== old.actionId) {
      if (HIT(p.actionId) && !(isTech && p.actionId === 98 && old.actionId === 97))
        return finish('hitstun');
      if (GUARD(p.actionId) && !GUARD(old.actionId)) return finish('guardstun');
      if (p.actionId === 10 || p.actionId === 215) return finish('landing');
      if (
        hold &&
        (plan.source >= 300 || plan.steering || old.actionId === 200 || GUARD(old.actionId))
      ) {
        plan.committed ||= !wasFrozen;
        return finish();
      }
      if (plan.macro !== 52 && (plan.source >= 300 || (plan.triggered && !isTech)))
        return finish('action-change');
    }
    if (hold) {
      plan.committed ||= !wasFrozen;
      if (exactHold) {
        const ground = onGround({ state, data }, p);
        if (plan.awaitAirAttack && !ground) {
          const ctx = prepare(state, side, data, scratch, actionable, advanceOptions);
          if (airAttackOpen(ctx)) return finish();
        }
        if (
          actionable &&
          ground &&
          p.actionId >= 300 &&
          !freeze(p, opp) &&
          recoveryBoundary(p, ground)
        )
          return finish();
      }
      const newlyOpen =
        p.actionId >= 300 &&
        ((p.poseCancellable && !old.poseCancellable) ||
          (p.poseHighJumpCancellable && !old.poseHighJumpCancellable));
      if (
        newlyOpen ||
        (p.actionId >= 300 &&
          (p.collisionType !== old.collisionType || (wasFrozen && !freeze(p, opp))))
      )
        return finish();
      const oldOpponentAction = emitted.players[1 - side].actionId;
      if (
        actionable &&
        !wasFrozen &&
        opp.actionId !== oldOpponentAction &&
        (opp.actionId >= 300 || oldOpponentAction >= 300)
      )
        return finish();
      if (plan.activeTicks >= holdCadence || p.direction !== old.direction) return finish();
    } else if (plan.triggered && !isTech) return finish('command-rejected');
    if (isTech && plan.elapsed > 150) return finish('tech-expired');
    if (!hold && !isTech && p.direction !== old.direction && plan.startedPrefix)
      return finish('facing-invalidation');
    if (
      !hold &&
      plan.card !== null &&
      (p.hand.cards[0]?.id !== plan.card || p.hand.cards.length !== plan.handSize)
    )
      return finish('card-changed');
    if (!hold && plan.source >= 300 && old.collisionType !== p.collisionType && !plan.triggered) {
      return finish('contact-change');
    }
    if (opp.hp <= 0) finish('round-change');
  }

  // Accept an offset in active frames. Use DELAY_BUCKETS[index] for a mask bit.
  function startMacro(state, macroId, delayBucket = 0) {
    sync(state);
    const bucket = DELAY_BUCKETS.indexOf(delayBucket);
    if (!Number.isInteger(macroId) || macroId < 0 || macroId >= MACRO_COUNT || bucket < 0) {
      throw new RangeError('Unknown macro ID or delay offset');
    }
    if (plan) throw new Error('A macro is already active');
    const ctx = prepare(
      state,
      side,
      data,
      scratch,
      actionable,
      advanceOptions,
      v4,
      defensePlanVersion,
    );
    const hold = holdAllowed(ctx, macroId);
    const legal = hold
      ? bucket === 0
      : ctx.fighting &&
        !isHold(macroId) &&
        compile(ctx, macroId, myonDeliveryGate) &&
        ctx.accepted[bucket] >= 0;
    if (!legal) {
      throw new RangeError(`Illegal macro ${MACRO_NAMES[macroId]} at delay ${delayBucket}`);
    }
    const steering = hold && isFlight(macroId);
    plan = {
      macro: macroId,
      delay: delayBucket,
      source: ctx.id,
      hold,
      steering,
      elapsed: 0,
      activeTicks: 0,
      committed: false,
      triggered: false,
      expected: 0,
      awaitAirAttack: hold && exactHold && isJumpStartup(ctx.id) && !airAttackOpen(ctx),
      startedPrefix: false,
      words: [],
      acceptAt: 0,
      card: null,
      handSize: ctx.hand.length,
      dashStart: false,
      instant: false,
    };
    if (!hold) {
      plan.command = ctx.replayPlan?.row[bucket];
      plan.expected = ctx.expected[bucket];
      plan.acceptAt = ctx.accepted[bucket];
      plan.words = Array.from(ctx.planWords.subarray(bucket * 5, bucket * 5 + ctx.lengths[bucket]));
      plan.card = macroId === 51 || (macroId === 52 && !v4) || macroId === 54 ? ctx.card : null;
      plan.dashStart = isDashAttack(macroId) && ctx.id <= 5;
      plan.instant = ctx.instant;
    }
    emitted = undefined;
  }

  function nextWord(state) {
    sync(state);
    if (state === emitted) return word;
    emitted = state;
    const p = state.players[side],
      opp = state.players[1 - side];
    word = fallback(p, opp);
    if (!plan) return word;
    const macro = plan.macro;
    if (plan.hold) {
      if (macro === 2 || macro === 4) word = away(p, opp) | (macro === 4 ? DOWN : 0);
      else if (macro === 1)
        word =
          opp.positionX === p.positionX
            ? world(FORWARD, p.direction)
            : opp.positionX > p.positionX
              ? FORWARD
              : BACK;
      else if (macro === 11) word = world(FORWARD, p.direction);
      else if (macro === 3) word = DOWN;
      else if (macro === 53) word = actionable ? meaningfulCharge(p) : chargeButton(p);
      else if (plan.steering) word = world(D | FLY[macro - 13], p.direction);
      return word;
    }
    if (v4 && macro === 52) {
      if (!canPlanCardCycle(state, side)) {
        finish('card-unavailable');
        return word;
      }
      // Keep steering and charging while waiting for an unfrozen press edge.
      if (!GUARD(p.actionId)) word = p.prevWord & (15 | (p.actionId === 214 ? D : 0));
      word |= meaningfulCharge(p);
      if (canCycleCardNow(state, side)) {
        plan.triggered = true;
        word |= AB;
      }
      return word;
    }
    if (macro >= 25 && macro <= 27 && GROUND_TECH(p.actionId)) {
      plan.triggered = true;
      return (word = world(plan.words.at(-1), p.direction));
    }
    if (plan.command) {
      const { wait, waitWord, words } = plan.command;
      if (plan.elapsed < wait) return (word = waitWord ?? 0);
      const index = plan.elapsed - wait;
      plan.triggered = index === words.length - 1;
      return (word = words[index] ?? 0);
    }
    if (plan.instant) {
      plan.triggered = true;
      return (word = plan.words[0]);
    }
    const frozen = freeze(p, opp);
    // Count the planned delay only on dispatch ticks. During a freeze, prime a
    // motion at the tail of the freeze so the button lands on a live tick.
    const until = frozen + plan.acceptAt - plan.activeTicks;
    if (plan.dashStart) {
      if (frozen) return word;
      if (until > 1) return word;
      if (until === 1) return (word = world(plan.words[0], p.direction));
      if (p.actionId !== 200) {
        finish('dash-not-entered');
        return word;
      }
      plan.triggered = true;
      return (word = world(plan.words[1], p.direction));
    }
    if (until >= plan.words.length) return word;
    if (until < 0) {
      finish('window-closed');
      return word;
    }
    if (until === 0) {
      const ctx = prepare(state, side, data, scratch, actionable, advanceOptions);
      const target = targetAt(ctx, macro, 0);
      if (!target || (target !== plan.expected && !(macro === 28 || macro === 30))) {
        finish('window-closed');
        return word;
      }
      if (
        myonDeliveryGate &&
        ((macro >= 37 && macro <= 39) || macro === 49 || macro === 50) &&
        !deliveryAllowed(ctx, target, 0)
      ) {
        finish('myon-busy');
        return word;
      }
      if (!makeRecipe(ctx, macro, target, 0, 0)) {
        finish('command-expired');
        return word;
      }
      plan.expected = target;
      plan.triggered = true;
      // Xqi faces the opponent before resolving the air-tech direction.
      const facing = macro >= 25 && macro <= 26 && !ctx.ground ? ctx.front : p.direction;
      return (word = world(ctx.words[0], facing));
    } else plan.startedPrefix = true;
    word = world(plan.words[plan.words.length - 1 - until], p.direction);
    return word;
  }

  return {
    needsDecision(state) {
      sync(state);
      return plan === null && state.matchState === fighting;
    },
    startMacro,
    nextWord,
    outcomeCode() {
      if (plan) return MACRO_OUTCOME.pending;
      const reason = outcome.interruptReason;
      if (reason === 'hitstun' || reason === 'guardstun' || reason === 'round-change')
        return MACRO_OUTCOME.interrupted;
      return outcome.committed ? MACRO_OUTCOME.completed : MACRO_OUTCOME.invalid;
    },
    status() {
      return plan
        ? {
            active: true,
            macroId: plan.macro,
            delayBucket: plan.delay,
            elapsedFrames: plan.elapsed,
            committed: plan.committed,
            interrupted: false,
            interruptReason: null,
          }
        : { ...outcome };
    },
    lastOutcome() {
      return { ...outcome };
    },
  };
}
