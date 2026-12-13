import type { BattleData, BattleState, Side } from '../../../battle/types.ts';
import type { MacroPlan, MacroMasks } from '../../../contracts/index.ts';
import { canDeliverMyon, staticMyonBusy } from '../../mechanics/myon.ts';
import { sequenceRing } from '../../mechanics/youmu.ts';
import { DELAY_BUCKETS, MACRO_COUNT } from '../../vocabulary.ts';
import type { YoumuOptions } from '../youmu.ts';
import { extractBattleFacts, type PlannerFacts } from './facts.ts';
import { freezeTicks, buildTimeline, incomingContact, HORIZON } from './timeline.ts';
import {
  type Rules,
  ruleScratch,
  prepareRules,
  compileForecast,
  instantCandidate,
  holdAllowed,
  isHold,
  isSpecial,
  isDashAttack,
  world,
  targetAt,
  BE_WORD,
  BE_GROUND,
  JUMP,
  AB,
  D,
  specialCommand,
  movementCommand,
  AIR_ATTACK_PROBES,
} from './youmu-rules.ts';

type Options = Pick<
  YoumuOptions,
  | 'v3'
  | 'v4'
  | 'v5'
  | 'actionable'
  | 'defensePlanVersion'
  | 'myonDeliveryGate'
  | 'macroMask'
  | 'delayMask'
>;
type Command = Exclude<MacroPlan, { hold: true }>;
type Add = (macro: number, bucket: number, plan: MacroPlan, cancel?: boolean) => void;
const hold = Object.freeze({ hold: true } as const);

function prepare(f: PlannerFacts, data: BattleData, options: Options) {
  const y = f.youmu;
  if (f.characterId !== 5 || !y) throw Error('Youmu facts required');
  const v4 = options.v5 === true || (options.v4 ?? options.v5 ?? true);
  const actionable = options.actionable ?? (v4 || !!options.v3);
  const ctx = ruleScratch() as Rules;
  ctx.data = data;
  ctx.p = f;
  ctx.ground = f.grounded;
  ctx.facing = f.facing;
  ctx.freeze = freezeTicks(f);
  ctx.weather = f.weather;
  ctx.fighting = f.fighting;
  ctx.charge = actionable ? y.meaningfulCharge : y.charge;
  ctx.actionable = actionable;
  ctx.v4 = v4;
  ctx.defensePlanVersion = options.defensePlanVersion ?? 2;
  ctx.handSize = f.handSize;
  ctx.card = f.card;
  ctx.handStable = f.weather !== 11 || y.vaporShuffled;
  ctx.heldButtons = y.held;
  ctx.freshButtons = y.fresh;
  ctx.bufferedButtons = f.buffered & ~D;
  ctx.history = f.history;
  ctx.command = f.command;
  ctx.movement = f.movement;
  ctx.bufferTimer = f.bufferTimer;
  ctx.techChoice = f.techChoice;
  ctx.usedSkills = f.usedSkills;
  ctx.attackLock = f.attackLock;
  ctx.skillLock = f.skillLock;
  ctx.cardLocked = f.cardLocked;
  ctx.pennyActive = f.pennyActive;
  ctx.borderLocked = f.borderLocked;
  ctx.opponentAction = f.opponentAction;
  for (let i = 0; i < 4; i++) {
    const second = f.skills[8 + i],
      first = f.skills[4 + i];
    ctx.variants[i] = second >= 1 && second < 128 ? 2 : first >= 1 && first < 128 ? 1 : 0;
  }
  prepareRules(ctx, f.relativeX, f.cost, y.sequenceLength, f.flightTimer);
  return ctx;
}

function command(words: number[], expected: number, wait = 0, waitWord = 0): Command {
  return { words, expected, wait, waitWord, elapsed: wait + words.length };
}

// The guard-held input clock counts active frames after hitstop. A jump
// must hit the release frame, while both D edges must precede release.
function guardPlans(ctx: Rules, add: Add) {
  const { p, id, ground, front, freeze } = ctx;
  const seq = sequenceRing(ctx.data, id)?.[p.sequenceId];
  if (!seq) return;
  let remaining = -p.poseFrame;
  for (let i = p.poseId; i < seq.poses.length; i++) remaining += seq.poses[i].duration;
  const guard = world(4, front) | (p.prevWord & 2 || (id >= 154 && id <= 157) || id >= 163 ? 2 : 0);
  const border =
    id <= 158 &&
    !ctx.borderLocked &&
    !(ctx.opponentAction >= 600 && ctx.opponentAction <= 689) &&
    (p.maxSpirit >= 200 || ctx.weather === 0);
  for (const [b, offset] of DELAY_BUCKETS.entries()) {
    if (offset >= remaining) break;
    const wait = offset ? offset + freeze : 0;
    const next = DELAY_BUCKETS[b + 1] ?? offset + 1;
    if (ground && remaining <= next && (offset || !freeze)) {
      for (let m = 8; m <= 10; m++)
        add(
          m,
          b,
          command([world(D | JUMP[m - 8], ctx.facing)], m + 200, remaining - 1 + freeze, guard),
          true,
        );
    }
    if (!border) continue;
    const held = !wait && !!(p.prevWord & D);
    const pressed = wait < 14 && ctx.history.slice(wait - 14).some((w) => (w & 240) === D);
    const prefix = pressed && !held ? [] : held ? [guard] : [guard | D, guard];
    const dispatch = wait + prefix.length - freeze;
    if (dispatch < 0 || dispatch >= remaining - 1) continue;
    for (let m = ground ? 21 : 23; m <= 24; m++) {
      const expected = ground ? BE_GROUND[m - 21] : m === 23 ? 226 : 225;
      add(
        m,
        b,
        command([...prefix, world(D | BE_WORD[m - 21], ctx.facing)], expected, wait, guard),
        true,
      );
    }
  }
}

// Against a held spell edge, the dispatcher tries the second held tick,
// then a release and a new press. The upgrade direction stays in world space.
function cardPlans(ctx: Rules, f: PlannerFacts, m: number, add: Add) {
  if (!ctx.handStable || !ctx.affordable || ctx.cardLocked) return;
  const direction = m === 54 ? f.prevWord & 14 || 2 : 0;
  const held = !!(f.youmu!.spellcard || f.buffered & 512);
  for (let b = 0; b < (ctx.cancel ? DELAY_BUCKETS.length : 1); b++) {
    const offset = DELAY_BUCKETS[b],
      wait = offset ? offset + ctx.freeze : 0;
    for (let release = 0; release <= Number(!wait && held); release++) {
      const tick = wait + release - ctx.freeze;
      if (
        tick < 0 ||
        tick > ctx.timeline ||
        (!wait && !release && f.youmu!.spellcard > 1 && !(f.buffered & 512))
      )
        continue;
      const landing =
        (f.actionId === 306 || f.actionId === 309) &&
        f.speedY < 0 &&
        f.positionY + tick * f.speedY - (f.gravityY * tick * (tick + 1)) / 2 <= 0 &&
        (!tick || f.positionY + (tick - 1) * f.speedY - (f.gravityY * tick * (tick - 1)) / 2 > 0);
      const released =
        ctx.ground && tick === ctx.timeline && ctx.checkRecovery && boundary(ctx, f).free;
      const expected =
        (landing || released) && m === 54 ? 690 : tick < ctx.timeline ? targetAt(ctx, m, tick) : 0;
      if (!expected) continue;
      add(
        m,
        b,
        command(release ? [direction, direction | 512] : [direction | 512], expected, wait),
        ctx.cancel,
      );
      break;
    }
  }
}

// Resolve the pose seen by input dispatch on an action exit. A PAT
// sequence change alone does not clear the action lock.
function boundary(ctx: Rules, f: PlannerFacts) {
  const id = ctx.id;
  const ring = sequenceRing(ctx.data, id);
  const s = ring?.[f.sequenceId];
  const end = f.poseId + 1 >= f.youmu!.sequenceLength && f.poseFrame + 1 >= f.poseDuration;
  const flight = id === 214 && f.sequenceId > 0 && f.sequenceId < 5 && f.flightTimer >= 10;
  const land =
    f.grounded &&
    f.speedY < 0 &&
    (id === 306 ||
      id === 309 ||
      (id === 308 && !f.sequenceId) ||
      id === 9 ||
      id === 158 ||
      id === 214 ||
      (id >= 6 && id <= 8) ||
      (id >= 208 && id <= 212));
  const exit =
    end &&
    id !== 97 &&
    id !== 98 &&
    !s?.isLoop &&
    (f.sequenceId + 1 === (ring?.length ?? 0) || [302, 304, 305, 307, 411, 540, 541].includes(id));
  // The floor is tested before integration. A descending actor that
  // will reach the floor after dispatch can still start an air normal.
  if (!flight && !exit && !land) {
    if (!f.grounded && f.speedY < 0 && f.positionY + f.speedY - f.gravityY <= 0)
      return { ...ctx, p: { ...f, speedY: 0, gravityY: 0 } };
    return ctx;
  }
  const ground = f.grounded;
  const next = {
    ...ctx,
    ...ruleScratch(),
    id: ground ? 0 : 9,
    guard: false,
    free: true,
    contact: false,
    facing: ground || flight ? ctx.front : f.facing,
  };
  if (land && !exit && (id === 9 || id === 214 || id === 308)) next.free = false;
  if (!ground && f.speedY < 0) next.p = { ...f, speedY: 0, gravityY: 0 };
  next.flags[0] = 1;
  next.spirit[0] = flight ? Math.max(0, f.spirit - (f.weather === 0 ? 6 : 12)) : f.spirit;
  return next;
}

function instant(ctx: Rules, dispatch: Rules, m: number) {
  const candidate = instantCandidate(ctx, m);
  if (!candidate) return;
  const { egoWord, reuse } = candidate;
  const id = ctx.id;
  // The input receipt can be the move itself restarting at the
  // sequence boundary (including jump take-off and shot landing).
  if (
    ctx.checkRecovery &&
    ctx.p.currentFrame > 0 &&
    ctx.p.poseFrame + 1 >= ctx.p.poseDuration &&
    ctx.p.poseId + 1 === (sequenceRing(ctx.data, id)?.[ctx.p.sequenceId]?.poses.length ?? 0) &&
    ((id === m + 1 && m >= 5 && m <= 7) ||
      (m >= 8 && m <= 10 && (id === m + 200 || (m < 10 && id === m + 203))))
  )
    return command([world(egoWord, ctx.facing)], id);
  if (
    ctx.checkRecovery &&
    ctx.ground &&
    ctx.p.speedY < 0 &&
    ((id === 404 && m === 34) ||
      (id === 406 && m === 35) ||
      (id === 414 && m === 37) ||
      (id === 416 && m === 38) ||
      (id === 415 && m === 39))
  )
    return command([world(egoWord, ctx.facing)], id);
  if (m === 52 || (m >= 5 && m <= 7 && !dispatch.free)) return;
  if (dispatch === ctx && !reuse && !ctx.flags[0]) return;
  // Pressing D keeps flight active, so an apparent grounded
  // high-jump on the landing tick enters hard landing instead.
  if (ctx.id === 214 && ctx.p.sequenceId < 5 && m <= 20) return;
  if (!dispatch.ground && (m === 11 || m === 12)) return;
  if (
    egoWord & 112 & ctx.heldButtons &&
    !reuse &&
    !(egoWord & (ctx.bufferedButtons | ctx.freshButtons))
  )
    return;
  if (isDashAttack(m) && dispatch.id !== 200) return;
  const expected = targetAt(dispatch, m, 0);
  if (!expected) return;
  dispatch.words[0] = egoWord;
  if (isSpecial(m) && specialCommand(dispatch, 1, 0, 0) !== m) return;
  if (m >= 8 && m <= 20 && movementCommand(dispatch, 1, 0, 0) !== expected) return;
  return command([world(egoWord, dispatch.facing)], expected);
}

/** Check only the current air-attack release, without building another mask. */
export function staticAirAttackOpen(f: PlannerFacts, data: BattleData, options: Options) {
  if (f.grounded || freezeTicks(f)) return false;
  const ctx = prepare(f, data, options);
  const dispatch = ctx.checkRecovery ? boundary(ctx, f) : ctx;
  return AIR_ATTACK_PROBES.some(
    (m) => (compileForecast(ctx, m) && ctx.accepted[0] === 0) || !!instant(ctx, dispatch, m),
  );
}

/** Complete plans in world coordinates. No state, player memory or simulator session is retained. */
export function planYoumuStatic(f: PlannerFacts, data: BattleData, options: Options = {}) {
  const ctx = prepare(f, data, options);
  const y = f.youmu!;
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT);
  const delayMask = options.delayMask ?? new Uint8Array(MACRO_COUNT);
  macroMask.fill(0);
  delayMask.fill(0);
  const plans = new Array<(MacroPlan | undefined)[] | undefined>(MACRO_COUNT);
  const result: MacroMasks & { plans: typeof plans } = {
    macroMask,
    delayMask,
    plans,
    legalMacroCount: 0,
    isCancelContext: false,
  };
  const gate = options.myonDeliveryGate ?? (ctx.v4 || !!options.v3);
  const delivery = { present: !!y.myon, busy: gate ? staticMyonBusy(y.myon, f, data) : 0 };
  function add(m: number, b: number, plan: MacroPlan, cancel = false) {
    if (
      gate &&
      !plan.hold &&
      ((m >= 37 && m <= 39) || m === 49 || m === 50) &&
      !canDeliverMyon(data, ctx.freeze, plan.expected, plan.elapsed - ctx.freeze - 1, delivery)
    )
      return;
    if (!macroMask[m]) result.legalMacroCount++;
    macroMask[m] = 1;
    delayMask[m] |= 1 << b;
    (plans[m] ??= [])[b] = plan;
    result.isCancelContext ||= cancel;
  }
  add(0, 0, hold);
  // A contact already overlapping a locked attack resolves before
  // input. Defer the decision until the new hit/guard state is visible.
  if (ctx.cancel && incomingContact(f, data)) {
    if (ctx.v4) result.comboCardDecision = false;
    return result;
  }
  const defense = ctx.v4 && ctx.defensePlanVersion >= 2;
  if (ctx.fighting && defense && ctx.guard) guardPlans(ctx, add);
  const dispatch = ctx.checkRecovery ? boundary(ctx, f) : ctx;
  const airShot = (f.actionId === 404 || f.actionId === 406) && f.sequenceId === 0;
  const shotWindow =
    airShot && f.projectiles.length ? buildTimeline(f, data).ticks.length : HORIZON;
  const shotLanding =
    airShot || ((f.actionId === 414 || f.actionId === 415 || f.actionId === 416) && f.speedY < 0);
  for (let m = 1; ctx.fighting && m < MACRO_COUNT; m++) {
    if (holdAllowed(ctx, m)) {
      add(m, 0, hold);
      continue;
    }
    if (
      isHold(m) ||
      (m === 44 && !ctx.variants[0]) ||
      (m === 51 && !ctx.affordable) ||
      (m === 54 && !ctx.skillCard)
    )
      continue;
    if (m >= 21 && m <= 24 && (!ctx.guard || defense)) continue;
    if (m >= 25 && m <= 27 && !(ctx.id >= 50 && ctx.id < 150)) continue;
    if (defense && ctx.guard && m >= 8 && m <= 10) continue;
    if (defense && (m === 54 || (m === 51 && (y.spellcard || f.buffered & 512)))) {
      cardPlans(ctx, f, m, add);
      continue;
    }
    if (m === 52 && ctx.v4) {
      if (
        f.actionId <= 599 &&
        f.handSize >= 2 &&
        !f.cardLocked &&
        ctx.handStable &&
        (y.chordsDisabled || f.changeCard < 2 || !(y.meaningfulCharge & 48))
      )
        add(m, 0, command([AB], -52, Math.max(ctx.freeze, Number(!!(y.held & AB)))));
      continue;
    }
    // Air shots enter a separate PAT recovery sequence on landing.
    if (shotLanding && m >= 8 && m <= 20 && f.grounded && f.speedY < 0) continue;
    const scheduled = compileForecast(ctx, m);
    if (!scheduled || ctx.accepted[0] > 0) {
      const immediate = instant(ctx, dispatch, m);
      if (immediate) {
        add(m, 0, immediate, ctx.cancel && m !== 52);
        continue;
      }
    }
    if (!scheduled) continue;
    for (let b = 0; b < DELAY_BUCKETS.length; b++) {
      const tick = ctx.accepted[b];
      if (tick < 0 || (airShot && m >= 8 && m <= 20 && tick >= shotWindow)) continue;
      const count = ctx.lengths[b];
      const face = (m === 25 || m === 26) && !ctx.ground ? ctx.front : f.facing;
      const words = [];
      for (let j = 0; j < count; j++) words.push(world(ctx.planWords[b * 5 + j], face));
      add(
        m,
        b,
        command(words, ctx.expected[b], ctx.freeze + tick + 1 - count),
        ctx.cancel && m !== 52,
      );
    }
  }
  if (ctx.v4) result.comboCardDecision = Boolean(macroMask[52] && ctx.cancel);
  return result;
}

export function planYoumuStaticFromState(
  state: BattleState,
  side: Side,
  data: BattleData,
  options: Options = {},
) {
  return planYoumuStatic(extractBattleFacts(state, side, data), data, options);
}
