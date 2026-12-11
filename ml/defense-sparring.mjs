// 链路 4 · 防守陪练。createDefenseSparringAgent 根据自身、对手和弹体状态逐帧给出输入，支持普通防守风格、受身反应和起身练习。
import { advance, startMatch } from '../battle/engine.mjs';
import { Ca as grounded, W as timeStop, y as short } from '../battle/game-rules.mjs';
import { techDefense } from './specialist-drill.mjs';
import { chargeNormal } from './behavior-telemetry.mjs';
import { hasCoverShot } from './myon.mjs';

const guard = (id) => id >= 150 && id <= 166;
const guardType = (id) => (id === 158 ? 'airGuard' : id >= 159 ? 'wrongBlock' : 'correctBlock');
const melee = (id) => id >= 300 && id < 400;
const airMelee = (id) => id >= 306 && id <= 309;
const hitstun = (id) => id >= 50 && id < 143;
const A = 16,
  C = 64,
  D = 128,
  CARD_ACTIVATE = 512;
const slowGroundBullet = (id) => id === 400 || id === 401 || id === 404;
const earlyProtection = (data, char, action) => {
  let elapsed = 0;
  for (const pose of data.actionSequences(char, action).sequences[0]?.poses ?? []) {
    if (elapsed > 5) break;
    if (pose.flags.meleeInvincible || pose.flags.projectileInvincible || pose.flags.graze)
      return true;
    elapsed += pose.duration;
  }
  return false;
};
const jabCache = new WeakMap();
const jabDirection = (back, input) => [0, back, 2][input];

// Same input candidates as the pressure branch probe. Use live dispatch because
// close/far normals and character-specific inputs do not share one action table.
function jabs(data, charId) {
  if (!jabCache.has(data)) jabCache.set(data, new Map());
  const cache = jabCache.get(data);
  if (cache.has(charId)) return cache.get(charId);
  const base = startMatch(data, 5, 17, 14, charId);
  const atRange = (distance) => {
    base.players[0].positionX = 500;
    base.players[1].positionX = 500 + distance;
    const trials = [];
    for (let input = 0; input < 3; input++) {
      let state = base;
      for (let tick = 1; tick <= 35; tick++) {
        state = advance(state, 0, jabDirection(8, input) | (tick % 2 ? A : 0), data, {});
        const p = state.players[1];
        if (p.actionId < 300 || p.actionId >= 400) continue;
        const pose = data.actionSequences(charId, p.actionId).sequences[p.sequenceId]?.poses[
          p.framePoseId ?? p.poseId
        ];
        if (!pose?.hitBoxes.length) continue;
        trials.push({
          input,
          tick,
          reach: Math.max(...pose.hitBoxes.map((box) => box.right)) + 20,
        });
        break;
      }
    }
    return trials.sort((a, b) => a.tick - b.tick);
  };
  const result = [atRange(60), atRange(115)];
  cache.set(charId, result);
  return result;
}

function attackPose(data, char, obj, lookAhead) {
  const poses = data.actionSequences(char, obj.actionId).sequences[obj.sequenceId]?.poses;
  const index = obj.framePoseId ?? obj.poseId;
  if (poses?.[index]?.hitBoxes.length) return { pose: poses[index], active: true };
  if (!lookAhead || !poses) return {};
  for (let i = index + 1; i < poses.length; i++) {
    if (poses[i].hitBoxes.length) return { pose: poses[i], active: false };
  }
  return {};
}

function recoveryFrames(data, p) {
  const poses = data.actionSequences(p.characterId, p.actionId).sequences[p.sequenceId]?.poses;
  if (!poses) return 0;
  const remaining = poses.slice(p.poseId);
  if (remaining.some((pose) => pose.hitBoxes.length)) return 0;
  // 623C's airborne fall loops until landing, then sequence 3 is fixed recovery.
  if (p.actionId === 521 && p.characterId === 5 && p.sequenceId === 2) {
    const fall = Math.ceil(
      (p.speedY + Math.sqrt(p.speedY ** 2 + 2 * p.gravityY * p.positionY)) / p.gravityY,
    );
    const landing = data.actionSequences(5, 521).sequences[3].poses;
    return Math.max(0, fall) + landing.reduce((sum, pose) => sum + pose.duration, 0);
  }
  return remaining.reduce((sum, pose) => sum + pose.duration, 0) - p.poseFrame;
}

function gapResponse(action, contact) {
  if (slowGroundBullet(action) && melee(contact?.normal) && contact.type !== 'airGuard')
    return 'closeBullet';
  if (action === 511 || (action === 510 && contact)) return 'specialGap';
  if (action === 560 && ['correctBlock', 'projectileBlocked'].includes(contact?.type))
    return 'border';
  if (action === 560 && contact?.type === 'wrongBlock') return 'hold';
  if (action >= 400 && action <= 418) {
    if (action === 415 && contact?.type === 'airGuard' && contact.normal === 307) return 'airGap';
    return contact?.type === 'airGuard' && airMelee(contact.normal) ? 'air' : 'groundBullet';
  }
  return null;
}

function overlaps(defender, hurtBoxes, attacker, hitBoxes) {
  const bounds = (p, box) => [
    p.positionX + (p.direction === 1 ? box.left : -box.right),
    p.positionY - box.bottom,
    p.positionX + (p.direction === 1 ? box.right : -box.left),
    p.positionY - box.top,
  ];
  return hitBoxes.some((box) => {
    const [left, bottom, right, top] = bounds(attacker, box);
    return hurtBoxes.some((hurt) => {
      const [x0, y0, x1, y1] = bounds(defender, hurt);
      // Leave room for a projectile moving into range on the next tick.
      return left < x1 + 18 && right > x0 - 18 && bottom < y1 + 8 && top > y0 - 8;
    });
  });
}

// 普通模式有五种配置：masher 抢空档、patient_punisher 等收招反击、be_2dd_escaper 用 2DD 结界逃脱、
// hj_28_escaper 用 28 高跳脱压；adaptive_switcher 在上述四种习惯中切换。
const habits = ['masher', 'patient_punisher', 'be_2dd_escaper', 'hj_28_escaper'];
export const normalDefenseProfiles = Object.freeze([...habits, 'adaptive_switcher']);

function nextStrike(data, q) {
  const poses = data.actionSequences(q.characterId, q.actionId).sequences[q.sequenceId]?.poses;
  const index = q.framePoseId ?? q.poseId;
  if (!poses?.[index]) return Infinity;
  let ticks = 0;
  for (let i = index; i < poses.length; i++) {
    if (poses[i].hitBoxes.length) return ticks;
    ticks += Math.max(0, poses[i].duration - (i === index ? q.poseFrame : 0));
  }
  return Infinity;
}

function punishableTail(data, q, blockedDP) {
  if (blockedDP) return recoveryFrames(data, q);
  const poses = data.actionSequences(q.characterId, q.actionId).sequences[q.sequenceId]?.poses;
  if (!poses || poses.slice(q.poseId).some((p) => p.hitBoxes.length)) return 0;
  let frames = 0;
  for (let i = q.poseId; i < poses.length; i++) {
    const pose = poses[i];
    if (pose.cancellable || pose.highJumpCancellable || pose.flags?.guardAvailable) break;
    frames += Math.max(0, pose.duration - (i === q.poseId ? q.poseFrame : 0));
  }
  return frames;
}

// The controller owns only pressure responses. An attached normal policy regains
// the next decision after an escape or a hit. Standalone sparring uses live words.
function normalSparringAgent({ side, charId, data, rng, profile, normalPolicy, onStyleSwitch }) {
  const jab = jabs(data, charId);
  let style,
    dwell,
    episodes,
    caught,
    inHit,
    inPressure,
    lastGuard,
    lastHP,
    lastAction,
    lastFrame,
    sawActive,
    blockedDP,
    lastGuardedDP,
    escapeTried,
    gapTried,
    punishTried,
    dashTried,
    queued,
    expected,
    issued,
    following,
    chain,
    previousRound;
  function clearRound() {
    inPressure = false;
    inHit = false;
    lastGuard = -Infinity;
    lastHP = undefined;
    lastAction = undefined;
    lastFrame = -1;
    sawActive = false;
    blockedDP = false;
    lastGuardedDP = undefined;
    escapeTried = false;
    gapTried = false;
    punishTried = false;
    dashTried = false;
    queued = [];
    expected = null;
    issued = -Infinity;
    following = -Infinity;
    chain = -Infinity;
  }
  function reset(nextRng = rng) {
    rng = nextRng;
    style = profile === 'adaptive_switcher' ? habits[Math.floor(rng() * habits.length)] : profile;
    dwell = 2 + Math.floor(rng() * 3);
    episodes = 0;
    caught = false;
    previousRound = undefined;
    clearRound();
    normalPolicy?.reset?.(rng);
  }
  reset();

  function word(state) {
    const p = state.players[side],
      q = state.players[1 - side],
      frame = state.frame;
    if (p.characterId !== charId) throw Error('Sparring character mismatch');
    if (previousRound !== state.currentRound) {
      clearRound();
      previousRound = state.currentRound;
    }
    const distance = Math.abs(p.positionX - q.positionX),
      height = Math.abs(p.positionY - q.positionY);
    const back =
      p.positionX === q.positionX ? (p.direction === 1 ? 4 : 8) : p.positionX > q.positionX ? 8 : 4;
    const forward = back ^ 12,
      blocking = guard(p.actionId);
    const newMove = q.actionId !== lastAction || (q.currentFrame < lastFrame && q.sequenceId === 0);
    if (newMove) {
      sawActive = false;
      blockedDP = false;
      punishTried = false;
      dashTried = false;
      lastAction = q.actionId;
    }
    lastFrame = q.currentFrame;
    const enemyAttack = q.actionId >= 300 && q.actionId < 690;
    const attack = enemyAttack ? attackPose(data, q.characterId, q, true) : {};
    sawActive ||= !!attack.active;
    if (lastGuardedDP !== undefined) {
      if (q.characterId === 5 && q.actionId === 521) blockedDP = true;
      lastGuardedDP = undefined;
    }
    if (blocking) {
      if (!inPressure || frame - lastGuard > 1) {
        escapeTried = false;
        gapTried = false;
      }
      inPressure = true;
      lastGuard = frame;
      if (q.characterId === 5 && q.actionId === 521 && q.collisionType !== 0) blockedDP = true;
    } else if (inPressure && frame - lastGuard >= 30) {
      inPressure = false;
      episodes++;
    }
    if (lastHP !== undefined && p.hp < lastHP && hitstun(p.actionId) && !inHit) caught = true;
    lastHP = p.hp;
    inHit = hitstun(p.actionId);
    if (inHit) {
      queued = [];
      expected = null;
      following = -Infinity;
      chain = -Infinity;
    }
    // 被抓或结束了指定次数的受压过程后才考虑换风格；仍在受击、发送指令串或等待动作确认时推迟切换。
    if (
      profile === 'adaptive_switcher' &&
      (caught || episodes >= dwell) &&
      !inHit &&
      !queued.length &&
      !expected
    ) {
      const from = style,
        choices = habits.filter((h) => h !== from);
      style = choices[Math.floor(rng() * choices.length)];
      onStyleSwitch?.({
        frame,
        round: state.currentRound,
        from,
        to: style,
        reason: caught ? 'caught' : 'pressureEpisodes',
      });
      dwell = 2 + Math.floor(rng() * 3);
      episodes = 0;
      caught = false;
    }
    const ground = grounded({ state, data }, p);
    const free = ground && p.actionId <= 5;
    const candidate = jab[Number(distance > 90)].find((j) => j.reach >= distance);
    const hurt = data.actionSequences(charId, p.actionId).sequences[p.sequenceId]?.poses[
      p.framePoseId ?? p.poseId
    ]?.hurtBoxes;
    let incoming;
    for (const obj of state.objectManagers[1 - side].slots) {
      if (
        !obj ||
        obj.collisionLimit <= 0 ||
        obj.collisionType !== 0 ||
        Math.abs(obj.positionX - p.positionX) > 155 ||
        Math.abs(obj.positionY - p.positionY) > 150
      )
        continue;
      const shot = attackPose(data, q.characterId, obj, false).pose;
      if (obj.customRect || (shot && hurt && overlaps(p, hurt, obj, shot.hitBoxes))) {
        incoming = shot ?? obj;
        break;
      }
    }
    const flags = (attack.pose ?? incoming)?.attackFlags;
    const hold =
      back |
      ((flags?.lowHit && !flags.midHit) || (blocking && [154, 155, 156, 157].includes(p.actionId))
        ? 2
        : 0);
    if (
      expected &&
      (expected === '2dd'
        ? p.actionId === 220
        : expected === '28'
          ? p.actionId >= 208 && p.actionId <= 212
          : p.actionId === 200)
    ) {
      following = frame + 45;
      expected = null;
      queued = [];
    }
    if (expected && frame - issued > 15) {
      expected = null;
      queued = [];
    }
    if (inHit || p.hitstop || short(q, timeStop) > 0) return hold;
    if (queued.length) return queued.shift();
    if (following >= frame) {
      if (normalPolicy) return normalPolicy.word(state);
      if (height < 120 && ((free && candidate) || (!ground && distance <= 125)))
        return p.prevWord & A ? 0 : A;
      return ground ? forward : 0;
    }
    if (chain >= frame && hitstun(q.actionId)) {
      if (normalPolicy) return normalPolicy.word(state);
      return p.prevWord & A ? 0 : A;
    }
    const jabWord = () => {
      chain = frame + 60;
      return jabDirection(back, candidate.input) | A;
    };
    const issue = (method, words) => {
      expected = method;
      issued = frame;
      queued = words.slice(1);
      return words[0];
    };
    if (blocking) {
      if (
        !escapeTried &&
        style === 'be_2dd_escaper' &&
        ground &&
        p.actionId <= 157 &&
        p.maxSpirit >= 200
      ) {
        escapeTried = true;
        if (rng() < 0.75)
          return issue('2dd', p.prevWord & D ? [2, 2 | D, 2, 2 | D] : [2 | D, 2, 2 | D]);
      }
      return hold;
    }
    const bigDP = q.characterId === 5 && q.actionId === 521 && blockedDP;
    const recovery =
      enemyAttack && (sawActive || q.collisionType !== 0 || (bigDP && q.sequenceId >= 2))
        ? punishableTail(data, q, bigDP)
        : 0;
    const landing =
      candidate &&
      (q.positionY === 0 ||
        q.positionY +
          q.speedY * candidate.tick -
          (Math.max(0, q.gravityY) * candidate.tick * (candidate.tick + 1)) / 2 <=
          -20);
    if (
      free &&
      !incoming &&
      !punishTried &&
      candidate &&
      recovery >= Math.max(15, candidate.tick) &&
      (bigDP ? landing : q.positionY < 75)
    ) {
      punishTried = true;
      if (rng() < (style === 'patient_punisher' ? 0.95 : 0.75)) return jabWord();
    }
    if (free && inPressure) {
      if (
        style === 'hj_28_escaper' &&
        !escapeTried &&
        !attack.active &&
        (!attack.pose || nextStrike(data, q) > 2)
      ) {
        escapeTried = true;
        // Long crouch-blocks age out of the motion buffer. Release down to
        // create a fresh down edge before the literal up input.
        if (rng() < 0.75) return issue('28', [0, 2, 1]);
      }
      if (
        !gapTried &&
        !incoming &&
        candidate &&
        height < 100 &&
        (!enemyAttack || nextStrike(data, q) >= candidate.tick)
      ) {
        gapTried = true;
        if (rng() < (style === 'masher' ? 0.75 : 0.05)) return jabWord();
      }
      if (!dashTried && !incoming && !attack.active && q.actionId >= 400 && q.actionId < 500) {
        dashTried = true;
        if (rng() < 0.35)
          return issue('6D', p.prevWord & D ? [forward, forward | D] : [forward | D]);
      }
    }
    if (inPressure || incoming || (enemyAttack && distance < 275)) return hold;
    if (normalPolicy) return normalPolicy.word(state);
    if (candidate && height < 100 && free && !(p.prevWord & A)) return jabWord();
    return free ? forward : 0;
  }
  return {
    reset,
    word,
    currentStyle: () => style,
    event(e) {
      normalPolicy?.event?.(e);
      if (e.side === side && e.kind === 'blockedContact' && e.actionId === 521)
        lastGuardedDP = true;
      if (e.side === side && e.kind === 'guardCrush') caught = true;
      if (e.side === 1 - side && e.kind === 'comboHit' && e.amount > 0 && !inHit) caught = true;
    },
  };
}

export function createDefenseSparringAgent({
  side,
  charId,
  data,
  rng,
  profile = {},
  normalPolicy,
  onStyleSwitch,
}) {
  if (![0, 1].includes(side) || typeof rng !== 'function')
    throw Error('Expected defender side and seeded RNG');
  if (normalDefenseProfiles.includes(profile))
    return normalSparringAgent({ side, charId, data, rng, profile, normalPolicy, onStyleSwitch });
  if (profile === 'tech_reactive') {
    let defend;
    function reset(nextRng = rng) {
      rng = nextRng;
      defend = techDefense({ rng });
    }
    reset();
    return { reset, word: (state) => defend(state, side) };
  }
  if (profile === 'okizeme' || profile === 'wakeupMix') profile = { wakeupMix: true };
  const turtle = profile === 'iron_turtle';
  if (turtle) profile = { accuracy: 0.98, mash: 0.001, punish: 0.005, escape: 0.001 };
  else if (typeof profile !== 'object' || !profile) throw Error('Unknown sparring profile');
  const jab = jabs(data, charId);
  const reversalCards = new Set(
    [...data.cardTable(charId)]
      .filter(
        ([id]) =>
          (charId === 5 && id === 101) || (id >= 200 && earlyProtection(data, charId, id + 400)),
      )
      .map(([id]) => id),
  );
  let settings, memory;
  function reset(nextRng = rng) {
    rng = nextRng;
    settings = {
      accuracy: 0.82 + rng() * 0.12,
      mash: 0.18 + rng() * 0.49,
      punish: 0.98,
      escape: 0.24 + rng() * 0.43,
      spirit: 400 + Math.floor(rng() * 251),
      blocks: 3 + Math.floor(rng() * 3),
      graze: 0.8,
      airEscape: 0.8,
      closeGraze: 0.9,
      grazeDP: 0.5,
      reversalCard: 0.4,
      ...profile,
    };
    memory = {
      words: [],
      hits: 0,
      lastBlock: -Infinity,
      nextAttempt: 0,
      action: null,
      animation: -1,
      mistake: false,
      approaching: false,
      hitstop: 0,
      wasGuard: false,
    };
  }
  reset();
  function word(state) {
    const p = state.players[side],
      q = state.players[1 - side],
      m = memory;
    if (p.characterId !== charId) throw Error('Sparring character mismatch');
    const youmu = q.characterId === 5;
    const back =
      p.positionX === q.positionX ? (p.direction === 1 ? 4 : 8) : p.positionX > q.positionX ? 8 : 4;
    const forward = back ^ 12,
      distance = Math.abs(p.positionX - q.positionX);
    if (settings.wakeupMix) {
      if ([95, 96, 97, 98].includes(p.actionId)) {
        m.wakeup ??= Math.floor(rng() * 6);
        m.words.length = 0;
        if (m.wakeup < 2) return (m.wakeup === 0 ? forward : back) | (p.prevWord & A ? 32 : A);
        return 0;
      }
      if (m.wakeup !== undefined) {
        if ([197, 198, 199].includes(p.actionId)) return back;
        const choice = m.wakeup;
        m.wakeup = undefined;
        if (p.actionId <= 5) {
          if (choice === 5) {
            m.words = [2, forward | 2 | C];
            return forward;
          }
          return choice === 4 ? 2 | A : choice === 3 ? A : back;
        }
      }
    }
    const blocking = guard(p.actionId),
      normal = melee(q.actionId);
    const chargeAction = youmu && chargeNormal(q.actionId);
    const newMove = q.actionId !== m.action || q.currentFrame < m.animation;
    const projectileBlock = m.blockedProjectile;
    const newBlock = blocking && (!m.wasGuard || p.hitstop > m.hitstop || projectileBlock);
    if (newBlock) {
      m.hits = state.frame - m.lastBlock > 90 ? 1 : m.hits + 1;
      m.lastBlock = state.frame;
      m.contact = {
        type:
          p.actionId === 158
            ? 'airGuard'
            : m.blockedProjectile
              ? 'projectileBlocked'
              : guardType(p.actionId),
        normal: normal ? q.actionId : melee(m.action) ? m.action : m.contact?.normal,
      };
    }
    m.blockedProjectile = false;
    m.wasGuard = blocking;
    m.hitstop = p.hitstop;
    if (newMove) {
      m.mistake = rng() >= settings.accuracy;
      m.sawActive = false;
      m.cardAttempted = false;
      if (q.actionId !== m.action || q.sequenceId === 0) {
        // Sequence 1 starts eleven animation ticks after the input. A cold
        // snapshot in that sequence needs the elapsed sequence-0 ticks too.
        m.chargeAt = state.frame - q.currentFrame - (chargeAction && q.sequenceId === 1 ? 11 : 0);
        m.chargeRead = undefined;
      }
    }
    if (q.actionId !== m.action) {
      if (
        m.dashUntil >= state.frame &&
        (!['air', 'airGap'].includes(m.dashKind) || q.actionId >= 300)
      ) {
        m.dashUntil = undefined;
        m.words.length = 0;
      }
      m.gapStart = state.frame;
      m.response =
        youmu &&
        !turtle &&
        gapResponse(q.actionId, state.frame - m.lastBlock <= 55 ? m.contact : undefined);
      m.gapAttempted = false;
      m.gapCovered = false;
      m.punishDecision = undefined;
    }
    if (newBlock && ['specialGap', 'airGap'].includes(m.response) && projectileBlock)
      m.gapAttempted = true;
    m.action = q.actionId;
    m.animation = q.currentFrame;
    const attack = q.actionId >= 300 ? attackPose(data, q.characterId, q, true) : {};
    m.sawActive ||= !!attack.active;
    let pose = attack.pose;
    let incoming = false,
      nearbyBullet = false;
    const hurtBoxes = data.actionSequences(charId, p.actionId).sequences[p.sequenceId]?.poses[
      p.framePoseId ?? p.poseId
    ]?.hurtBoxes;
    for (const obj of state.objectManagers[1 - side].slots) {
      if (
        !obj ||
        obj.collisionLimit <= 0 ||
        obj.collisionType !== 0 ||
        Math.abs(obj.positionX - p.positionX) > 155 ||
        Math.abs(obj.positionY - p.positionY) > 150
      )
        continue;
      const projectile = attackPose(data, q.characterId, obj, false).pose;
      nearbyBullet ||= !!(obj.customRect || projectile);
      if (
        obj.customRect ||
        (projectile && hurtBoxes && overlaps(p, hurtBoxes, obj, projectile.hitBoxes))
      ) {
        incoming = true;
        pose ??= projectile;
        break;
      }
    }
    const flags = pose?.attackFlags;
    let low = flags?.lowHit && !flags.midHit;
    if (flags && flags.midHit !== flags.lowHit && m.mistake && m.response !== 'hold') low = !low;
    m.gapCovered ||= ['groundBullet', 'closeBullet'].includes(m.response) && incoming;
    const chargeStartup =
      chargeAction && (q.mem?.[2036] || q.sequenceId === 1) && attack.pose && !m.sawActive;
    const coveredCharge = chargeAction && hasCoverShot(state, 1 - side);
    if (
      coveredCharge &&
      (q.sequenceId === 1 || chargeStartup) &&
      state.frame - m.chargeAt >= 18 &&
      !turtle
    ) {
      m.chargeRead ??= rng() < (p.spirit <= 200 ? 0.94 : 0.995);
    }
    if (chargeAction && m.chargeRead) low = q.actionId === 304;
    const hold = back | (low ? 2 : 0);
    if ((coveredCharge || m.chargeRead) && (chargeStartup || q.sequenceId === 1)) {
      m.words.length = 0;
      return hold;
    }
    if (p.hitstop || short(q, timeStop) > 0) return hold;
    if (m.response === 'hold') return hold;
    if (blocking && ['specialGap', 'airGap'].includes(m.response)) return hold;
    if (m.words.length) return m.words.shift();
    // A tap also sets the latch on entry. It clears on the first released frame.
    const nakedCharge =
      chargeStartup && !coveredCharge && !nearbyBullet && (q.sequenceId > 0 || q.currentFrame > 0);
    const ground = grounded({ state, data }, p);
    const free = ground && p.actionId <= 5;
    const airFree = !ground && (p.actionId < 50 || [202, 203, 214].includes(p.actionId));
    const candidate = jab[Number(distance > 90)].find((j) => j.reach >= distance);
    const closeBulletGap =
      m.response === 'closeBullet' && !m.gapCovered && q.currentFrame <= 28 && distance < 260;
    const top = p.hand?.cards[0];
    if (
      !turtle &&
      youmu &&
      free &&
      distance < 260 &&
      !incoming &&
      !attack.active &&
      !m.cardAttempted &&
      state.frame - m.lastBlock <= 55 &&
      melee(m.contact?.normal) &&
      (normal || closeBulletGap || (m.response && !m.gapCovered) || q.actionId <= 5) &&
      reversalCards.has(top?.id) &&
      top.cost <= p.hand.cards.length &&
      !(p.prevWord & CARD_ACTIVATE) &&
      !p.mem[2102]
    ) {
      m.cardAttempted = true;
      if (rng() < settings.reversalCard) return CARD_ACTIVATE;
    }
    if (
      m.chainUntil >= state.frame &&
      melee(p.actionId) &&
      hitstun(q.actionId) &&
      m.chainHits < 3
    ) {
      if (p.comboCount > m.comboCount) {
        m.chainHits++;
        m.comboCount = p.comboCount;
      }
      if (m.chainHits < 3) return p.prevWord & A ? 0 : A;
    }
    const startJab = () => {
      if (p.prevWord & A) return 0;
      m.dashUntil = undefined;
      m.chainUntil = state.frame + 80;
      m.chainHits = 0;
      m.comboCount = 0;
      m.nextAttempt = state.frame + candidate.tick;
      return jabDirection(back, candidate.input) | A;
    };
    if (
      settings.whiffPunish &&
      youmu &&
      normal &&
      !incoming &&
      !nearbyBullet &&
      q.positionY < 90 &&
      distance <= 240 &&
      !q.collisionType &&
      (free || p.actionId === 200 || p.actionId === 204)
    ) {
      const missed =
        m.sawActive &&
        (!attack.active || (hurtBoxes && !overlaps(p, hurtBoxes, q, attack.pose.hitBoxes)));
      let gap = false;
      if (q.actionId === 305 && !m.sawActive && candidate && attack.pose) {
        const poses = data.actionSequences(5, 305).sequences[q.sequenceId].poses;
        const windup =
          poses
            .slice(q.poseId, poses.indexOf(attack.pose))
            .reduce((n, pose) => n + pose.duration, 0) - q.poseFrame;
        gap = windup >= candidate.tick;
      }
      if (missed || gap) {
        if (p.actionId === 200 && distance <= 185) return p.prevWord & A ? forward : forward | A;
        if (candidate) return startJab();
        return forward | D;
      }
    }
    if (m.dashUntil >= state.frame && !hitstun(q.actionId)) {
      if (
        (p.actionId >= 202 && p.actionId <= 203) ||
        p.actionId === 214 ||
        (p.actionId >= 225 && p.actionId <= 226)
      ) {
        m.grazedAt ??= state.frame;
        if (
          state.frame - m.grazedAt >= 4 &&
          distance < 145 &&
          Math.abs(p.positionY - q.positionY) < 125 &&
          !incoming
        ) {
          return p.prevWord & A ? 0 : A;
        }
        return 0;
      }
      if ([200, 204, 223, 224].includes(p.actionId)) {
        m.grazedAt ??= state.frame;
        const passedShot =
          m.dashKind === 'closeBullet'
            ? distance <= 55 || (m.projectileGrazed && distance <= 85)
            : m.dashKind === 'groundBullet'
              ? distance <= 85
              : q.actionId === 560
                ? q.sequenceId >= 2
                : q.currentFrame >= 29 || m.projectileGrazed;
        if (candidate && q.positionY < 70 && passedShot && !incoming) {
          if (p.actionId === 200) return 0;
          if (p.actionId === 204) return startJab();
        }
        return p.actionId === 200 ? forward | D : 0;
      }
      if (free && m.grazedAt !== undefined && candidate && !incoming && q.positionY < 80)
        return startJab();
      if (free && !['air', 'airGap'].includes(m.dashKind)) return forward | D;
      if (airFree && ['air', 'airGap'].includes(m.dashKind)) {
        if (
          distance < 130 &&
          Math.abs(p.positionY - q.positionY) < 125 &&
          m.grazedAt !== undefined &&
          !incoming
        ) {
          return p.prevWord & A ? 0 : A;
        }
        return p.prevWord & D ? 0 : forward | D;
      }
      if (blocking) return hold;
    }
    const groundBulletGap =
      !m.gapCovered &&
      !attack.active &&
      distance >= 70 &&
      distance <= 220 &&
      q.positionY < 165 &&
      q.currentFrame <= 28 &&
      state.frame - m.gapStart <= 28 &&
      state.frame >= m.nextAttempt;
    const airGap = m.response === 'airGap';
    if (
      m.response &&
      !m.gapAttempted &&
      state.frame - m.gapStart <= 40 &&
      (distance <= 250 || closeBulletGap) &&
      (m.response !== 'closeBullet' || closeBulletGap) &&
      (m.response !== 'groundBullet' || groundBulletGap) &&
      (airGap
        ? airFree
        : m.response === 'air'
          ? airFree || p.actionId === 158
          : free || (m.response === 'border' && ground && blocking && p.actionId <= 157))
    ) {
      m.gapAttempted = true;
      const chance =
        m.response === 'closeBullet'
          ? settings.closeGraze
          : m.response === 'specialGap'
            ? Math.max(0.95, settings.graze)
            : airGap
              ? Math.max(0.95, settings.airEscape)
              : m.response === 'air'
                ? settings.airEscape
                : settings.graze;
      if (rng() < chance) {
        if (closeBulletGap && charId === 5 && free && p.spirit >= 200 && rng() < settings.grazeDP) {
          m.words = [2, forward | 2 | C];
          return forward;
        }
        m.dashUntil = state.frame + (airGap || m.response === 'air' ? 85 : 42);
        m.dashKind = m.response;
        m.grazedAt = undefined;
        m.projectileGrazed = false;
        if (airGap || m.response === 'air') {
          if (
            airGap &&
            distance < 105 &&
            Math.abs(p.positionY - q.positionY) < 70 &&
            !incoming &&
            !(p.prevWord & A)
          )
            return A;
          if (airGap) return p.prevWord & D ? forward : forward | D;
          m.words = blocking ? [forward, forward | D] : [forward, 0, forward];
          return blocking ? forward | D : 0;
        }
        if (blocking) m.words = [forward, forward | D];
        return forward | D;
      }
    }
    const stressed =
      p.spirit <= settings.spirit || (m.hits >= settings.blocks && state.frame - m.lastBlock <= 90);
    const canBorderEscape = blocking && p.actionId <= 158;
    const escapeCharge = nakedCharge && (canBorderEscape || (free && (stressed || !candidate)));
    if (
      (stressed || escapeCharge) &&
      distance <= 240 &&
      (escapeCharge || state.frame >= m.nextAttempt) &&
      (free || canBorderEscape)
    ) {
      m.nextAttempt = state.frame + 9;
      if (escapeCharge || rng() < settings.escape) {
        if (blocking) {
          const dir = escapeCharge || rng() < 0.5 ? 2 : back;
          m.words = [dir, dir | 128];
          return dir | 128;
        }
        m.words = [129, 1];
        return 2;
      }
    }
    if (!free || incoming) return hold;
    const youmu623C = youmu && q.actionId === 521;
    const recovery =
      q.actionId >= 300 &&
      q.actionId < 600 &&
      (m.sawActive || normal || q.collisionType !== 0 || (youmu623C && q.sequenceId >= 2))
        ? recoveryFrames(data, q)
        : 0;
    const landingAtJab =
      candidate &&
      (q.positionY === 0 ||
        q.positionY +
          q.speedY * candidate.tick -
          (Math.max(0, q.gravityY) * candidate.tick * (candidate.tick + 1)) / 2 <=
          -20);
    if (
      !turtle &&
      candidate &&
      recovery >= candidate.tick + 8 &&
      state.frame >= m.nextAttempt &&
      (youmu623C ? landingAtJab : q.positionY < 75)
    ) {
      m.punishDecision ??= rng() < settings.punish;
      if (m.punishDecision) return startJab();
    }
    const gap = !attack.active && (normal || q.actionId <= 5 || q.actionId >= 400) && !m.response;
    if (candidate && q.positionY < 100 && gap && (nakedCharge || state.frame >= m.nextAttempt)) {
      m.nextAttempt = state.frame + candidate.tick;
      if (nakedCharge || rng() < (recovery && turtle ? settings.punish : settings.mash)) {
        return jabDirection(back, candidate.input) | A;
      }
    }
    if (distance > 280) m.approaching = true;
    if (distance < 140) m.approaching = false;
    return !turtle && m.approaching && !pose ? forward : hold;
  }
  return {
    reset,
    word,
    event(e) {
      if (e.side !== side) return;
      if (e.kind === 'projectileBlocked') memory.blockedProjectile = true;
      if (e.kind === 'projectileGrazed') memory.projectileGrazed = true;
    },
  };
}
