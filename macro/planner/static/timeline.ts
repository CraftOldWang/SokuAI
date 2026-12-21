import type { BattleData, ActionSequence } from '../../../battle/types.ts';
import { moveSequences } from '../../../battle/queries/index.ts';
import type { PlannerFacts } from './facts.ts';

import { guardHolds } from '../generic-input.ts';
import { leagueMoves } from './league-moves.ts';

export const HORIZON = 24;
export interface PoseTick {
  sequence: number;
  pose: number;
  lock: number;
  cancel: boolean;
  high: boolean;
  tech: boolean;
  grounded: boolean;
  lowRise: boolean;
  released: boolean;
  transition: boolean;
  contact: boolean;
  contactTick: number;
  spirit: number;
  turned: boolean;
}
export interface StaticTimeline {
  guards: number;
  ticks: PoseTick[];
  freeze: number;
  wake: number;
}
function duration(seq?: ActionSequence) {
  return seq?.poses.reduce((n, p) => n + Math.max(1, p.duration), 0) ?? 0;
}
export function freezeTicks(f: Pick<PlannerFacts, 'hitstop' | 'timeStop'>) {
  const spell = Math.max(0, f.timeStop);
  return f.hitstop + spell - Number(f.hitstop > 0 && spell > 0);
}

// The knockdown bounce uses gravity 2. Solve the return to the floor directly,
// then add the prone animation. No long wait loop for a held recovery input.
function wakeFrames(f: PlannerFacts, data: BattleData, ring: ActionSequence[]) {
  if (f.actionId === 98) return duration(ring[0]) - f.currentFrame;
  if (f.actionId !== 97) return 0;
  const prone = duration(moveSequences(data, f.characterId, 98)?.[0]);
  const recovery = duration(ring[3]) + prone;
  if (f.sequenceId === 3) return recovery - f.currentFrame;
  if (f.sequenceId !== 0) return recovery + 1;
  return (
    duration(ring[0]) - f.currentFrame + Math.max(0, Math.ceil(f.bounceVelocity)) + 1 + recovery
  );
}

// Translate the two local PAT rectangles into the same world space.
export function intersects(
  face: number,
  boxes: PlannerFacts['hurt'],
  dx: number,
  dy: number,
  otherFace: number,
  other: PlannerFacts['hurt'],
) {
  for (const a of boxes) {
    const l = face > 0 ? a.left : -a.right,
      r = face > 0 ? a.right : -a.left;
    for (const b of other) {
      if (
        l < dx + (otherFace > 0 ? b.right : -b.left) &&
        r > dx + (otherFace > 0 ? b.left : -b.right) &&
        a.top < b.bottom - dy &&
        a.bottom > b.top - dy
      )
        return true;
    }
  }
  return false;
}
// resolveHits runs after animation, dispatch and object movement and before
// fighter movement. Use the new hurt pose when testing an instant receipt.
export function incomingContact(f: PlannerFacts, data: BattleData, target?: number) {
  if (f.hitstop || f.timeStop || (f.opponentAction < 300 && !f.projectiles.length)) return false;
  const self = moveSequences(data, f.characterId, target ?? f.actionId);
  const seq = self?.[target === undefined ? f.sequenceId % self.length : 0];
  const next = f.poseFrame + 1 >= f.poseDuration ? f.poseId + 1 : (f.framePoseId ?? f.poseId);
  const pose = seq?.poses[target === undefined ? next : 0];
  const hurt = pose?.hurtBoxes;
  if (!hurt?.length) return false;
  if (
    !pose?.flags.meleeInvincible &&
    !f.opponentCollision &&
    f.opponentAction >= 300 &&
    !f.opponentHitstop
  ) {
    const other = moveSequences(data, f.opponentCharacter, f.opponentAction);
    const poses = other?.[f.opponentSequence % other.length]?.poses;
    const current = poses?.[f.opponentPose];
    const hit =
      current &&
      poses?.[f.opponentPose + Number(f.opponentFrame + 1 >= current.duration)]?.hitBoxes;
    if (
      hit?.length &&
      intersects(f.facing, hurt, f.relativeX, f.opponentY - f.positionY, f.opponentFacing, hit)
    )
      return true;
  }
  return f.projectiles.some(
    (b) =>
      !b.hitstop &&
      !(
        pose?.flags.graze &&
        b.attackFlags & 4194304 &&
        !(b.attackFlags & 8388608) &&
        (!(b.attackFlags & 16777216) || f.spirit >= 4)
      ) &&
      !(pose?.flags.projectileInvincible && !(b.attackFlags & 262144)) &&
      intersects(
        f.facing,
        hurt,
        b.x + b.vx - f.positionX,
        b.y + b.vy - f.positionY,
        b.face,
        b.boxes,
      ),
  );
}

// Estimate contact only while a PAT melee box is active. The opponent's
// current hurt boxes are projected with its observed velocity, at most five.
function overlaps(
  f: PlannerFacts,
  x: number,
  y: number,
  i: number,
  hurt: PlannerFacts['hurt'],
  boxes: ActionSequence['poses'][number]['hitBoxes'],
) {
  const dx =
    Math.max(40, Math.min(1240, f.relativeX + (f.relativeSpeedX + f.speedX) * i + f.positionX)) - x;
  const dy =
    Math.max(0, f.opponentY + f.opponentSpeedY * i - (f.opponentGravity * i * (i + 1)) / 2) - y;
  return intersects(f.facing, boxes, dx, dy, f.opponentFacing, hurt);
}

/** Index zero describes input dispatch after the next active animation update. */
export function buildTimeline(f: PlannerFacts, data: BattleData): StaticTimeline {
  const id = f.actionId;
  const ring = moveSequences(data, f.characterId, id) ?? [];
  const freeze = freezeTicks(f);
  const ticks: PoseTick[] = [];
  const wake = wakeFrames(f, data, ring);
  let s = f.sequenceId % ring.length,
    p = f.poseId,
    frame = f.poseFrame;
  let y = f.positionY,
    v = f.speedY,
    ground = f.grounded,
    released = false;
  const c = f.characterId;
  const orb = c === 0 && id >= 500 && id <= 508 && id !== 504;
  const orbAir = orb && (id % 5 === 2 || id % 5 === 3);
  const risingShot = c === 7 && id === 412;
  const airShot = ((id >= 404 && id <= 406) || (id >= 414 && id <= 416)) && ring.length > 1;
  const landingSequence = c === 0 && id < 410 ? 8 : ring.length - 1;
  const dive = c === 6 && (id === 560 || id === 561);
  const landingRecovery =
    ((id >= 306 && id <= 309) || (id >= 404 && id <= 406) || (id >= 414 && id <= 416)) && v < 0;
  let x = f.positionX,
    vx = f.speedX,
    contact = f.collisionType !== 0 && f.collisionType !== 3;
  const pendingShot = !contact && id >= 400 && id < 500 && !f.poseCancellable;
  let spirit = f.spirit,
    sequenceFrame = f.currentFrame;
  let gravity = f.gravityY;
  let landing = false,
    contactTick = -1;
  const opponent =
    id >= 300 && id < 600 ? moveSequences(data, f.opponentCharacter, f.opponentAction) : undefined;
  const incoming = opponent?.[f.opponentSequence % opponent.length]?.poses;
  let op = f.opponentPose,
    of = f.opponentFrame;
  const horizon =
    f.grounded && id <= 5
      ? Math.max(4, ...(leagueMoves[f.characterId]?.dashStart ?? [])) + 1
      : (id >= 300 && id < 600) || (id >= 150 && id <= 166)
        ? HORIZON
        : 5;
  for (let i = 0; i < horizon; i++) {
    const seq = ring[s],
      old = seq?.poses[p];
    if (!old) break;
    const enemy = incoming?.[op];
    if (enemy && ++of >= enemy.duration) {
      op++;
      of = 0;
    }
    if (id >= 300 && id < 600 && !released) {
      // Limit the window to the first predicted interruption. Test before
      // animation dispatch, using the current hurt pose and observed velocities.
      if (
        !f.opponentCollision &&
        enemy?.hitBoxes.length &&
        !contact &&
        intersects(
          f.facing,
          old.hurtBoxes,
          f.relativeX + f.positionX + (f.speedX + f.relativeSpeedX) * i - x,
          Math.max(0, f.opponentY + f.opponentSpeedY * i - (f.opponentGravity * i * (i + 1)) / 2) -
            y,
          f.opponentFacing,
          enemy.hitBoxes,
        )
      )
        break;
      // A released shot can clash with a projectile. Only extrapolate
      // incoming shots through the startup of projectile-cancelling moves.
      if (
        !(c === 0 && id === 414 && (contact || i >= 5)) &&
        f.projectiles.some((b) =>
          intersects(
            f.facing,
            old.hurtBoxes,
            b.x + b.vx * i - x,
            b.y + b.vy * i - y,
            b.face,
            b.boxes,
          ),
        )
      )
        break;
    }
    let transition = false;
    sequenceFrame++;
    if (!released && id >= 300 && id < 400 && !contact && old.hitBoxes.length)
      if (overlaps(f, x, y, i, enemy?.hurtBoxes ?? f.hurt, old.hitBoxes)) {
        contact = true;
        contactTick = i;
      }
    if (!released && ++frame >= old.duration) {
      frame = 0;
      if (++p >= seq.poses.length) {
        p = 0;
        if (!seq.isLoop) {
          transition = true;
          // Alternate charged sequences and landing animations are not
          // continuations of a released normal.
          if (
            s + 1 === ring.length ||
            (orbAir && s === 4) ||
            (airShot && s + 1 === landingSequence) ||
            (c === 7 && (id === 560 || id === 561) && s === 2) ||
            (id >= 400 &&
              id < 500 &&
              !risingShot &&
              (f.characterId !== 0 || s >= 3 || id >= 410)) ||
            (id >= 300 &&
              id < 400 &&
              id !== 306 &&
              id !== 308 &&
              !(c === 2 && id === 302 && s === 0))
          )
            released = true;
          else s++;
        }
      }
    }
    if (
      frame === 0 &&
      ((c === 0 && id === 303 && p < 12) || (c === 7 && id === 308 && p >= 6 && p <= 8))
    )
      contact = false;
    if (frame === 0 && id === 301 && p === 3 && (c === 13 || c === 2))
      vx = (c === 2 ? 20 : 10) * f.facing;
    if (id === 301 && c === 2 && frame === 0 && p === 4) vx = 5 * f.facing;
    if (id === 301 && p > 4 && (c === 13 || c === 2))
      vx = f.facing * Math.max(0, vx * f.facing - 1.5);
    if (orb && !released) {
      if (s === 1 && sequenceFrame >= (id % 5 === 1 ? 8 : id % 5 === 3 ? 12 : 0) && !transition) {
        s = 2;
        p = frame = 0;
        transition = true;
      } else if (s === 3 && sequenceFrame > 10 * (f.flightTimer + (id >= 505 ? 2 : 1))) {
        s = 4;
        p = frame = 0;
        transition = true;
      }
      if (s === 2 && p >= 1) contact = true;
    }
    if (c === 2 && id === 302 && s === 1 && transition) {
      v = 4;
      gravity = 0.8;
      ground = false;
    }
    if (risingShot && transition) {
      if (s === 1) {
        ground = false;
        v = 10;
        gravity = 0.3;
      }
      if (s === 2) {
        gravity = 0;
        v *= 0.25;
        contact = true;
        spirit = Math.max(0, spirit - 200);
      }
      if (s === 3) gravity = 0.3;
    }
    if (((id >= 6 && id <= 8) || (id >= 208 && id <= 212)) && s > 0 && f.sequenceId === 0)
      ground = false;
    if (c === 7 && (id === 560 || id === 561) && s === 1 && f.sequenceId === 1) {
      const elapsed = f.currentFrame + i;
      const min = (id === 560 ? 4 : 8) - (f.skills[3] >= 1 ? 4 : 0);
      vx = f.facing * Math.max(id === 560 ? 9 : 11, vx * f.facing - 0.5);
      const distance = f.relativeX + f.positionX + (f.relativeSpeedX + f.speedX) * i - x;
      if (elapsed >= (id === 560 ? 25 : 40) || (elapsed >= min && distance * f.facing <= 120)) {
        s = f.skills[3] >= 3 ? 3 : 2;
        p = frame = 0;
        transition = true;
      }
    }
    // The dive starts at the wall. Its launch tick belongs to the
    // transition receipt; subsequent movement is read from the live frame.
    if (dive && s === 2 && (x <= 40 || x >= 1240)) {
      s = 3;
      p = frame = 0;
      v = vx = 0;
      transition = true;
    }
    if (
      dive &&
      s === 4 &&
      !transition &&
      (f.collisionType === 7 || f.collisionType === 2 || x <= 40 || x >= 1240)
    )
      break;
    const floating =
      (c === 0 && id === 414 && ((s === 0 && p <= 8) || (s === 2 && p <= 4))) || (orbAir && s < 4);
    if (id > 70 && id < 150 && id !== 97 && id !== 98 && y <= 0 && v < 0) break;
    if (!floating && !landing && y <= 0 && v < 0 && (!ground || landingRecovery || dive)) {
      landing = true;
      ground = true;
      if (((c === 0 && (id === 560 || id === 561)) || (c === 6 && id === 564)) && s < 3) {
        s = 3;
        p = frame = 0;
        v = 0;
        transition = true;
      } else if (airShot && ring[landingSequence] && s < landingSequence) {
        s = landingSequence;
        p = frame = 0;
        v = 0;
        transition = true;
      } else if ((dive || risingShot || orbAir) && s !== 5) {
        s = 5;
        p = frame = 0;
        v = 0;
        transition = true;
      } else if (c === 2 && id === 302 && s === 1) {
        s = 2;
        p = frame = 0;
        v = 0;
        transition = true;
      } else if (s === 0 && ((c === 2 && id === 307) || (c === 6 && (id === 308 || id === 309)))) {
        s = 1;
        p = frame = 0;
        v = 0;
        transition = true;
      } else if (id !== 97 && (id < 180 || id >= 200)) released = true;
    }
    if (
      id === 214 &&
      f.characterId !== 6 &&
      s > 0 &&
      s < (ring.length > 7 ? 9 : 5) &&
      f.flightTimer + i >= 10
    )
      released = true;
    const pose =
      ring[s].poses[i === 0 && frame !== 0 ? (f.framePoseId ?? p) : p] ?? ring[s].poses[p];
    if (!pose) break;
    if (transition) sequenceFrame = 0;
    if (c === 13 && ((id === 415 && p === 9) || (id === 308 && p === 7)) && s === 0 && frame === 0)
      gravity = id === 415 ? 0.5 : 0.6;
    if (!floating && !ground) v -= orbAir || (c === 0 && id === 414) ? 0.6 : gravity;
    if (c === 0 && id === 307 && s === 0 && p === 2 && frame === 0) {
      v = 5;
      vx = 15 * f.facing;
      gravity = 0.35;
    }
    const knives = c === 2 && (id === 404 || id === 406) && s === 0;
    const butterflies = c === 7 && (id === 410 || id === 414 || id === 416) && s === 0;
    if (knives && p === 5 && frame === 0) {
      v = 9;
      gravity = 0.7;
      vx = -6 * f.facing;
    }
    if (
      pendingShot &&
      pose.cancellable &&
      !contact &&
      ((!knives && !butterflies) || frame !== 0 || p > (knives ? 5 : 7))
    ) {
      spirit = Math.max(0, spirit - 200);
      contact = true;
    }
    if (((knives && p === 5) || (butterflies && p === 7)) && frame > 0) contact = true;
    if ((!pendingShot || !contact) && i > f.regenDelay) spirit = Math.min(f.maxSpirit, spirit + 6);
    const turned =
      ((ground && (released || id < 6 || id === 10)) || (id === 214 && released)) &&
      (f.positionX + f.relativeX + (f.speedX + f.relativeSpeedX) * i - x) * f.facing < 0;
    ticks.push({
      sequence: s,
      pose: p,
      lock: released ? 0 : ring[s].actionLock,
      spirit,
      turned,
      contact,
      contactTick,
      cancel: released || pose.cancellable,
      high: !released && pose.highJumpCancellable,
      tech: !(pose.flags.value & 0x100000),
      grounded: ground,
      lowRise: v > 0 && y <= 100,
      released,
      transition,
    });
    y += v;
    x = Math.min(1240, Math.max(40, x + vx));
  }
  const back = (Math.sign(f.relativeX) || f.facing) > 0 ? 4 : 8;
  const guards = guardHolds(f, ring, f.grounded, freeze > 0, f.weather, f.history, back);
  return { ticks, freeze, wake, guards };
}
