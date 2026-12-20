import { spellGuard } from './spell-guard.ts';
import { upcomingShots } from './guard-pressure.ts';
import type { MacroPlan } from '../../../contracts/index.ts';
import { moveSequences } from '../../../battle/queries/index.ts';
import { sequenceRing } from '../../mechanics/youmu.ts';
import { DELAY_BUCKETS } from '../../vocabulary.ts';
import type { PlannerFacts } from './facts.ts';
import { intersects } from './timeline.ts';
import { BE_GROUND, BE_WORD, D, JUMP, world, type Rules } from './youmu-rules.ts';

type Add = (macro: number, bucket: number, plan: MacroPlan, cancel?: boolean) => void;
const last = DELAY_BUCKETS[DELAY_BUCKETS.length - 1];
const clamp = (x: number) => Math.max(40, Math.min(1240, x));

// A DD command matches any two D-only edges in the 15 input words including
// the dispatch word (RV, tqi). Time in hitstop consumes history too.
function lastEdges(history: readonly number[]) {
  let recent = -15,
    prior = -15;
  for (let i = 1; i <= 14 && i <= history.length; i++) {
    if ((history[history.length - i] & 240) !== D) continue;
    if (recent === -15) recent = -i;
    else {
      prior = -i;
      break;
    }
  }
  return { recent, prior };
}

export function guardPlans(ctx: Rules, add: Add, f: PlannerFacts) {
  if (f.opponentAction >= 600 && f.opponentAction <= 689) {
    const projected = spellGuard(ctx, f);
    if (projected) ({ ctx, f } = projected);
  }
  const { id, ground, front, data } = ctx;
  const seq = sequenceRing(data, id)?.[f.sequenceId];
  if (!seq) return;
  const low = !!(f.prevWord & 2) || (id >= 154 && id <= 157) || id >= 163;
  const guard = world(4, front) | (low ? 2 : 0);
  const { recent, prior } = lastEdges(f.history);
  const canEscape = id <= 158 && (f.maxSpirit >= 200 || f.weather === 0);
  let enemy = moveSequences(data, f.opponentCharacter, f.opponentAction);
  const spell = f.opponentAction >= 600 && f.opponentAction <= 689;
  let spellSequence = f.opponentSequence;
  let enemyPose = f.opponentPose,
    enemySub = f.opponentFrame;
  let opponent: NonNullable<typeof enemy>[number] | undefined = enemy?.[f.opponentSequence];
  let connected = !!f.opponentCollision;
  let pending =
    f.opponentBufferedA && connected && f.opponentBufferTimer > f.opponentHitstop
      ? (
          {
            300: 320,
            320: 321,
            321: 322,
            322: 323,
            330: 330,
            303: f.opponentBufferedDown ? 303 : 0,
          } as Record<number, number>
        )[f.opponentAction]
      : 0;
  const projectiles = f.projectiles.map((b) => (b.cadence ? { ...b } : b));
  upcomingShots(data, f, projectiles);
  let x = f.positionX,
    y = f.positionY,
    vx = f.speedX,
    vy = f.speedY;
  let facing: number = f.facing;
  let pose = f.poseId,
    sub = f.poseFrame;
  let freeze = (f.sakuyaSlow ? f.hitstop : ctx.freeze) + Math.max(0, f.opponentAttackLock),
    active = 0,
    spent = 0,
    spirit = f.spirit;
  // Integrate horizontal travel after collision checks, with PAT impulses on entry.
  let enemyX = f.positionX + f.relativeX;
  let speed = (f.speedX + f.relativeSpeedX) * f.opponentFacing;
  let enemyId = f.opponentAction,
    seqId = f.opponentSequence;
  const c = f.opponentCharacter;
  const lunge = c === 14 && (enemyId === 560 || enemyId === 561);
  let enemyFreeze = f.opponentHitstop,
    enemyAge = 0;
  const ready: number[] = [],
    back: number[] = [],
    graze: number[] = [];
  const waits = [0],
    directions = [facing];
  // guardEscapeWaits counts active ticks, even the tick with a new hit.
  // Offset zero has no leading wait. The last BE recipe can add two words.
  for (let wall = 0; wall < 182 && active <= last + 2; wall++) {
    // Sakuya's cy timer writes a one-tick stop on every even update.
    // IJ decrements hitstop only when the next update is not stopped.
    const slow = (f.sakuyaSlow ?? 0) - wall;
    const frozen = freeze > 0 || (slow > 0 && !!(slow & 1));
    const otherX = enemyX;
    const otherY = Math.max(
      0,
      f.opponentY +
        f.opponentSpeedY * enemyAge -
        (f.opponentGravity * enemyAge * (enemyAge + 1)) / 2,
    );
    const hurt = seq.poses[pose].hurtBoxes;
    const enemyStopped = enemyFreeze > 0;
    const old = opponent?.poses[enemyPose];
    if (enemyFreeze) enemyFreeze--;
    else if (opponent && old) {
      const oldPose = enemyPose;
      if (++enemySub >= old.duration) {
        enemySub = 0;
        if (++enemyPose >= opponent.poses.length) {
          enemyPose = 0;
          if (!opponent.isLoop)
            opponent = lunge ? enemy?.[++seqId] : spell ? enemy?.[++spellSequence] : undefined;
        }
      }
      const entered = !enemySub && enemyPose !== oldPose;
      // M4i advances directly to the strike sequence at close range.
      if (lunge) {
        if (seqId === 0 && entered && enemyPose === 1) speed = enemyId === 560 ? 10 : 15;
        if (seqId === 2) speed = Math.max(0, speed - 0.75);
        if (seqId === 1 && (Math.abs(otherX - x) <= 200 || enemySub >= (enemyId === 560 ? 4 : 8))) {
          opponent = enemy?.[++seqId];
          enemyPose = enemySub = 0;
          speed = 25;
        }
      }
      // Qb0, wCn, lR0, aU0, tY0, jL0 and Azn.
      if (c === 9 && enemyId === 304) {
        if (entered && enemyPose === (seqId ? 1 : 4)) speed = seqId ? 22.5 : 15;
        if (enemyPose >= (seqId ? 3 : 6)) speed = Math.max(0, speed - 0.5);
      }
      if (c === 17 && enemyId === 302) {
        if (entered && enemyPose === 1) speed = seqId ? 18.5 : 10;
        if (entered && !seqId && enemyPose === 5) speed = 17.5;
        speed = Math.max(0, speed - 1);
      }
      if (c === 14 && enemyId === 320) {
        if (entered && enemyPose === 2) speed = 17.5;
        else if (oldPose >= 2) speed = Math.max(0, speed - 3);
      }
      if (c === 6 && enemyId === 304)
        speed = entered && enemyPose === 4 ? 25 : Math.max(0, speed - 0.9);
      if (c === 6 && enemyId === 321) {
        if (oldPose > 3) speed = Math.max(0, speed - 1.5);
        if (entered && enemyPose === 7) {
          connected = false;
          speed = 10;
        }
      }
      if (c === 17 && enemyId === 308 && entered && enemyPose === 7) connected = false;
      if (c === 0 && enemyId === 302)
        speed = entered && enemyPose === (seqId ? 1 : 3) ? 20 : Math.max(0, speed - 1.5);
      if (c === 5 && enemyId === 304) {
        if (entered && enemyPose === (seqId ? 1 : 5)) speed = seqId ? 15 : 10;
        if (enemyPose >= (seqId ? 2 : 5)) speed = Math.max(0, speed - 2);
      }
      // M checks current height after gravity but before the next movement.
      if (otherY <= 0 && f.opponentSpeedY < f.opponentGravity * (enemyAge + 1)) {
        if ((c === 6 && enemyId === 325) || (c === 17 && enemyId === 308)) opponent = undefined;
        if (
          (c === 2 && enemyId === 302 && (seqId === 1 || seqId === 3)) ||
          (c === 5 && enemyId === 307 && !seqId)
        ) {
          opponent = enemy?.[++seqId];
          enemyPose = enemySub = 0;
          speed = c === 2 ? 0 : speed / 2;
        }
      }
    }
    const melee = opponent?.poses[enemyPose];
    const attack =
      !connected &&
      !enemyStopped &&
      melee?.hitBoxes.length &&
      intersects(facing, hurt, otherX - x, otherY - y, f.opponentFacing, melee.hitBoxes)
        ? { ...melee, attackFlags: melee.attackFlags.value }
        : undefined;
    let projectile;
    for (let i = 0; i < projectiles.length; i++) {
      const b = projectiles[i];
      if (spent & (1 << i) || wall < b.hitstop + (b.rearm ?? 0)) continue;
      const age = Math.max(0, wall - b.hitstop - f.timeStop);
      if (intersects(facing, hurt, b.x + b.vx * age - x, b.y + b.vy * age - y, b.face, b.boxes)) {
        if (b.cadence && b.remaining && --b.remaining > 0) {
          b.hitstop = wall + b.cadence;
          b.rearm = 0;
          b.x += b.vx * (age + b.cadence);
          b.y += b.vy * (age + b.cadence);
        } else spent |= 1 << i;
        projectile ??= b;
      }
    }
    if (!enemyStopped) {
      enemyAge++;
      enemyX = clamp(enemyX + speed * f.opponentFacing);
      // The opponent polls the buffered attack after the animation update.
      if (pending && melee?.cancellable && wall < f.opponentBufferTimer) {
        enemy = moveSequences(data, f.opponentCharacter, pending);
        opponent = enemy?.[0];
        enemyId = pending;
        seqId = 0;
        enemyPose = enemySub = pending = 0;
        connected = false;
      }
    }
    const hit = projectile ?? attack;
    if (hit) {
      // nj / hBi select high, low, wrong or air guard. A new action
      // ends the held-guard search; another block of this action resets PAT.
      const flags = hit.attackFlags;
      // JA uses the dispatched move's own invulnerability on the contact
      // tick. Ground BE4 (224) is invulnerable from pose zero.
      if (
        canEscape &&
        ground &&
        !frozen &&
        !(spell && opponent) &&
        (pose + 1 < seq.poses.length || sub + 1 < seq.poses[pose].duration)
      ) {
        const inv = sequenceRing(data, 224)?.[0]?.poses[0]?.flags;
        if (flags & 4194304 ? inv?.projectileInvincible && !(flags & 262144) : inv?.meleeInvincible)
          back[wall] = facing;
        // Forward, up and down escapes graze from the first pose.
        if (flags & 4194304 && !(flags & 8388608) && (!(flags & 16777216) || spirit >= 4))
          graze[wall] = facing;
      }
      const correct = flags & (low ? 4 : 2);
      const next = !ground
        ? 158
        : hit.attackLevel + (low ? (correct ? 154 : 163) : correct ? 150 : 159);
      if (next !== id || flags & 16 || (!ground && !(flags & 8))) break;
      if (flags & 4194304 || !correct || !ground) {
        spirit -= hit.spiritDamage * (correct || !ground ? 1 : 2);
        if (spirit <= 0 && hit.spiritDamage) break;
      }
      if (!projectile) {
        connected = true;
        enemyFreeze = Math.max(0, attack!.onBlockPlayerStun - 1);
      }
      facing = Math.sign(otherX - x) || facing;
      pose = sub = 0;
      freeze = Math.max(0, hit.onBlockEnemyStun - 1);
      vx = -facing * (ground ? [6, 10, 13, 14.5][hit.attackLevel] : 6);
      vy = ground ? 0 : 12;
    } else if (frozen) {
      if (freeze && (slow <= 0 || slow & 1)) freeze--;
    } else {
      if (!ground && y <= 0 && vy <= 0) break;
      if (++sub >= seq.poses[pose].duration) {
        sub = 0;
        if (++pose === seq.poses.length) {
          if (ground && active <= last && waits[active] === wall) {
            const bucket = active;
            for (let m = 8; m <= 10; m++) {
              if (m !== 8 && f.relativeX * facing < 0) continue;
              add(
                m,
                bucket,
                {
                  words: [world(D | JUMP[m - 8], facing)],
                  expected: m + 200,
                  wait: wall,
                  elapsed: wall + 1,
                  ...(wall ? { waitWord: guard } : {}),
                },
                true,
              );
            }
          }
          break;
        }
      }
      if (ground) vx = facing * Math.min(0, vx * facing + 0.6);
      else vy -= f.gravityY;
      x = clamp(x + vx);
      y = Math.max(0, y + vy);
    }
    if (canEscape && !freeze && !frozen && !(spell && opponent)) {
      ready[wall] = facing;
      // A pre-existing DD can fire even while only holding back.
      if (prior >= wall - 14) break;
    }
    if (!frozen) {
      active++;
      waits.push(wall + 1);
      directions.push(facing);
    }
  }
  if (!canEscape) return;
  for (const [bucket, offset] of DELAY_BUCKETS.entries()) {
    const wait = waits[offset];
    if (wait === undefined || wait > 180) break;
    const held = !wait && !!(f.prevWord & D);
    const first = held ? recent : wait;
    const end = wait + (held ? 1 : 2);
    // The generic recipe tries the single press before the release/repress
    // variant. A prefix that dispatches early cannot reach the last word.
    const face = directions[offset];
    for (let m = id === 158 ? 23 : 21; m <= 24; m++) {
      const direct =
        (ready[wait] || (m === 24 ? back[wait] : graze[wait])) &&
        (held ? prior : recent) >= wait - 14;
      if (
        !direct &&
        (!(ready[end] || (m === 24 ? back[end] : graze[end])) ||
          first < end - 14 ||
          (!held && ready[wait + 1] && recent >= wait + 1 - 14))
      )
        continue;
      const press = world(D | BE_WORD[m - 21], face);
      const words = direct ? [press] : held ? [guard, press] : [guard | D, guard, press];
      const expected = id === 158 ? (m === 23 ? 226 : 225) : BE_GROUND[m - 21];
      add(
        m,
        bucket,
        {
          words,
          expected,
          wait,
          elapsed: wait + words.length,
          ...(wait ? { waitWord: guard } : {}),
        },
        true,
      );
    }
  }
}
