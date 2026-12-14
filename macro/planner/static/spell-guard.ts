import { moveSequences } from '../../../battle/queries/index.ts';
import type { Rules } from './youmu-rules.ts';
import type { PlannerFacts } from './facts.ts';
import { intersects } from './timeline.ts';

// RM0 launches 859 seven frames before the first loop. BE0 rearms it
// every six frames. Reblocks arrive inside the ten-frame block stop.
// Once it accelerates out of range, count down the last stop and let
// the ordinary guard clock resume with the spell lock cleared.
function reimuOrb(ctx: Rules, f: PlannerFacts) {
  if (!ctx.ground || (ctx.id !== 152 && ctx.id !== 156) || !f.opponentSequence || !f.hitstop)
    return;
  const age = (f.opponentSequence === 1 ? 0 : 62) + f.opponentCurrentFrame;
  const pose = moveSequences(ctx.data, 0, 859)?.[1].poses[0];
  const hurt = moveSequences(ctx.data, 5, ctx.id)?.[0].poses[0].hurtBoxes;
  if (!pose || !hurt) return;
  const face = f.opponentFacing;
  let freeze = f.hitstop;
  for (let hit = age + f.hitstop + 1 - pose.onBlockEnemyStun + 6; hit <= age + 180; hit += 6) {
    const t = Math.max(0, hit + 7 - 35);
    const dx = f.relativeX + face * (280 + (0.05 * t * (t + 1)) / 2);
    if (!intersects(f.facing, hurt, dx, f.opponentY + 93 - f.positionY, face, pose.hitBoxes)) break;
    freeze = hit - age + pose.onBlockEnemyStun - 1;
  }
  if (freeze < 72 - age) return;
  return {
    ctx: { ...ctx, freeze },
    f: { ...f, opponentAction: 0, opponentSequence: 0, projectiles: [] },
  };
}

export function spellGuard(ctx: Rules, f: PlannerFacts) {
  const { opponentCharacter: c, opponentAction: id, opponentFacing: face } = f;
  if (c === 0 && id === 610) return reimuOrb(ctx, f);
  if (f.opponentSequence) return;
  // oqn, wXi and jQ launch on PAT pose entry. An opponent's spell stop
  // pauses the defender but the caster still advances to the launch pose.
  const tenshi = c === 14 && id === 604;
  const butterfly = c === 7 && (id === 602 || id === 605);
  const dolls = c === 3 && id === 601;
  if (!tenshi && !butterfly && !dolls) return;
  const poses = moveSequences(ctx.data, c, id)?.[0].poses;
  const launch = butterfly ? 7 : 6;
  if (!poses || f.opponentPose >= launch) return;
  const at =
    poses.slice(f.opponentPose, launch).reduce((n, p) => n + p.duration, -f.opponentFrame) -
    1 +
    f.opponentHitstop;
  const action = tenshi ? 854 : dolls ? 851 : id === 602 ? 852 : 855;
  const pat = moveSequences(ctx.data, c, action)?.[0].poses[0];
  if (!pat?.hitBoxes.length) return;
  const shots = [...f.projectiles];
  const x = f.positionX + f.relativeX;
  function addShot(t: number, dx: number, dy: number, speed: number) {
    shots.push({
      x: x + face * dx,
      y: f.opponentY + dy,
      vx: face * speed,
      vy: 0,
      face,
      hitstop: t,
      attackFlags: pat!.attackFlags.value,
      attackLevel: pat!.attackLevel,
      onBlockEnemyStun: pat!.onBlockEnemyStun,
      spiritDamage: pat!.spiritDamage,
      boxes: pat!.hitBoxes,
      ...(tenshi ? { cadence: 5, remaining: 5 } : {}),
    });
  }
  if (tenshi) {
    // EXn accelerates the projectile by 10% of its base speed per tick.
    let dx = 120;
    for (let i = 0; i < 16; i++) {
      if (dx + 65 >= -face * f.relativeX) {
        addShot(at + i, dx, 90, 0);
        break;
      }
      dx += 40 * Math.min(1, (i + 1) / 10);
    }
  } else if (butterfly) addShot(at, 85, 140, 25);
  else {
    // xki advances the shared centre of the six dolls at 30, 28.5, ...
    let dx = 32;
    for (let i = 0; i < 20; i++) {
      if (dx + 77 >= -face * f.relativeX) {
        addShot(at + i, dx, 104, 0);
        break;
      }
      dx += 30 - 1.5 * i;
    }
  }
  return { ctx, f: { ...f, projectiles: shots, timeStop: 0 } };
}
