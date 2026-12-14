import type { BattleData } from '../../../battle/types.ts';
import { moveSequences } from '../../../battle/queries/index.ts';
import type { PlannerFacts } from './facts.ts';

type Shot = PlannerFacts['projectiles'][number];

// Trigger times are measured relative to the next update. PAT advances before
// command dispatch; newly spawned objects first move on the following update.
export function upcomingShots(data: BattleData, f: PlannerFacts, shots: Shot[]) {
  const {
    opponentAction: id,
    opponentCharacter: c,
    opponentFacing: face,
    opponentSequence: seq,
  } = f;
  if (id < 300 || id > 604) return;
  const ring = moveSequences(data, c, id);
  const s = ring?.[seq];
  if (!s) return;
  const duration = (a: number, p: number) =>
    ring![a].poses.slice(0, p).reduce((n, v) => n + Math.max(1, v.duration), 0);
  const frame = duration(seq, f.opponentPose) + f.opponentFrame;
  function until(pose: number, sequence = seq) {
    let ticks = duration(sequence, pose) - frame;
    for (let k = seq; k < sequence; k++) ticks += duration(k, ring![k].poses.length);
    return ticks;
  }
  const vx = f.speedX + f.relativeSpeedX;
  const aim = (min: number, max: number) =>
    Math.max(
      min,
      Math.min(max, (Math.atan2(f.opponentY - f.positionY, -face * f.relativeX) * 180) / Math.PI),
    );
  function shot(
    action: number,
    sequence: number,
    at: number,
    dx: number,
    dy: number,
    angle: number,
    speed: number,
    pose = 0,
    repeat = 0,
    count = 1,
  ) {
    if (at < 1 || at > 180 || shots.length >= 32) return;
    const pat = moveSequences(data, c, action)?.[sequence]?.poses[pose];
    if (!pat?.hitBoxes.length) return;
    const a = (angle * Math.PI) / 180;
    shots.push({
      x: f.positionX + f.relativeX + vx * (at - 1) + dx * face,
      y: f.opponentY + dy,
      vx: Math.cos(a) * speed * face,
      vy: -Math.sin(a) * speed,
      face,
      boxes: pat.hitBoxes,
      hitstop: f.opponentHitstop + at - 1,
      attackFlags: pat.attackFlags.value,
      attackLevel: pat.attackLevel,
      onBlockEnemyStun: pat.onBlockEnemyStun,
      spiritDamage: pat.spiritDamage,
      cadence: repeat,
      remaining: count,
    });
  }
  // WL0, JL0, ZL0, QL0. The released B series enters sequence two.
  if (c === 0 && [400, 402, 404, 406].includes(id) && seq <= 2) {
    const at = until(0, 2);
    if (id === 402) shot(807, 0, at, 94, 0, 0, 20);
    else
      for (let n = 0; n < 5; n++)
        shot(
          800,
          0,
          at + 3 * n,
          id === 400 ? 114 : 67,
          id === 400 ? 96 : 75,
          id === 406 ? aim(40, 60) : aim(-30, 30),
          15,
        );
  }
  if (c === 0 && id === 410 && !seq) shot(801, 1, until(8), 48, 100, aim(-10, 10), 10, 0, 6, 3);
  if (c === 0 && id === 414 && !seq) shot(801, 1, until(5), 62, 108, aim(-10, 10), 10, 0, 6, 3);
  // Reimu 236B variant (pO0, Vk, qui), uncharged branch.
  if (c === 0 && id === 505 && seq <= 2 && !f.opponentCollision) {
    const at = (seq < 2 ? until(0, 1) : 0) + duration(2, 2) + 1 - (seq === 2 ? frame : 0);
    for (const angle of [10, 0, -10]) shot(811, 0, at, 114, 96, angle, angle ? 23 : 25);
  }
  // Charged knives leave sequence one on pose 7 (HJ0 / JN).
  if (c === 2 && id === 411 && seq === 1) {
    for (let n = 0; n < 7; n++)
      shot(801, 0, until(7), 77, 25 + n * 15, 3 - n, 35 - Math.abs(3 - n));
  }
  // Alice's 849 doll is driven by the parent action. mki clears collision
  // on each attacking pose of sequence 2 and brakes from speed 30.
  if (c === 3 && !seq && (id === 301 || id === 302)) {
    const jab = id === 301;
    const offset = until(jab ? 2 : 3) + (jab ? 5 : 6);
    for (let i = 0; i < (jab ? 6 : 1); i++) {
      const age = (jab ? 5 : 6) + 4 * i;
      const ticks = Math.min(age, 9);
      const dx =
        (jab ? 30 : 110) + 30 * ticks - 1.5 * ticks * (ticks + 1) + (age - ticks) * (jab ? 1 : 0.5);
      shot(849, jab ? 2 : 8, offset + i * 4, dx, jab ? 120 : 105, 0, 0, 1);
    }
  }
  // Meiling's moving energy wave and the growing B hitbox.
  if (c === 17 && id === 411)
    shot(806, 0, until(seq ? 8 : 4), 123, 105, aim(-10, 10), seq ? 17.5 : 10, 0, 4, 3);
  if (c === 17 && id === 400 && !seq) {
    const at = until(4);
    if (at > 0) shot(800, 0, at + 2, 105, 93, 0, 0, 2);
  }
  // Sakuya's p_ and qpi release a volley every three or two frames.
  if (c === 2 && !seq && [400, 401, 402, 404, 406].includes(id)) {
    const air = id >= 404,
      low = id === 402;
    const at = until(air || low ? 5 : 6) + 1;
    const angle = air
      ? id === 406
        ? aim(40, 60)
        : aim(-10, 10)
      : id === 401
        ? aim(-40, -20)
        : aim(-20, 20);
    for (let n = 0; n < 5; n++) {
      const a = low ? -45 - 6 * n : angle + (air ? 4 - 2 * n : 2 * n - 4);
      const r = low ? 70 : air ? 80 : 40;
      shot(
        800,
        0,
        at + n * 3,
        Math.cos((a * Math.PI) / 180) * r + (low ? 50 : 0),
        (low ? 75 : air ? 100 : 125) - Math.sin((a * Math.PI) / 180) * r,
        a,
        5,
      );
    }
  }
  if (c === 2 && !seq && (id === 410 || id === 414)) {
    const air = id === 414;
    const at = until(air ? 5 : 4) + 1;
    for (let n = 0; n < 7; n++) {
      const a = air ? 8 + n * 3 : 27 - n * 3;
      shot(
        803,
        air ? 3 : 0,
        at + n * 2,
        Math.cos((a * Math.PI) / 180) * 80 + (air ? 0 : 20),
        100 - Math.sin((a * Math.PI) / 180) * 80,
        a,
        20,
      );
    }
  }
  if (c === 14 && id === 406 && seq < 2)
    shot(800, 4, until(seq ? 4 : 6), 70, 115, aim(25, 60), 17.5, 0, 6, seq ? 8 : 6);

  if (seq || (f.opponentCollision && !(c === 6 && id === 604))) return;
  if (c === 5 && (id === 510 || id === 511)) {
    const { moveEffectPositionX: mx, moveEffectPositionY: my } = s.poses[6];
    for (let a = id === 510 ? 30 : 60; a >= -60; a -= id === 510 ? 60 : 40)
      shot(820, 0, until(6) + 1, mx, -my, a, 20, 0, 4, 2);
  }
  if (c === 2 && (id === 411 || id === 415)) {
    for (let j = 0; j < 5; j++)
      shot(
        801,
        0,
        until(id === 411 ? 7 : 5) + 1,
        id === 411 ? 77 : 80,
        (id === 411 ? 40 : 60) + j * 20,
        2 - j,
        30 - 2 * Math.abs(j - 2),
      );
  }
  if (c === 2 && id === 412) {
    for (let j = 0; j < 5; j++) {
      const a = 25 + 3 * j;
      shot(
        801,
        0,
        until(5) + 1,
        100 * Math.cos((a * Math.PI) / 180) - 37,
        35 + 100 * Math.sin((a * Math.PI) / 180),
        -a,
        30 - 2 * Math.abs(j - 2),
      );
    }
  }
  if (c === 6 && id === 604) shot(854, 2, until(12) + 1, 200, 160, 0, 100, 0, 1, 5);
  if (c === 14 && id === 400) shot(800, 6, until(6) + 1, 50, 110, aim(-30, 30), 15);
  if (c === 14 && id === 401) shot(800, 4, until(6) + 1, 50, 110, aim(-20, 20), 17.5, 0, 6, 6);
  if (c === 14 && id === 402) shot(800, 4, until(3) + 1, 70, 50, aim(-70, -45), 17.5, 0, 6, 6);
  if (c === 9 && (id === 400 || id === 401))
    shot(
      800,
      id === 400 ? 0 : 3,
      until(6) + 1,
      85,
      100,
      id === 400 ? 15 : aim(-20, 20),
      id === 400 ? 10 : 30,
    );
}
