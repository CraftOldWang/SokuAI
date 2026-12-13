import type { PlannerFacts } from './facts.ts';
import { skillTarget, type MoveTable } from './move-table.ts';

const BUTTONS = 0xf0;
const MOTION_WINDOW = 15;
const DOWN = 8;
const FORWARD = 2;
const BACK = 1;
const motions = [
  [DOWN, DOWN | FORWARD, FORWARD],
  [FORWARD, DOWN, DOWN | FORWARD],
  [DOWN, DOWN | BACK, BACK],
  [DOWN, 0, DOWN],
  [BACK, DOWN, DOWN | BACK],
] as const;
type Motion = 0 | 1 | 2 | 3 | 4;
const motionPriority: Readonly<Partial<Record<number, readonly Motion[]>>> = {
  0: [4, 1, 2, 0],
  2: [1, 0, 2, 3],
  6: [1, 0, 2, 3],
  7: [1, 4, 2, 0],
  13: [1, 0, 2, 3],
};
const groundedDefault: readonly Motion[] = [1, 0, 2, 3];
const airPriority: Readonly<Partial<Record<number, readonly Motion[]>>> = {
  0: [4, 1, 2, 0],
  2: [1, 0, 3],
  6: [2, 3],
  7: [4, 2, 0],
  13: [1, 2],
};

function timelineHistory(f: PlannerFacts, words: readonly number[], wait: number) {
  const n = Math.min(wait, MOTION_WINDOW);
  const tail = Array<number>(n).fill(0);
  let previous = wait ? 0 : f.prevWord;
  for (const input of words) {
    // Input words store vertical directions first. The command buffer stores
    // horizontal directions first and records only fresh A–D presses.
    let sample = ((input & 3) << 2) | ((input & 12) >> 2);
    sample |= input & ~previous & BUTTONS;
    tail.push(sample);
    previous = input;
  }
  return [...f.history, ...tail];
}

function forFacing(word: number, facing: number) {
  return facing > 0 ? word : (word & ~3) | ((word & 1) << 1) | ((word & 2) >> 1);
}

/** Return the first button accepted by a motion in the most recent 15 samples. */
function firstButton(samples: readonly number[], pattern: readonly number[], facing: number) {
  let matched = 0;
  for (let i = Math.max(0, samples.length - MOTION_WINDOW); i < samples.length; i++) {
    const sample = forFacing(samples[i], facing);
    const buttons = sample & BUTTONS;
    if (matched < pattern.length) {
      if ((sample & 15) === pattern[matched]) matched++;
      else {
        if (buttons) matched = 0;
        continue;
      }
    }
    if (matched === pattern.length && buttons) return buttons & -buttons;
  }
  return 0;
}

function available(
  f: PlannerFacts,
  table: MoveTable,
  motion: Motion,
  button: number,
  lock: number | undefined,
) {
  if (button !== 32 && button !== 64) return false;
  const crouchCommand = motion === 4;
  const slot = crouchCommand ? 2 : table.slots[motion];
  if (slot === undefined || slot < 0 || (lock !== undefined && lock > 50 && f.usedSkills[slot]))
    return false;
  if (!crouchCommand)
    return Boolean(skillTarget(f, table, 43 + motion * 2 + Number(button === 64), f.grounded));
  const level = (slot: number) => f.skills[slot] > 0 && f.skills[slot] < 128;
  const variant = level(slot + 2 * table.stride) ? 2 : level(slot + table.stride) ? 1 : 0;
  if (!f.grounded) {
    // Yuyuko's air 421 is the learned base skill. Reimu's two available
    // air variants use the same motion as their ground counterparts.
    if (f.characterId === 7 ? variant !== 0 || !level(slot) : variant === 2) return false;
  }
  const id = 500 + slot * 20 + variant * 5 + Number(button === 64) + (f.grounded ? 0 : 2);
  return table.locks[id] !== undefined;
}

function hasDash(samples: readonly number[], direction: number, end: number) {
  let matched = 0;
  for (let i = Math.max(0, end - MOTION_WINDOW); i < end; i++) {
    const sample = samples[i];
    if ((sample & 15) === (matched % 2 ? direction : 0)) {
      if (++matched === 4) return true;
    } else if (sample & BUTTONS) matched = 0;
  }
  return false;
}

/** Legal command motion, including older inputs that take precedence. */
export function motionAllowed(
  f: PlannerFacts,
  table: MoveTable,
  m: number,
  words: readonly number[],
  wait: number,
  lock?: number,
  canDashAt?: (index: number) => boolean,
) {
  if (m >= 43 && m <= 50) {
    const samples = timelineHistory(f, words, wait);
    const requested = (m - 43) >>> 1;
    const button = m % 2 ? 32 : 64;
    const order = (f.grounded ? motionPriority : airPriority)[table.characterId] ?? groundedDefault;
    for (const pattern of order) {
      const matched = firstButton(samples, motions[pattern], f.facing);
      if (pattern === requested) return matched === button;
      if (available(f, table, pattern, matched, lock)) return false;
    }
    return false;
  }
  if ((m === 11 || m === 12) && words.length === 4 && !f.grounded) {
    const samples = timelineHistory(f, words, wait);
    const direction = forFacing(m === 11 ? FORWARD : BACK, f.facing);
    // A pre-existing double tap may dispatch before the forecast's final
    // receipt. The caller can supply the PAT gating for each prefix.
    for (let i = 0; i < words.length - 1; i++) {
      const canDash =
        canDashAt?.(i) ??
        (f.actionId < 300 &&
          f.moveLock <= 5 &&
          (f.poseCancellable || f.highJumpCancellable) &&
          (f.speedY <= 0 || f.positionY > 100));
      if (canDash && hasDash(samples, direction, samples.length - words.length + i + 1))
        return false;
    }
    return hasDash(samples, direction, samples.length);
  }
  return true;
}
