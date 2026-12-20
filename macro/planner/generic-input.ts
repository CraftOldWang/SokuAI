/** Generic commands shared by the forecast, static planner and replay decoder. */
export const normalWords = [16, 20, 18, 26, 24, 17, 32, 34, 40, 64, 66, 72];
export const motions = [
  [2, 10, 8],
  [8, 2, 10],
  [2, 6, 4],
  [2, 0, 2],
];

// The command buffer stores horizontal directions in bits 0..1. A fresh
// button breaks a partial double tap. Keep one sample for the final direction.
export function bufferedAirDash(history: readonly number[], direction: number, wait = 0) {
  let matched = 0;
  for (let i = Math.max(0, history.length + wait - 14); i < history.length; i++) {
    const sample = history[i];
    if ((sample & 15) === (matched % 2 ? direction >> 2 : 0)) {
      if (++matched === 3) return true;
    } else if (sample & 240) matched = 0;
  }
  return matched === 2 && wait > 0;
}
