/** Score an ended episode from the controlled seat. A double knockout can leave an unequal score. */
export function matchOutcome(timeout: boolean, score: number, doubleKO = false) {
  if (timeout) return 'timeout';
  if (doubleKO) return 'double-ko';
  return score > 0 ? 'win' : score < 0 ? 'loss' : 'draw';
}
