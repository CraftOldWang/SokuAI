/** 逐帧区分新决策、此前宏继续输出的按键，以及防御和切卡。只读控制器的实际输入。 */
import { INPUT_BITS } from '../battle/constants/common.ts';
import { isGuardAction, isHitstunAction, isKnockdownAction } from '../battle/queries/index.ts';
import { CYCLE_HAND, isAttackMacro } from '../macro/vocabulary.ts';

const buttons = INPUT_BITS.A | INPUT_BITS.B | INPUT_BITS.C;
function counters() {
  return {
    frames: 0,
    hitstop: 0,
    decisions: 0,
    cycleOnlyDecisions: 0,
    rawOutside: 0,
    attemptedOutside: 0,
    attackChoices: 0,
    attackChoicesOutside: 0,
    techChoices: 0,
    zero: 0,
    directionOnly: 0,
    changeCard: 0,
    abc: 0,
    abcOnContinuation: 0,
    abcFromTech: 0,
    abcFromOutside: 0,
  };
}

export function stunInputs() {
  const counts = {
    hitstun: counters(),
    guard: counters(),
    knockdown: counters(),
    other: counters(),
  };
  let pending = false,
    macro = -1,
    rawOutside = false,
    outside = false,
    cycleOnly = false;
  return {
    counts,
    decision(logits: ArrayLike<number>, mask: Uint8Array, chosen: number, conditional: boolean) {
      let best = 0;
      cycleOnly = !!mask[CYCLE_HAND];
      for (let m = 1; m < logits.length; m++) {
        if (m !== CYCLE_HAND && mask[m]) cycleOnly = false;
        if ((!conditional || m !== CYCLE_HAND) && logits[m] > logits[best]) best = m;
      }
      macro = chosen;
      rawOutside = !mask[best];
      outside = !mask[chosen];
      pending = true;
    },
    frame(actionId: number, hitstop: number, word: number) {
      const c = isHitstunAction(actionId)
        ? counts.hitstun
        : isGuardAction(actionId)
          ? counts.guard
          : isKnockdownAction(actionId)
            ? counts.knockdown
            : counts.other;
      c.frames++;
      if (hitstop > 0) c.hitstop++;
      const tech = macro >= 25 && macro <= 27;
      if (pending) {
        c.decisions++;
        if (cycleOnly) c.cycleOnlyDecisions++;
        if (rawOutside) c.rawOutside++;
        if (outside) c.attemptedOutside++;
        if (isAttackMacro(macro)) {
          c.attackChoices++;
          if (outside) c.attackChoicesOutside++;
        }
        if (tech) c.techChoices++;
      }
      if (!word) c.zero++;
      else if (!(word & ~15)) c.directionOnly++;
      if (word & INPUT_BITS.CHANGE_CARD) c.changeCard++;
      if (word & buttons) {
        c.abc++;
        if (!pending) c.abcOnContinuation++;
        if (tech) c.abcFromTech++;
        if (outside) c.abcFromOutside++;
      }
      pending = false;
    },
    reset() {
      pending = false;
      macro = -1;
      outside = false;
    },
  };
}
