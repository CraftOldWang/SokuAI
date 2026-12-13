import { hitAndFacing, hitHistory } from '../../battle/queries/index.ts';
import type { FeatureBlock } from '../types.ts';

/** 康按攻击方记录，受击状态看对手，转身窗口看本方。 */
export const hitAndFacingBlock: FeatureBlock = {
  id: 'hit-and-facing',
  write({ state, side, data, hitHistory: history = hitHistory(state) }, { dense }) {
    const self = history[side];
    const opp = history[1 - side];
    const facts = hitAndFacing(state, side, data);
    dense[0] = +self.lastHitWasCounter;
    dense[1] = +self.comboStartedOnCounter;
    dense[2] = +opp.lastHitWasCounter;
    dense[3] = +opp.comboStartedOnCounter;
    dense[4] = +facts.wallBouncePending;
    dense[5] = +facts.wallBounceActive;
    dense[6] = +facts.groundBouncePending;
    dense[7] = +facts.groundBounceActive;
    dense[8] = +facts.knockdownActive;
    dense[9] = +facts.airTechAvailable;
    dense[10] = +facts.isOpponentBehind;
    dense[11] = +self.crossedDuringAirMove;
    dense[12] = +facts.airDashTurnPending;
    dense[13] = +facts.flightTurnOnRelease;
    dense[14] = +facts.flightReleaseReady;
    dense[15] = +facts.airTurnAvailableNextTick;
    dense[16] = facts.framesUntilTurnWindow;
    dense[17] = +facts.reactionKnown;
  },
};
