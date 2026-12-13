import {
  canAttemptBorderEscape,
  getGrabInvulnerabilityFrames,
  getGrazeFrames,
  getGuardRemainingFrames,
  getGuardStance,
  getMeleeInvulnerabilityFrames,
  getNearestWallDistance,
  getProjectileInvulnerabilityFrames,
  getSpiritRegenDelayFrames,
  getTimeStopFrames,
  getTopCardAffordable,
  isBorderEscapeLocked,
  isCombatKnockdownOrWakeup,
  isGuardCrushAction,
  isHitOrKnockdownAction,
  isUncontactedLockedSpecial,
} from '../../battle/queries/index.ts';
import type { PlayerState } from '../../battle/types.ts';
import type { FeatureBlock, ObservationInput } from '../types.ts';
import { boundFeature } from './range.ts';

function writeCombatReaction(
  context: ObservationInput,
  player: PlayerState,
  out: Float32Array,
  at: number,
) {
  const action = player.actionId;
  const stance = getGuardStance(action);
  const hit = isHitOrKnockdownAction(action);
  out[at] = boundFeature(getGrazeFrames(player) / 60, 0, 2);
  out[at + 1] = boundFeature(getMeleeInvulnerabilityFrames(player) / 60, 0, 2);
  out[at + 2] = boundFeature(getProjectileInvulnerabilityFrames(player) / 60, 0, 2);
  out[at + 3] = boundFeature(getGrabInvulnerabilityFrames(player) / 60, 0, 2);
  out[at + 4] = boundFeature(getTimeStopFrames(player) / 60, 0, 2);
  out[at + 5] = +(stance === 'high');
  out[at + 6] = +(stance === 'low');
  out[at + 7] = +(stance === 'air');
  out[at + 8] = +(stance === 'wrong-high');
  out[at + 9] = +(stance === 'wrong-low');
  out[at + 10] = +(stance !== null);
  out[at + 11] = +isGuardCrushAction(action);
  out[at + 12] = boundFeature(getGuardRemainingFrames(context.data, player) / 40, 0, 2);
  out[at + 13] = +isBorderEscapeLocked(player);
  out[at + 14] = +canAttemptBorderEscape(context, player);
  out[at + 15] = boundFeature(getSpiritRegenDelayFrames(player) / 120, -1, 2);
  out[at + 16] = +hit;
  out[at + 17] = +(hit && player.realLimit >= 100);
  out[at + 18] = +isCombatKnockdownOrWakeup(action);
  out[at + 19] = +isUncontactedLockedSpecial(player);
}

export const combatState: FeatureBlock = {
  id: 'combat-state',
  write(input, { dense: out }) {
    const { state, side } = input;
    const self = state.players[side];
    const opp = state.players[1 - side];
    writeCombatReaction(input, self, out, 0);
    writeCombatReaction(input, opp, out, 20);

    const wall = getNearestWallDistance(opp);
    const poseProgress = opp.poseDuration > 0 ? opp.poseFrame / opp.poseDuration : 0;
    const collision = opp.collisionType;
    const cards = opp.hand?.cards;
    out[40] = boundFeature((self.deck?.length ?? 0) / 20, 0, 2);
    out[41] = boundFeature(wall / 1280, -1, 2);
    out[42] = +(wall <= 160);
    out[43] = +Boolean(opp.poseCancellable);
    out[44] = +Boolean(opp.poseHighJumpCancellable);
    out[45] = boundFeature(
      opp.sequenceLength > 0 ? (opp.poseId + poseProgress) / opp.sequenceLength : 0,
      0,
      1,
    );
    out[46] = boundFeature(collision / 10, -1, 2);
    out[47] = +(collision === 1 || collision === 7);
    out[48] = boundFeature(opp.comboLimit / 100, -1, 2);
    out[49] = boundFeature(opp.realLimit / 100, -1, 2);
    out[50] = +(collision === 1);
    out[51] = +(collision === 2);
    out[52] = +(collision === 3);
    out[53] = +(collision === 6);
    out[54] = +(collision === 7);
    out[55] = boundFeature((cards?.length ?? 0) / 5, 0, 2);
    out[56] = +getTopCardAffordable(state, opp);
    for (let slot = 0; slot < 5; slot++) {
      const card = cards?.[slot];
      const at = 57 + slot * 2;
      out[at] = +Boolean(card);
      out[at + 1] = boundFeature((card?.cost ?? 0) / 5, 0, 2);
    }
    out[67] = boundFeature(opp.sequenceId / 10, -1, 2);
    out[68] = boundFeature(opp.poseId / 30, -1, 2);
    out[69] = boundFeature(poseProgress, 0, 2);
    out[70] = boundFeature(opp.comboRate, -1, 2);
    out[71] = boundFeature(opp.comboDamage / 5000, -1, 2);
    out[72] = +Boolean(opp.damageLimited);
    out[73] = boundFeature(opp.airDashCount / 3, 0, 2);
    out[74] = boundFeature(opp.groundDashCount / 3, 0, 2);
    out[75] = boundFeature((self.hand?.cards?.length ?? 0) / 5, 0, 2);
  },
};
