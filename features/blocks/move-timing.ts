import {
  createMoveGeometryScratch,
  getActionCategory,
  getCharacterActionToken,
  writeMoveTimingScalars,
} from '../../battle/queries/index.ts';
import type { FeatureBlock } from '../types.ts';

const scratch = createMoveGeometryScratch();

export const moveTiming: FeatureBlock = {
  id: 'move-timing',
  write({ state, data, side }, { dense, tokens }) {
    const self = state.players[side];
    const opponent = state.players[1 - side];
    writeMoveTimingScalars(data, self, opponent, dense, 0, scratch);
    writeMoveTimingScalars(data, opponent, self, dense, 33, scratch);
    tokens[0] = getActionCategory(self.actionId);
    tokens[1] = getActionCategory(opponent.actionId);
    tokens[2] = getCharacterActionToken(self.characterId, self.actionId);
    tokens[3] = getCharacterActionToken(opponent.characterId, opponent.actionId);
  },
};
