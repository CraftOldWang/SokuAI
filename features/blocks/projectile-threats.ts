import {
  collectProjectileThreatSummary,
  createProjectileThreatScratch,
} from '../../battle/queries/index.ts';
import type { FeatureBlock } from '../types.ts';
import { boundFeature } from './range.ts';

const scratch = createProjectileThreatScratch();

export const projectileThreats: FeatureBlock = {
  id: 'projectile-threats',
  write({ state, data, side }, { dense }) {
    const values = collectProjectileThreatSummary(state, data, side, scratch);
    for (let i = 0; i < values.length; i++) dense[i] = boundFeature(values[i], -1, 1);
  },
};
