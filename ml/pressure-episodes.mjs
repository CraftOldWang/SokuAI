import { loadTrainingPool } from '../analysis/pressure/training-snapshot-pool.mjs';
import { createEpisodeSampler as sampler } from '../env/reset/sampler.ts';
export { episodeRng } from '../env/reset/sampler.ts';
// Inject legacy replay verifiers at the application boundary.
export function createEpisodeSampler(mirrorOnly, generic = false, loadPool = loadTrainingPool) {
  return sampler(mirrorOnly, generic, loadPool);
}
