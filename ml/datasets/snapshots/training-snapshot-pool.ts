import type { LegacyRow, PoolOptions } from '../../../scenarios/snapshots/index.ts';
export {
  top10,
  categories,
  manifestPath,
  baselinePath,
  defaultPool,
  poolFormat,
  readPartition,
  readBenchmarkExclusions,
  packLegacy as pack,
  restoreSnapshot,
  attachTrainingPool,
} from '../../../scenarios/snapshots/index.ts';

import {
  loadTrainingPool as load,
  shareTrainingPool,
  exclusionPath,
} from '../../../scenarios/snapshots/index.ts';

// Legacy source verifiers stay in the application layer.
async function verifyMaster(rows: LegacyRow[]) {
  const { verifyMasterPoolRows } = await import('./master-replay-pool.ts');
  return verifyMasterPoolRows(rows, exclusionPath);
}
async function verifyRival(rows: LegacyRow[], manifest: string, targetChar: number) {
  const { readRivalSelection } = await import('../combo/rival-replay-selection.ts');
  const { byId } = await readRivalSelection(manifest, targetChar, exclusionPath);
  for (const row of rows) {
    const replay = byId.get(row.replay);
    if (
      !replay ||
      row.sourceType !== 'human_replay' ||
      replay.set !== row.set ||
      !replay.eligibleSides.includes(row.side) ||
      replay.characters[1 - row.side] !== row.opponent ||
      (row.sha256 && row.sha256 !== replay.sha256)
    )
      throw Error('Excluded or mismatched rival snapshot: ' + row.replay);
  }
}
export function loadTrainingPool(path: string | URL, options: PoolOptions = {}) {
  return load(path, { verifyRival, verifyMaster, ...options });
}
export async function loadSharedTrainingPool(path: string | URL, options: PoolOptions = {}) {
  return shareTrainingPool(await loadTrainingPool(path, options));
}
