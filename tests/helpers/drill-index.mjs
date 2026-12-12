import { readFile } from 'node:fs/promises';
import { createReplayIndex, sha256 } from '../../analysis/pressure/grpo-snapshot-pool.mjs';
import { loadTrainingPool } from '../../analysis/pressure/training-snapshot-pool.mjs';

export const replayRoot = new URL('../../data/web-collect-rep/soku-top10-high/', import.meta.url);
const snapshotPath = new URL(
  '../../benchmarks/manifests/grpo-snapshots-v4-4.json',
  import.meta.url,
);
export const retainedDrills = () =>
  loadTrainingPool(snapshotPath, {
    verifiedSha256: 'd2c768b7d304fed99343534aab37c6ee508da54d4af39d39074af50b062f9113',
  });

export async function drillIndex() {
  const { fileURLToPath } = await import('node:url');
  const { replays } = JSON.parse(await readFile(new URL('manifest.json', replayRoot)));
  const pins = Array.from({ length: 27 }, (_, index) => ({
    id: 'excluded-' + index,
    set: index % 14,
    sha256: sha256('excluded-' + index),
  }));
  const comboPin = { id: 'combo-excluded', set: 'combo', sha256: sha256('combo-excluded') };
  const excluded = [...pins, comboPin].map((row) => ({
    ...row,
    bytes: 1,
    file: 'excluded-never-open.rep',
    verified: { ok: true },
  }));
  const index = createReplayIndex({
    manifest: { replays: [...replays, ...excluded] },
    replayRoot: fileURLToPath(replayRoot),
    pressure: { snapshots: pins.map(({ id: replay, set }) => ({ replay, set })) },
    pins,
    combo: {
      heldSets: [comboPin.set],
      heldReplays: [comboPin],
      snapshots: Array(60).fill(comboPin),
    },
  });
  return { index, pins, comboPin };
}
