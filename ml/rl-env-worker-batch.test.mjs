import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';

for (const char of [2, 6])
  test('V2 frame worker runs character ' + char + ' against native Macro V3 Youmu', () => {
    const config = {
      seed: 37,
      delay: 0,
      maxFrames: 4,
      opponent: {
        type: 'neural',
        modelPath: 'output/ml-models/youmu_ppo_macro_v3_allround1_final.json',
      },
    };
    const payload = Buffer.from(JSON.stringify({ envIndices: [0], configs: [config] }));
    const header = Buffer.from([1, 0, 0, 0, 0]);
    header.writeUInt32LE(payload.length, 1);
    const step = Buffer.from([2, 4, 0]);
    const result = spawnSync(
      process.execPath,
      ['ml/rl-env-worker-batch.mjs', '1', '2', '61', '71', String(char), '5'],
      { input: Buffer.concat([header, payload, step, step, step, step, Buffer.from([3])]) },
    );
    assert.equal(result.status, 0, result.stderr.toString());
    const packet = 12 + (61 + 71 + 3) * 4 + 2;
    const [episode] = JSON.parse(result.stdout.subarray(5 * packet));
    assert.deepEqual(episode.characters, [char, 5]);
    assert.equal(episode.frames, 4);
    assert.equal(episode.opponentType, 'neural');
  });
