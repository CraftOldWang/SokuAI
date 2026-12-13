/** 验证导出后的健康检查能通过正常数据，并发现尺度、死列和时序回归。 */
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createLayout } from '../../features/index.ts';
import { writeDatasetHealth } from '../../ml/datasets/health.ts';

test('dataset health checks written dense columns and replay attack reachability', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'th123-dataset-health-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const file = join(folder, 'dense.f32');
  const layout = createLayout(['environment', 'self', 'projectiles']);
  const width = layout.denseDim + layout.entityCapacity;
  const values = new Float32Array(width * 2);
  const self = layout.entries[1].denseOffset;
  for (let row = 0; row < 2; row++) {
    const environment = [0, 1, 2, 3, 6, 7, 11, 12, 13];
    const player = [0, 1, 2, 6, 7, 8, 15, 16, 23].map((i) => self + i);
    for (const i of [...environment, ...player]) values[row * width + i] = 1;
  }
  values[4] = values[width + self + 3] = 1;
  await writeFile(file, Buffer.from(values.buffer));
  const sample = { attacks: 100, missed: 2, afterBasic: 10, missedAfterBasic: 0 };
  const pass = await writeDatasetHealth(folder, layout, 2, sample);
  assert.equal(pass.passed, true);
  assert.equal(pass.checks.missed_attack_ratio.value, 0.02);
  assert.equal(pass.core_columns['environment.airborne'].std, 0.5);
  assert.deepEqual(JSON.parse(await readFile(join(folder, 'health.json'), 'utf8')), pass);

  values[4] = 0;
  values[layout.entries[2].denseOffset] = 16_458_257;
  await writeFile(file, Buffer.from(values.buffer));
  const fail = await writeDatasetHealth(folder, layout, 2, { ...sample, missed: 3 });
  assert.equal(fail.passed, false);
  assert.equal(fail.checks.max_abs_dense.value, 16_458_257);
  assert.deepEqual(fail.checks.constant_zero_core_columns.value, ['environment.airborne']);
  assert.ok(Object.values(fail.checks).every((check) => !check.passed));
});
