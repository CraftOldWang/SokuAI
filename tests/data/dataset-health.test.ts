/** 用小型二进制列验证导出后的健康报告。 */
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { createLayout, FeatureWriter, track2BlockIds } from '../../features/index.ts';
import { inspectDatasetHealth, writeDatasetHealth } from '../../ml/datasets/health.ts';

const sample = { attacks: 100, missed: 2, afterBasic: 10, missedAfterBasic: 0 };

test('gate checks every column, raw and stored values, and the exact reachability threshold', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'th123-dataset-health-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layout = createLayout([...track2BlockIds].reverse());
  const width = layout.denseDim + layout.entityCapacity;
  const values = new Float32Array(width * 2);
  const tokens = new Int32Array(layout.tokenDim * 2);
  const entry = (id: string) => layout.entries.find((e) => e.block.id === id)!;
  const env = entry('environment').denseOffset;
  const myon = entry('myon').denseOffset;
  const move = entry('move-timing');
  const threats = entry('projectile-threats').denseOffset;
  const combat = entry('combat-state').denseOffset;
  async function check(missed = 2, raw = 0) {
    await writeFile(join(folder, 'dense.f32'), Buffer.from(values.buffer));
    await writeFile(join(folder, 'tokens.i32'), Buffer.from(tokens.buffer));
    return writeDatasetHealth(folder, layout, 2, { ...sample, missed }, undefined, raw);
  }
  values.fill(1, width);
  values[width + env + 17] = 0;
  values[myon] = 1;
  values[width + myon + 16] = 0;
  values.fill(0, width + threats + 65, width + threats + 80);
  values[width + combat] = 10;
  tokens.set([17, 0, 40960, 1], move.tokenOffset);
  const pass = await check();
  assert.equal(pass.passed, true);
  assert.equal(pass.checks.missed_attack_ratio.value, 0.02);
  assert.equal(pass.checks.max_abs_dense.threshold, 10);
  assert.equal(pass.core_columns['environment.airborne'].std, 0.5);
  assert.equal(pass.columns.length, width);
  assert.deepEqual(pass.columns[combat], {
    name: 'combat-state.self.grazeFrames',
    min: 0,
    max: 10,
    mean: 5,
    std: 5,
    nonzero_count: 1,
    is_constant: false,
  });
  assert.equal(pass.expected_sparse_constant_columns.length, 18);
  assert.deepEqual(pass.constant_columns, pass.expected_sparse_constant_columns);
  assert.deepEqual(JSON.parse(await readFile(join(folder, 'health.json'), 'utf8')), pass);
  const missingIdentity = await writeDatasetHealth(
    folder,
    layout,
    2,
    sample,
    undefined,
    0,
    new Set([0]),
  );
  assert.deepEqual(missingIdentity.unexpected_constant_columns, ['environment.character0']);
  assert.equal(missingIdentity.passed, false);

  assert.equal((await check(3)).passed, false);
  assert.equal((await check(2, 1)).passed, false);
  values[width + combat] = 10.01;
  assert.equal((await check()).passed, false);
  values[width + combat] = Infinity;
  const inf = await check();
  assert.equal(inf.passed, false);
  assert.equal(inf.nonfinite_dense, 1);
  values[width + combat] = 1;

  for (const [index, constant, name] of [
    [env + 4, 0, 'environment.airborne'],
    [myon + 1, 0, 'myon[1]'],
    [combat, 1, 'combat-state.self.grazeFrames'],
    [move.denseOffset, -1, 'move-timing.self.startup'],
    [threats + 51, 0, 'projectile-threats.enemyCluster2.count'],
  ] as const) {
    values[index] = values[width + index] = constant;
    const fail = await check();
    assert.equal(fail.passed, false);
    assert.deepEqual(fail.unexpected_constant_columns, [name]);
    values[index] = 0;
    values[width + index] = 1;
  }
  tokens.set([18, -1, 40961, -1], move.tokenOffset);
  tokens[entry('cards').tokenOffset] = 257;
  tokens[entry('actions').tokenOffset] = 1025;
  tokens[entry('projectiles').tokenOffset] = 3;
  const invalid = await check();
  assert.equal(invalid.passed, false);
  assert.equal(invalid.invalid_token_count, 7);
});

test('only modern dense values are bounded, but every float file must be finite', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'th123-legacy-health-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layout = createLayout(track2BlockIds);
  const width = layout.denseDim + layout.entityCapacity;
  const dense = new Float32Array(2 * width);
  dense.fill(1, width);
  dense[width] = -10;
  await writeFile(join(folder, 'tokens.i32'), Buffer.alloc(layout.tokenDim * 2 * 4));
  async function check(self = 42, env = -7158295) {
    await writeFile(join(folder, 'dense.f32'), dense);
    await writeFile(join(folder, 'self.f32'), new Float32Array([0, self]));
    await writeFile(join(folder, 'env.f32'), new Float32Array([0, env]));
    return writeDatasetHealth(folder, layout, 2, sample, { self: 1, env: 1 });
  }
  const pass = await check();
  assert.equal(pass.passed, true);
  assert.equal(pass.max_abs_dense, 10);
  assert.equal(pass.checks.max_abs_dense.value, 10);
  const stored = await readFile(join(folder, 'health.json'), 'utf8');
  const fresh = await inspectDatasetHealth(folder, layout, 2, { ...sample, missed: 3 });
  assert.equal(fresh.passed, false);
  assert.equal(await readFile(join(folder, 'health.json'), 'utf8'), stored);
  for (const report of [await check(NaN), await check(42, Infinity)]) {
    assert.equal(report.passed, false);
    assert.equal(report.nonfinite_dense, 1);
  }
  dense[width] = 11;
  assert.equal((await check()).checks.max_abs_dense.passed, false);
  dense[width] = -Infinity;
  assert.equal((await check()).checks.nonfinite_dense.passed, false);
});

test('Youmu exemptions require zero, the right roster and the complete audited corpus', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'th123-youmu-health-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layout = createLayout(['move-timing', 'projectile-threats']);
  const width = layout.denseDim;
  const values = new Float32Array(2 * width);
  values.fill(1, width);
  await writeFile(join(folder, 'tokens.i32'), Buffer.alloc(layout.tokenDim * 2 * 4));
  const corpus = {
    characterId: 5,
    selectionManifestSha256: '354726f6f7f9bc2697992148010c52bfbacac9e5ae31b779d714e17e3fa6979b',
    totalReplays: 300,
  };
  const check = async (source = corpus, opponent = 0) => {
    await writeFile(join(folder, 'dense.f32'), Buffer.from(values.buffer));
    return writeDatasetHealth(folder, layout, 2, sample, undefined, 0, new Set([opponent]), source);
  };
  const threats = layout.entries[1].denseOffset;
  const fields = [
    'move-timing.self.poseArmor',
    'move-timing.self.guardPoint',
    'move-timing.opp.guardPoint',
    'projectile-threats.enemyCluster1.ungrazeable',
    'projectile-threats.enemyCluster2.ungrazeable',
  ];
  for (const i of [11, 12, 45, threats + 43, threats + 58]) values[width + i] = 0;
  const pass = await check();
  assert.equal(pass.passed, true);
  assert.deepEqual(pass.expected_sparse_constant_columns, fields);
  assert.deepEqual((await check(corpus, 13)).unexpected_constant_columns, [fields[2]]);
  assert.deepEqual(
    (await check({ ...corpus, characterId: 2 })).unexpected_constant_columns,
    fields,
  );
  for (const source of [
    { ...corpus, totalReplays: 299 },
    { ...corpus, selectionManifestSha256: 'other' },
  ]) {
    assert.deepEqual((await check(source)).unexpected_constant_columns, [
      fields[0],
      fields[3],
      fields[4],
    ]);
  }
  values[12] = values[width + 12] = 1;
  assert.deepEqual((await check()).unexpected_constant_columns, [fields[1]]);
  values[12] = values[width + 12] = 0;
  values[width + 25] = values[width + 44] = values[width + threats + 28] = 0;
  assert.deepEqual((await check()).unexpected_constant_columns, [
    fields[0],
    'move-timing.self.unblockable',
    'move-timing.opp.poseArmor',
    'projectile-threats.enemyCluster0.ungrazeable',
    fields[3],
    fields[4],
  ]);
});

test('raw NaN and infinity survive sanitization as diagnostics only', async () => {
  const data = await loadMatchData();
  const state = startMatch(data);
  const writer = new FeatureWriter(createLayout(['self', 'cards']));
  const input = { state, data, side: 0 as const };
  writer.write(input);
  assert.equal(writer.rawNonfiniteBeforeSanitization, 0);
  const self = state.players[0];
  self.speedX = Infinity;
  self.untech = NaN;
  self.comboRate = NaN;
  self.hand.cards = [{ id: 201, cost: NaN }];
  assert.ok(writer.write(input).dense.every(Number.isFinite));
  assert.equal(writer.rawNonfiniteBeforeSanitization, 4);
  assert.equal(new FeatureWriter().rawNonfiniteBeforeSanitization, 0);
});
