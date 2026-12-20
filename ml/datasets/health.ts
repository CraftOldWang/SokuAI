/** 流式审计实际写出的列，常数列即使非零也保留在报告中。 */
import { open, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { loadObservationContract } from '../../contracts/index.ts';
import type { FeatureLayout } from '../../features/index.ts';
import { MAX_DENSE_FEATURE } from '../../features/blocks/range.ts';

const MAX_MISSED_ATTACK_RATIO = 0.02;
const { blocks } = loadObservationContract();

// 老契约未列出列名，单独维护诊断名以保留已发布的布局摘要。
const SELF = [
  'height',
  'velocity_x',
  'velocity_y',
  'airborne',
  'front_wall',
  'back_wall',
  'hp',
  'spirit',
  'max_spirit',
  'hitstop',
  'air_dashes',
  'ground_dashes',
  'combo_count',
  'combo_limit',
  'untech',
  'pose_frame',
  'action_frame',
  'sequence_id',
  'pose_id',
  'cancellable',
  'high_jump_cancellable',
  'contact',
  'pose_progress',
  'sequence_progress',
  'combo_rate',
  'combo_damage',
  'real_limit',
  'damage_limited',
  'collision_type',
];
const ENVIRONMENT = [
  'relative_x',
  'relative_y',
  'velocity_x',
  'velocity_y',
  'airborne',
  'direction',
  'hp',
  'spirit',
  'hitstop',
  'combo_count',
  'untech',
  'pose_frame',
  'action_frame',
  'max_spirit',
  'weather',
  'displayed_weather',
  'weather_timer',
  ...Array.from({ length: 20 }, (_, i) => 'character' + i),
];

export type ReplayReachability = {
  attacks: number;
  missed: number;
  afterBasic: number;
  missedAfterBasic: number;
};

function describeLayout(layout: FeatureLayout) {
  const names: string[] = [];
  const vocab: number[] = [];
  for (const {
    block: { id },
    dense,
    tokens,
    capacity,
  } of layout.entries) {
    const spec = blocks[id];
    if (spec.kind === 'entities') {
      for (let i = 0; i < capacity; i++)
        for (const field of spec.denseFields) names.push(`${id}[${i}].${field}`);
    } else if (spec.kind === 'dense') {
      const fields = id === 'self' ? SELF : id === 'environment' ? ENVIRONMENT : spec.denseFields;
      for (let i = 0; i < dense; i++) names.push(fields ? id + '.' + fields[i] : `${id}[${i}]`);
    }
    if (spec.kind === 'dense' && spec.tokenGroups) {
      for (const group of spec.tokenGroups)
        for (let i = 0; i < group.count; i++) vocab.push(group.rows);
    } else if (tokens) {
      const rows = id === 'actions' ? 1025 : id === 'cards' ? 257 : id === 'projectiles' ? 3 : 0;
      if (!rows) throw Error('Missing token range for ' + id);
      for (let i = 0; i < tokens; i++) vocab.push(rows);
    }
  }
  for (const { block, capacity } of layout.entries)
    for (let i = 0; i < capacity; i++) names.push(`${block.id}[${i}].valid`);
  if (names.length !== layout.denseDim + layout.entityCapacity || vocab.length !== layout.tokenDim)
    throw Error('Inconsistent observation column metadata');
  return { names, vocab };
}

async function scanFile(
  file: string,
  width: number,
  rows: number,
  visit: (view: DataView, length: number) => void,
  elementBytes = 4,
) {
  if (!width) return;
  const handle = await open(file, 'r');
  try {
    const rowBytes = width * elementBytes;
    const { size } = await handle.stat();
    if (size !== rows * rowBytes) throw Error(`Unexpected size of ${file}`);
    const bytes = Buffer.allocUnsafe(rowBytes * 1024);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let offset = 0; offset < size;) {
      const length = Math.min(bytes.length, size - offset);
      let got = 0;
      while (got < length) {
        const { bytesRead } = await handle.read(bytes, got, length - got, offset + got);
        if (!bytesRead) throw Error(`Incomplete column file ${file}`);
        got += bytesRead;
      }
      visit(view, length);
      offset += length;
    }
  } finally {
    await handle.close();
  }
}

async function scanDense(
  file: string,
  width: number,
  rows: number,
  names: string[] = [],
  elementBytes = 4,
) {
  const stats = names.map((name) => ({
    name,
    min: Infinity,
    max: -Infinity,
    count: 0,
    mean: 0,
    m2: 0,
    nonzero_count: 0,
  }));
  let nonfinite = 0;
  let maxAbs = 0;
  await scanFile(
    file,
    width,
    rows,
    (view, length) => {
      for (let i = 0; i < length;) {
        for (let j = 0; j < width; j++, i += elementBytes) {
          const x = elementBytes === 2 ? view.getFloat16(i, true) : view.getFloat32(i, true);
          if (!Number.isFinite(x)) {
            nonfinite++;
            continue;
          }
          maxAbs = Math.max(maxAbs, Math.abs(x));
          const column = stats[j];
          if (!column) continue;
          column.min = Math.min(column.min, x);
          column.max = Math.max(column.max, x);
          column.nonzero_count += Number(x !== 0);
          const delta = x - column.mean;
          column.mean += delta / ++column.count;
          column.m2 += delta * (x - column.mean);
        }
      }
    },
    elementBytes,
  );
  const columns = stats.map(({ name, min, max, count, mean, m2, nonzero_count }) => ({
    name,
    min: count ? min : null,
    max: count ? max : null,
    mean,
    std: Math.sqrt(Math.max(0, m2) / Math.max(1, count)),
    nonzero_count,
    is_constant: count > 0 && min === max,
  }));
  return { columns, maxAbs, nonfinite };
}

async function countInvalidTokens(file: string, vocab: number[], rows: number) {
  let invalid = 0;
  await scanFile(file, vocab.length, rows, (view, length) => {
    for (let i = 0; i < length;) {
      for (let j = 0; j < vocab.length; j++, i += 4) {
        const id = view.getInt32(i, true);
        if (id < 0 || id >= vocab[j]) invalid++;
      }
    }
  });
  return invalid;
}

type Corpus = {
  characterId: number;
  selectionManifestSha256?: string;
  totalReplays: number;
};

// 仅适用于逐帧复核过的完整 R4 高分清单。截断导出或换清单后重新审计。
const R4_YOUMU_MANIFEST = '354726f6f7f9bc2697992148010c52bfbacac9e5ae31b779d714e17e3fa6979b';

function expectedSparse(
  name: string,
  value: number | null,
  empty: Set<string>,
  opponents?: ReadonlySet<number>,
  corpus?: Corpus,
) {
  // 半灵本体存在位与引擎标记在旧版语料中固定。角色独热位只豁免未出现的角色。
  if (name === 'myon[0]') return value === (corpus && corpus.characterId !== 5 ? 0 : 1);
  if (name === 'myon[16]') return value === 0;
  if (value !== 0) return false;
  const identity = /^environment\.character(\d+)$/.exec(name);
  if (identity) return !opponents?.has(Number(identity[1]));
  if (corpus?.characterId === 5) {
    // 防御点位 0x200 在妖梦 3914 个有效姿势中均为零。全角色仅 13 的 520/521 有此位。
    if (name === 'move-timing.self.guardPoint') return true;
    if (name === 'move-timing.opp.guardPoint') return !!opponents?.size && !opponents.has(13);
    if (corpus.selectionManifestSha256 === R4_YOUMU_MANIFEST && corpus.totalReplays === 300) {
      // 196 个护甲姿势均在动作 700–799 内，3210919 帧中妖梦从未进入，对手有 828 个护甲决策。
      if (name === 'move-timing.self.poseArmor') return !empty.has('move-timing.opp.poseArmor');
      // 按不可擦优先排序。4098 行恰有一个不可擦敌簇，无一行同时有两个。
      if (
        name === 'projectile-threats.enemyCluster1.ungrazeable' ||
        name === 'projectile-threats.enemyCluster2.ungrazeable'
      )
        return !empty.has('projectile-threats.enemyCluster0.ungrazeable');
    }
  }
  // 仅当整个槽没有出现过，才豁免第三、四个敌簇和第二个己簇的零值。
  const slot = /^(projectile-threats\.(?:enemyCluster[23]|friendlyCluster1))\./.exec(name);
  return !!slot && empty.has(slot[1] + '.present');
}

export async function writeDatasetHealth(
  folder: string,
  layout: FeatureLayout,
  rows: number,
  reachability: ReplayReachability,
  legacyWidths?: { self: number; env: number },
  rawNonfiniteBeforeSanitization = 0,
  opponents?: ReadonlySet<number>,
  corpus?: Corpus,
  denseDtype: 'f32' | 'f16' = 'f32',
) {
  const { names, vocab } = describeLayout(layout);
  const observations = await scanDense(
    resolve(folder, 'dense.' + denseDtype),
    names.length,
    rows,
    names,
    denseDtype === 'f16' ? 2 : 4,
  );
  const invalidTokens = await countInvalidTokens(resolve(folder, 'tokens.i32'), vocab, rows);
  const legacy = legacyWidths
    ? await Promise.all([
        scanDense(resolve(folder, 'self.f32'), legacyWidths.self, rows),
        scanDense(resolve(folder, 'env.f32'), legacyWidths.env, rows),
      ])
    : [];
  // Legacy exports retain unclamped coordinates for v4.3/v5.3 compatibility.
  const { columns, maxAbs } = observations;
  const nonfinite = [observations, ...legacy].reduce((total, scan) => total + scan.nonfinite, 0);
  const constant = columns.filter((c) => c.is_constant);
  const empty = new Set(constant.filter((c) => c.min === 0).map((c) => c.name));
  const expected = constant
    .filter((c) => expectedSparse(c.name, c.min, empty, opponents, corpus))
    .map((c) => c.name);
  const unexpected = constant.map((c) => c.name).filter((name) => !expected.includes(name));
  // 保留旧报告的核心列视图，严格门槛检查整个已选布局。
  const core = columns.filter((c) => /^(self|environment)\./.test(c.name));
  const coreColumns = Object.fromEntries(core.map(({ name, mean, std }) => [name, { mean, std }]));
  const zeroColumns = core
    .filter((c) => empty.has(c.name) && !expected.includes(c.name))
    .map((c) => c.name);
  const { attacks, missed, afterBasic, missedAfterBasic } = reachability;
  const missedRatio = attacks > 0 ? missed / attacks : null;
  const checks = {
    max_abs_dense: {
      value: maxAbs,
      threshold: MAX_DENSE_FEATURE,
      passed: rows > 0 && maxAbs <= MAX_DENSE_FEATURE,
    },
    nonfinite_dense: { value: nonfinite, passed: nonfinite === 0 },
    raw_nonfinite_before_sanitization: {
      value: rawNonfiniteBeforeSanitization,
      passed: rawNonfiniteBeforeSanitization === 0,
    },
    invalid_token_count: { value: invalidTokens, passed: invalidTokens === 0 },
    constant_zero_core_columns: { value: zeroColumns, passed: rows > 0 && !zeroColumns.length },
    unexpected_constant_columns: { value: unexpected, passed: rows > 0 && !unexpected.length },
    missed_attack_ratio: {
      value: missedRatio,
      threshold: MAX_MISSED_ATTACK_RATIO,
      passed: missedRatio !== null && missedRatio <= MAX_MISSED_ATTACK_RATIO,
    },
  };
  const report = {
    passed: Object.values(checks).every((check) => check.passed),
    rows,
    max_abs_dense: maxAbs,
    nonfinite_dense: nonfinite,
    nonfinite_dense_values: nonfinite,
    raw_nonfinite_before_sanitization: rawNonfiniteBeforeSanitization,
    invalid_token_count: invalidTokens,
    columns,
    constant_columns: constant.map((c) => c.name),
    expected_sparse_constant_columns: expected,
    unexpected_constant_columns: unexpected,
    core_columns: coreColumns,
    constant_zero_core_columns: zeroColumns,
    attack_boundaries: attacks,
    missed_attacks: missed,
    missed_attack_ratio: missedRatio,
    attack_boundaries_after_basic_hold: afterBasic,
    missed_attacks_after_basic_hold: missedAfterBasic,
    missed_attack_ratio_after_basic_hold: afterBasic ? missedAfterBasic / afterBasic : null,
    checks,
  };
  await writeFile(resolve(folder, 'health.json'), JSON.stringify(report, null, 2) + '\n');
  return report;
}
