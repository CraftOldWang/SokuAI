/** 扫描写出的浮点列，并汇总用实际回放帧检验的攻击决策时机。 */
import { open, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import type { FeatureLayout } from '../../features/index.ts';

const MAX_ABS_DENSE = 50;
const MAX_MISSED_ATTACK_RATIO = 0.02;

// 其他列可以因角色、动作或物件从未出现而全为零。
const CORE_COLUMNS = {
  self: [
    [0, 'height'],
    [1, 'velocity_x'],
    [2, 'velocity_y'],
    [3, 'airborne'],
    [6, 'hp'],
    [7, 'spirit'],
    [8, 'max_spirit'],
    [15, 'pose_frame'],
    [16, 'action_frame'],
    [23, 'sequence_progress'],
  ],
  environment: [
    [0, 'relative_x'],
    [1, 'relative_y'],
    [2, 'velocity_x'],
    [3, 'velocity_y'],
    [4, 'airborne'],
    [6, 'hp'],
    [7, 'spirit'],
    [11, 'pose_frame'],
    [12, 'action_frame'],
    [13, 'max_spirit'],
  ],
} as const;

/** 统计样本中的攻击边界，以及其中紧随基础持续动作的边界。 */
export type ReplayReachability = {
  attacks: number;
  missed: number;
  afterBasic: number;
  missedAfterBasic: number;
};

type CoreColumn = { index: number; name: string; count: number; mean: number; m2: number };

async function scanDense(file: string, width: number, rows: number, core: CoreColumn[] = []) {
  const fileHandle = await open(file, 'r');
  try {
    const rowBytes = width * 4;
    const { size } = await fileHandle.stat();
    if (size !== rows * rowBytes) throw Error(`Unexpected size of ${file}`);
    let maxAbs = 0;
    let nonfinite = 0;
    if (!rowBytes) return { maxAbs, nonfinite };
    const bytes = Buffer.allocUnsafe(rowBytes * 1024);
    const values = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let offset = 0; offset < size;) {
      const length = Math.min(bytes.length, size - offset);
      let got = 0;
      while (got < length) {
        const { bytesRead } = await fileHandle.read(bytes, got, length - got, offset + got);
        if (!bytesRead) throw Error(`Incomplete dense column file ${file}`);
        got += bytesRead;
      }
      for (let i = 0; i < length; i += 4) {
        const value = values.getFloat32(i, true);
        if (Number.isFinite(value)) maxAbs = Math.max(maxAbs, Math.abs(value));
        else nonfinite++;
      }
      for (let row = 0; row < length; row += rowBytes) {
        for (const column of core) {
          const value = values.getFloat32(row + column.index * 4, true);
          if (!Number.isFinite(value)) continue;
          const delta = value - column.mean;
          column.count++;
          column.mean += delta / column.count;
          column.m2 += delta * (value - column.mean);
        }
      }
      offset += length;
    }
    return { maxAbs, nonfinite };
  } finally {
    await fileHandle.close();
  }
}

/** 记录数据规模、必需核心列的分布，以及攻击决策可达性。 */
export async function writeDatasetHealth(
  folder: string,
  layout: FeatureLayout,
  rows: number,
  reachability: ReplayReachability,
  legacyWidths?: { self: number; env: number },
) {
  const core: CoreColumn[] = [];
  for (const { block, denseOffset } of layout.entries) {
    if (block.id !== 'self' && block.id !== 'environment') continue;
    for (const [offset, field] of CORE_COLUMNS[block.id])
      core.push({
        index: denseOffset + offset,
        name: `${block.id}.${field}`,
        count: 0,
        mean: 0,
        m2: 0,
      });
  }
  const observations = await scanDense(
    resolve(folder, 'dense.f32'),
    layout.denseDim + layout.entityCapacity,
    rows,
    core,
  );
  const legacy = legacyWidths
    ? await Promise.all([
        scanDense(resolve(folder, 'self.f32'), legacyWidths.self, rows),
        scanDense(resolve(folder, 'env.f32'), legacyWidths.env, rows),
      ])
    : [];
  const maxAbs = Math.max(observations.maxAbs, ...legacy.map((scan) => scan.maxAbs));
  const nonfinite = [observations, ...legacy].reduce((total, scan) => total + scan.nonfinite, 0);
  const coreColumns = Object.fromEntries(
    core.map(({ name, count, mean, m2 }) => [
      name,
      { mean, std: Math.sqrt(Math.max(0, m2) / Math.max(1, count)) },
    ]),
  );
  const zeroColumns = Object.entries(coreColumns)
    .filter(([, { mean, std }]) => mean === 0 && std === 0)
    .map(([name]) => name);
  const { attacks, missed, afterBasic, missedAfterBasic } = reachability;
  const missedRatio = attacks > 0 ? missed / attacks : null;
  const checks = {
    max_abs_dense: {
      value: maxAbs,
      threshold: MAX_ABS_DENSE,
      passed: rows > 0 && !nonfinite && maxAbs <= MAX_ABS_DENSE,
    },
    constant_zero_core_columns: { value: zeroColumns, passed: rows > 0 && !zeroColumns.length },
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
    nonfinite_dense_values: nonfinite,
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
