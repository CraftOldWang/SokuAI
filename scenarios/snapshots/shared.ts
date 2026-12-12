/**
 * 【scenarios/ 场景层】把已加载的训练快照池放入共享内存。
 * 主线程写入压缩记录和偏移表，工作线程按对手定位并恢复选中行。
 */

import type { SnapshotKey } from './types.ts';
import { restoreSnapshot } from './codec.ts';
import { loadTrainingPool, seededRandom, type PoolOptions, type SnapshotPool } from './pool.ts';

/** 先走训练池的完整加载校验，再转换为可跨线程传递的共享结构。 */
export async function loadSharedTrainingPool(path?: string | URL, options?: PoolOptions) {
  return shareTrainingPool(await loadTrainingPool(path, options));
}
/** 按对手连续存放描述和压缩战局，用索引保留原始行序与重复样本。 */
export function shareTrainingPool(pool: SnapshotPool) {
  const groups = new Map<number, [number, number]>(),
    records: Buffer[][] = [];
  // Sort indices rather than matching rows by reference. A row can be sampled more than once.
  const originals = Map.groupBy(pool.rows.keys(), (i) => pool.rows[i].opponent);
  const indices = new Int32Array(new SharedArrayBuffer(pool.rows.length * 4));
  let bytes = 0;
  for (const [char, rows] of originals) {
    const start = records.length;
    for (const index of rows) {
      const row = pool.rows[index];
      const { packed, ...descriptor } = row;
      indices[index] = records.length;
      const key = Buffer.from(JSON.stringify(descriptor));
      const state = Buffer.from(packed, 'base64');
      records.push([key, state]);
      bytes += key.length + state.length;
    }
    groups.set(char, [start, rows.length]);
  }
  if (bytes > 0xffffffff) throw RangeError('Shared snapshot offsets exceed uint32');
  const data = new Uint8Array(new SharedArrayBuffer(bytes));
  const offsets = new Uint32Array(new SharedArrayBuffer((records.length * 2 + 1) * 4));
  let offset = 0,
    i = 0;
  for (const record of records) {
    for (const part of record) {
      offsets[i++] = offset;
      data.set(part, offset);
      offset += part.length;
    }
  }
  offsets[i] = offset;
  return {
    data,
    offsets,
    groups,
    targetChar: pool.targetChar,
    indices,
    opponentModel: pool.opponentModel,
    format: pool.format,
    seed: pool.seed,
    provenance: pool.provenance,
  };
}

// 工作线程按偏移表定位压缩记录，再按对手对应的区间采样。
/** 在工作端绑定共享字节和偏移表，沿用原池审计状态，抽中后才解压。 */
export function attachTrainingPool({
  data,
  offsets,
  groups,
  targetChar,
  indices,
  opponentModel,
  seed,
  format,
  provenance,
}: ReturnType<typeof shareTrainingPool>) {
  const random = seededRandom(seed);
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  function restore(index: number) {
    if (!Number.isInteger(index) || index < 0 || 2 * index + 2 >= offsets.length)
      throw Error('Invalid snapshot index');
    const i = 2 * index;
    const descriptor: SnapshotKey = JSON.parse(bytes.toString('utf8', offsets[i], offsets[i + 1]));
    return restoreSnapshot(
      bytes.subarray(offsets[i + 1], offsets[i + 2]),
      descriptor,
      targetChar ?? descriptor.targetChar,
    );
  }
  return {
    groups,
    opponentModel,
    format,
    provenance,
    at: (i: number) => restore(indices[i]),
    /** 先按对手角色号选组，再用给定随机源等概率抽一行并恢复战局。 */
    sample(char: number, rng = random) {
      const group = groups.get(char);
      if (!group) throw Error('No training snapshots for opponent ' + char);
      return restore(group[0] + Math.floor(rng() * group[1]));
    },
  };
}
