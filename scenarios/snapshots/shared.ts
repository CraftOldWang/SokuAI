import type { SnapshotKey } from './types.ts';
import { restoreSnapshot } from './codec.ts';
import { loadTrainingPool, seededRandom, type PoolOptions, type SnapshotPool } from './pool.ts';

export async function loadSharedTrainingPool(path?: string | URL, options?: PoolOptions) {
  return shareTrainingPool(await loadTrainingPool(path, options));
}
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
    sample(char: number, rng = random) {
      const group = groups.get(char);
      if (!group) throw Error('No training snapshots for opponent ' + char);
      return restore(group[0] + Math.floor(rng() * group[1]));
    },
  };
}
