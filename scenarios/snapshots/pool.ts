import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import {
  checkPoolProvenance,
  inputPath,
  snapshotSource,
  verifyGrpoRows,
  verifyPressureRows,
  grpoFormat,
  type createReplayIndex,
} from './provenance.ts';
import { validateCategory, validateDescriptor, validateNormal } from './validation.ts';
import { unpackSnapshot } from './codec.ts';
import { sourceTypes, type SourceType, type SnapshotRow, type LegacyRow } from './types.ts';

export const defaultPool = new URL(
  '../../output/analysis/pressure-train-snapshots-top10.json',
  import.meta.url,
);
export const poolFormat = 'pressure-training/v1';

export interface PoolFilter {
  sourceType?: SourceType;
  opponent?: number;
  category?: string;
  seed?: number;
}
export interface PoolOptions extends PoolFilter {
  specialist?: boolean;
  combo?: boolean;
  generic?: boolean;
  normal?: boolean;
  verifiedSha256?: string;
  index?: ReturnType<typeof createReplayIndex>;
  verifyMaster?: (rows: LegacyRow[]) => Promise<unknown>;
  verifyRival?: (rows: LegacyRow[], manifest: string, targetChar: number) => Promise<unknown>;
}
type PoolDocument = {
  format: string;
  snapshots: LegacyRow[];
  targetChar?: number;
  source?: string;
  opponentModel?: string;
  replayManifest?: string;
};
export function seededRandom(seed: number) {
  if (!Number.isInteger(seed)) throw Error('Invalid sampling seed');
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
function groupRows(
  input: SnapshotRow[],
  filter: PoolFilter,
  targetChar?: number,
  opponentModel?: string,
) {
  const { sourceType, category, opponent, seed = 0 } = filter;
  if (sourceType !== undefined && !sourceTypes.includes(sourceType))
    throw Error('Invalid snapshot sourceType');
  const rows = input.filter(
    (row) =>
      (sourceType === undefined || sourceType === row.sourceType) &&
      (category === undefined || category === row.category) &&
      (opponent === undefined || opponent === row.opponent),
  );
  const groups = Map.groupBy(rows, (row) => row.opponent);
  const byCategory = Map.groupBy(rows, (row) => row.category);
  const bySourceType = Map.groupBy(rows, (row) => row.sourceType);
  const random = seededRandom(seed);
  function restore(row: SnapshotRow) {
    if (!row) throw RangeError('Invalid snapshot index');
    return unpackSnapshot(row, targetChar);
  }
  return {
    rows,
    groups,
    byCategory,
    bySourceType,
    seed,
    restore,
    targetChar,
    opponentModel,
    at(i: number) {
      if (!Number.isInteger(i)) throw RangeError('Invalid snapshot index');
      return restore(rows[i]);
    },
    sample(char: number, rng = random) {
      const group = groups.get(char);
      if (!group?.length) throw Error('No training snapshots for opponent ' + char);
      return restore(group[Math.floor(rng() * group.length)]);
    },
  };
}
export function createSnapshotPool(input: SnapshotRow[], filter: PoolFilter = {}) {
  for (const row of input) {
    validateDescriptor(row);
    if (!sourceTypes.includes(row.sourceType)) throw Error('Invalid snapshot sourceType');
  }
  return { ...groupRows(input, filter), format: 'memory', provenance: 'unverified' as const };
}
export async function loadTrainingPool(
  path: string | URL = defaultPool,
  options: PoolOptions = {},
) {
  const file = inputPath(path);
  const bytes = await readFile(file);
  const provenance = checkPoolProvenance(bytes, options.verifiedSha256);
  const audited = provenance === 'independently_audited';
  const doc: PoolDocument = JSON.parse(bytes.toString('utf8'));
  if (!doc.snapshots?.length) throw Error('Empty training pool');
  const rows = doc.snapshots.map((row) => {
    validateDescriptor(row);
    return { ...row, sourceType: snapshotSource(row) };
  });
  let targetChar = doc.targetChar;
  if (options.normal || doc.format === 'normal-rival/v1') {
    if (
      !options.normal ||
      !audited ||
      doc.format !== 'normal-rival/v1' ||
      targetChar === undefined ||
      ![0, 2, 6, 7, 13].includes(targetChar)
    )
      throw Error('Expected a pinned normal rival snapshot bank');
    for (const row of rows) validateNormal(row, targetChar);
  } else if (doc.format === grpoFormat) {
    if (!audited) {
      if (doc.source === 'classic-modern-master-v5.2') {
        if (!options.verifyMaster)
          throw Error('Master pool requires an independent audit or source verifier');
        await options.verifyMaster(doc.snapshots);
      } else await verifyGrpoRows(rows, options.index);
    }
  } else if (doc.format === poolFormat) {
    targetChar ??= 5;
    const rival = targetChar !== 5;
    if (
      rival &&
      (!options.generic ||
        options.specialist ||
        !Number.isInteger(targetChar) ||
        typeof doc.replayManifest !== 'string')
    )
      throw Error('Rival combo pool requires a generic episode and replay provenance');
    for (const row of rows) validateCategory(row, targetChar, options.specialist, options.combo);
    if (!audited) {
      if (rival) {
        if (!options.verifyRival)
          throw Error('Rival pool requires an independent audit or source verifier');
        await options.verifyRival(
          rows,
          inputPath(resolve(dirname(file), doc.replayManifest!)),
          targetChar,
        );
      } else await verifyPressureRows(rows);
    }
  } else throw Error('Unsupported training pool');
  const opponentModel = doc.opponentModel && resolve(dirname(file), doc.opponentModel);
  return { ...groupRows(rows, options, targetChar, opponentModel), format: doc.format, provenance };
}
export type SnapshotPool = Awaited<ReturnType<typeof loadTrainingPool>>;
