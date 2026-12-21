/** Validate the BC partition before opening any replay, then read only train episode slices. */
import {
  closeSync,
  existsSync,
  lstatSync,
  openSync,
  readFileSync,
  readSync,
  statSync,
} from 'node:fs';
import { dirname, resolve } from 'node:path';
import { loadActionContract, modelFingerprints } from '../../../contracts/index.ts';
import { createLayout } from '../../../features/layout.ts';
import { inputPath, sha256 } from '../../../scenarios/snapshots/provenance.ts';
import type { ManifestRow } from '../replay-io.ts';

interface Episode {
  start: number;
  length: number;
  frames?: number;
  group: string;
  replayId: string;
  side: 0 | 1;
  round: number;
}
interface Split {
  trainSets: string[];
  valSets: string[];
}
interface BCMeta {
  obsDelayFrames?: number;
  planner?: 'forecast' | 'static';
  denseDtype?: 'f16' | 'f32';
  denseFile?: string;
  basicHoldCadence?: number;
  macroMode: string;
  blockIds: string[];
  layoutFingerprint: string;
  actionsFingerprint?: string;
  actionFingerprint?: string;
  macroCount: number;
  delayBuckets: number[];
  totalMacroSteps: number;
  selectionManifestSha256?: string;
  episodes: Episode[];
  split?: Split;
}

// Reject links before following them, including directory junctions on Windows.
export function checkedPath(file: string): string {
  const path = inputPath(file);
  const parts = [];
  for (let p = path; dirname(p) !== p; p = dirname(p)) parts.push(p);
  for (const p of parts.reverse()) {
    if (lstatSync(p, { throwIfNoEntry: false })?.isSymbolicLink())
      throw Error('Linked demo path: ' + p);
  }
  return path;
}

export function loadHumanBC(dataset: string, manifest: string, splitPath?: string) {
  const dir = checkedPath(dataset);
  const file = (name: string) => checkedPath(resolve(dir, name));
  const meta: BCMeta = JSON.parse(readFileSync(file('meta.json'), 'utf8'));
  const layout = createLayout(meta.blockIds);
  const actionFingerprint = modelFingerprints().actionsFingerprint;
  const actions = loadActionContract();
  const macroCount = actions.macroNames.length,
    delayCount = actions.delayBuckets.length;
  if (
    meta.macroMode !== 'youmu' ||
    !Array.isArray(meta.blockIds) ||
    meta.layoutFingerprint !== layout.fingerprint ||
    (meta.actionsFingerprint ?? meta.actionFingerprint) !== actionFingerprint ||
    (meta.actionFingerprint !== undefined && meta.actionFingerprint !== actionFingerprint) ||
    !Array.isArray(meta.delayBuckets) ||
    meta.delayBuckets.length !== delayCount ||
    actions.delayBuckets.some((frame, i) => meta.delayBuckets[i] !== frame) ||
    meta.macroCount !== macroCount
  )
    throw Error('Incompatible Youmu BC layout or actions fingerprint');

  const raw = readFileSync(checkedPath(manifest));
  const manifestSha256 = sha256(raw);
  // An external split may supply missing metadata, never override BC validation membership.
  const partitions: Split[] = meta.split ? [meta.split] : [];
  const splitFiles = new Set(
    [file('verification.json'), file('split.json')].filter((path) => existsSync(path)),
  );
  if (splitPath) splitFiles.add(checkedPath(splitPath));
  const pins = [meta.selectionManifestSha256];
  for (const path of splitFiles) {
    const document = JSON.parse(readFileSync(path, 'utf8'));
    pins.push(document.selection?.sha256);
    partitions.push(document.split ?? document);
  }
  if (pins.some((hash) => hash !== undefined && hash !== manifestSha256))
    throw Error('BC replay manifest SHA-256 mismatch');
  if (
    !partitions.length ||
    partitions.some((p) => !Array.isArray(p.trainSets) || !Array.isArray(p.valSets))
  )
    throw Error('Missing BC trainSets/valSets split');
  const [split, ...others] = partitions;
  const train = new Set(split.trainSets.map(String)),
    val = new Set(split.valSets.map(String));
  const matches = (groups: Set<string>, names: string[]) =>
    groups.size === names.length && names.every((name) => groups.has(String(name)));
  if (
    !train.size ||
    [...train].some((group) => val.has(group)) ||
    others.some((p) => !matches(train, p.trainSets) || !matches(val, p.valSets))
  )
    throw Error('Invalid BC train/validation split');

  const { replays }: { replays: ManifestRow[] } = JSON.parse(raw.toString());
  const catalog = new Map(replays.map((row) => [row.id, row]));
  if (catalog.size !== replays.length) throw Error('Duplicate replayId in BC manifest');
  const excludedIds = new Set<string>(),
    excludedHashes = new Set<string>(),
    excludedPaths = new Set<string>();
  const pathOf = (row: ManifestRow) => resolve(dirname(manifest), row.file);
  for (const row of replays) {
    if (!val.has(String(row.set))) continue;
    if (!/^[a-f0-9]{64}$/i.test(row.sha256 ?? ''))
      throw Error('Missing validation SHA-256: ' + row.id);
    excludedIds.add(row.id);
    excludedHashes.add(row.sha256!.toLowerCase());
    excludedPaths.add(pathOf(row).toLowerCase());
  }

  const training = new Set<Episode>();
  let offset = 0;
  for (const ep of meta.episodes) {
    const row = catalog.get(ep.replayId);
    const group = String(ep.group);
    if (
      !row ||
      group !== String(row.set) ||
      (!train.has(group) && !val.has(group)) ||
      (ep.side !== 0 && ep.side !== 1) ||
      !Number.isInteger(ep.round) ||
      (ep.frames !== undefined && (!Number.isSafeInteger(ep.frames) || ep.frames < 1)) ||
      ep.start !== offset ||
      !Number.isSafeInteger(ep.length) ||
      ep.length < 1
    )
      throw Error('Unverified BC episode or split: ' + ep.replayId);
    offset += ep.length;
    if (val.has(group)) continue;
    if (
      !/^[a-f0-9]{64}$/i.test(row.sha256 ?? '') ||
      excludedIds.has(row.id) ||
      excludedHashes.has(row.sha256!.toLowerCase()) ||
      excludedPaths.has(pathOf(row).toLowerCase()) ||
      row.verified?.ok === false ||
      (row.characters && row.characters[ep.side] !== 5)
    )
      throw Error('Excluded or invalid train replay: ' + ep.replayId);
    training.add(ep);
  }
  if (offset !== meta.totalMacroSteps || !training.size) throw Error('Invalid BC episode coverage');
  const episodes = Map.groupBy(training, (ep) => ep.replayId);
  function readReplay(id: string) {
    if (!episodes.has(id)) throw Error('Not a BC training replay: ' + id);
    const row = catalog.get(id)!;
    const bytes = readFileSync(checkedPath(pathOf(row)));
    const digest = sha256(bytes);
    if (
      digest !== row.sha256!.toLowerCase() ||
      excludedHashes.has(digest) ||
      (row.bytes !== undefined && row.bytes !== bytes.length)
    )
      throw Error('Train replay SHA-256 mismatch: ' + id);
    return { bytes, digest };
  }

  function column(name: string, width: number) {
    const path = file(name);
    if (statSync(path).size !== width * offset) throw Error('Invalid BC column ' + name);
    return ({ start, length }: Episode) => {
      const buf = Buffer.allocUnsafe(length * width);
      const fd = openSync(path, 'r');
      try {
        if (readSync(fd, buf, 0, buf.length, start * width) !== buf.length)
          throw Error('Short BC read: ' + name);
      } finally {
        closeSync(fd);
      }
      return buf;
    };
  }

  // The modular exporter appends validity floats to dense and packs macro/delay in targets.u16.
  const validity = existsSync(file('validity.u8'))
    ? column('validity.u8', layout.entityCapacity)
    : null;
  const dtype = meta.denseDtype ?? 'f32';
  const denseFile = meta.denseFile ?? 'dense.' + dtype;
  if ((dtype !== 'f16' && dtype !== 'f32') || denseFile !== 'dense.' + dtype)
    throw Error('Invalid BC dense format');
  const denseWidth =
    (dtype === 'f16' ? 2 : 4) * (layout.denseDim + (validity ? 0 : layout.entityCapacity));
  const dense = column(denseFile, denseWidth),
    tokens = column('tokens.i32', 4 * layout.tokenDim);
  const frames = column('frame_index.u32', 4),
    rounds = column('round_index.u32', 4);
  const macroMasks = column(
    existsSync(file('macro_masks.u8')) ? 'macro_masks.u8' : 'macro_mask.u8',
    macroCount,
  );
  const delayMasks = column('delay_masks.u16', 2 * macroCount);
  const packed = existsSync(file('targets.u16')) ? column('targets.u16', 2) : null;
  const macro = packed ? null : column('macro.u8', 1),
    delay = packed ? null : column('delay.u8', 1);
  const flags = existsSync(file('flags.u8')) ? column('flags.u8', 1) : null;
  const cancel = flags ? null : column('is_cancel.u8', 1);
  const contract = {
    blockIds: layout.blockIds,
    layoutFingerprint: layout.fingerprint,
    actionFingerprint,
    denseDim: layout.denseDim,
    tokenDim: layout.tokenDim,
    validityDim: layout.entityCapacity,
    macroCount,
    delayCount,
  };

  function readEpisode(ep: Episode) {
    if (!training.has(ep)) throw Error('Not a BC training episode');
    const positions = frames(ep),
      round = rounds(ep),
      targets = packed?.(ep);
    const macros = macro?.(ep),
      delays = delay?.(ep),
      mask = macroMasks(ep),
      bits = delayMasks(ep);
    const status = flags?.(ep),
      cancels = cancel?.(ep);
    const floats = dense(ep),
      ids = tokens(ep),
      valid = validity?.(ep);
    const decisions = [];
    let previous = -1;
    for (let i = 0; i < ep.length; i++) {
      const frame = positions.readUInt32LE(i * 4);
      if (round.readUInt32LE(i * 4) !== ep.round || frame <= previous)
        throw Error('Invalid BC round/frame coordinates');
      previous = frame;
      if (status && status[i] & 8) continue;
      const m = targets ? targets[2 * i] : macros![i],
        d = targets ? targets[2 * i + 1] : delays![i];
      const pos = i * macroCount;
      const legal =
        m < macroCount &&
        d < delayCount &&
        mask[pos + m] > 0 &&
        !!(bits.readUInt16LE(2 * (pos + m)) & (1 << d));
      const isCancel = status ? (status[i] >> 1) & 1 : cancels![i];
      if (isCancel > 1) throw Error('Invalid BC cancellation flag');
      decisions.push({
        i,
        frame,
        macro: m,
        delay: d,
        isCancel,
        legal,
        verified: !status || !!(status[i] & 1),
      });
    }
    function observations(i: number) {
      let row = floats.subarray(i * denseWidth, (i + 1) * denseWidth);
      if (dtype === 'f16') {
        const view = new DataView(row.buffer, row.byteOffset, row.length);
        const decoded = new Float32Array(row.length / 2);
        for (let j = 0; j < decoded.length; j++) decoded[j] = view.getFloat16(2 * j, true);
        row = Buffer.from(decoded.buffer);
      }
      if (valid) {
        const start = i * layout.entityCapacity;
        const values = Float32Array.from(valid.subarray(start, start + layout.entityCapacity));
        row = Buffer.concat([row, Buffer.from(values.buffer)]);
      }
      return {
        'dense.f32': row,
        'tokens.i32': ids.subarray(i * layout.tokenDim * 4, (i + 1) * layout.tokenDim * 4),
        'macro_masks.u8': mask.subarray(i * macroCount, (i + 1) * macroCount),
        'delay_masks.u16': bits.subarray(2 * i * macroCount, 2 * (i + 1) * macroCount),
      };
    }
    const endFrame = ep.frames === undefined ? previous : positions.readUInt32LE(0) + ep.frames - 1;
    return { decisions, observations, endFrame };
  }
  return {
    contract,
    layout,
    planner: meta.planner ?? 'forecast',
    obsDelayFrames: meta.obsDelayFrames ?? 0,
    basicHoldCadence:
      meta.basicHoldCadence === undefined ? actions.basicHoldCadence : meta.basicHoldCadence,
    episodes,
    readReplay,
    readEpisode,
    manifestSha256,
    validationReplays: excludedIds.size,
  };
}
