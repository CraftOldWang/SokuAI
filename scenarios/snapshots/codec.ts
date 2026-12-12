import { deflateRawSync, inflateRawSync } from 'node:zlib';
import { serialize, deserialize } from 'node:v8';
import { isDeepStrictEqual } from 'node:util';
import { serializeBattleState, deserializeBattleState } from '../../battle/state.ts';
import type { BattleState } from '../../battle/types.ts';
import type { LegacyKey, SnapshotRow, SnapshotKey } from './types.ts';
import { snapshotSource } from './provenance.ts';
import { validateStart, validateDescriptor } from './validation.ts';

export function packSnapshot(key: SnapshotKey, state: BattleState): SnapshotRow {
  validateDescriptor(key);
  if (!key.sourceType) throw Error('Missing snapshot sourceType');
  snapshotSource(key);
  const bytes = serialize({ key, snapshot: serializeBattleState(state) });
  return { ...key, packed: deflateRawSync(bytes).toString('base64') };
}
// Some older analysis readers decode {key,state} with v8 directly.
export function packLegacy(key: LegacyKey, state: BattleState) {
  return { ...key, packed: deflateRawSync(serialize({ key, state })).toString('base64') };
}
export function restoreSnapshot(
  packed: Uint8Array,
  descriptor: LegacyKey,
  targetChar = descriptor.targetChar ?? 5,
) {
  const envelope: { key: LegacyKey; state?: BattleState; snapshot?: string } = deserialize(
    inflateRawSync(packed),
  );
  const { key } = envelope;
  const state =
    envelope.snapshot === undefined ? envelope.state : deserializeBattleState(envelope.snapshot);
  const sourceType = snapshotSource(key);
  if (
    !state ||
    !isDeepStrictEqual(
      { ...key, sourceType },
      { ...descriptor, sourceType: snapshotSource(descriptor) },
    ) ||
    state.frame !== key.frame ||
    state.currentRound !== key.round ||
    state.players[key.side]?.characterId !== targetChar ||
    state.players[1 - key.side]?.characterId !== key.opponent
  )
    throw Error('Snapshot cache mismatch');
  validateStart(key, state);
  return { state, key: { ...key, sourceType } };
}
export function unpackSnapshot({ packed, ...key }: SnapshotRow, targetChar?: number) {
  return restoreSnapshot(Buffer.from(packed, 'base64'), key, targetChar);
}
export { packSnapshot as pack };
