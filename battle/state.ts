import { deserialize, serialize } from 'node:v8';
import type { BattleState } from '../types/soku.d.ts';

// Same structured-clone format as the replay snapshot pools. The prefix versions
// the battle schema. Base64 makes a snapshot portable through JSON and workers.
const prefix = 'th123:v1:';
export type BattleSnapshot = string;

export function cloneBattleState(state: BattleState): BattleState {
  return structuredClone(state);
}

export function serializeBattleState(state: BattleState): BattleSnapshot {
  return prefix + serialize(state).toString('base64');
}

/** Restore an engine snapshot, including the entire MT array, index and draw count. */
export function deserializeBattleState(snapshot: BattleSnapshot): BattleState {
  if (typeof snapshot !== 'string' || !snapshot.startsWith(prefix)) {
    throw new TypeError('Unsupported battle snapshot format');
  }
  const state: BattleState = deserialize(Buffer.from(snapshot.slice(prefix.length), 'base64'));
  if (
    !Number.isSafeInteger(state?.frame) ||
    !(state.rng?.mt instanceof Uint32Array) ||
    !(state.groundHeight instanceof Float32Array) ||
    state.players?.length !== 2 ||
    !state.players.every((player) => player.mem instanceof Uint8Array) ||
    state.objectManagers?.length !== 2
  ) {
    throw new TypeError('Invalid battle snapshot');
  }
  return state;
}
