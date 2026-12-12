import type { Side } from '../../battle/types.ts';

export const sourceTypes = ['human_replay', 'synthetic_drill', 'self_play'] as const;
export type SourceType = (typeof sourceTypes)[number];
export interface SnapshotKey {
  side: Side;
  opponent: number;
  frame: number;
  round: number;
  category: string;
  replay: string;
  set: string | number;
  targetChar?: number;
  sha256?: string;
  seed?: number;
  tag?: string;
  baseFrame?: number;
  spellConfirmSlot?: number;
  spellConfirmCardId?: number;
  starter?: number;
  sourceType: SourceType;
}
export type SnapshotRow = SnapshotKey & { packed: string };
export type LegacyKey = Omit<SnapshotKey, 'sourceType'> & { sourceType?: SourceType };
export type LegacyRow = LegacyKey & { packed: string };
export interface Replay {
  id: string;
  set: string | number;
  oppId: number;
  ratings?: number[];
  file: string;
  bytes: number;
  characters: number[];
  verified?: { ok: boolean; frameCount?: number };
  sha256?: string;
}
export type Anchor = { replay: string; set: string | number; opponent: number };
export type Pin = { id: string; set: string | number; sha256: string };
export type Guard = { sets: Set<string>; ids: Set<string>; hashes: Set<string> };
export interface ReplaySources {
  manifest: { replays: Replay[] };
  pressure: { snapshots: Anchor[] };
  pins: Pin[];
  combo: {
    heldSets: (string | number)[];
    heldReplays: Pin[];
    snapshots: (Anchor & { sha256: string })[];
  };
  replayRoot: string;
}
