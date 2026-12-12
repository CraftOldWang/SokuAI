import type {
  AnimationFrame, BattleData, Box, CardTable, CharacterId, Direction, MatchData, MoveFrame,
} from '../../types/soku.d.ts';

type Bytes = Uint8Array | ArrayBuffer;
type PatternKind = 'move' | 'anim';
type PatternOptions = PatternKind | { payload: PatternKind; path?: string } | { path: string };

interface ArchiveEntry {
  name: string;
  offset: number;
  size: number;
}

interface ZipEntry extends ArchiveEntry {
  compressedSize: number;
  method: number;
}

interface Archive {
  kind: 'zip' | 'tasofro';
  entries: ArchiveEntry[];
  read(name: string): Uint8Array;
  readEntry(entry: ArchiveEntry): Uint8Array;
}

type ArchiveInput = { name: string; bytes: Bytes };
type CloneRecord = { kind: 'clone'; actionId: number; targetId: number };

type PackedFrames<Frame> =
  | { frames: Frame[]; frameCount?: never; frameOffset?: never }
  | { frames?: never; frameCount: number; frameOffset: number };

type PatternSequence<K extends PatternKind> = {
  kind: K;
  actionId: number;
  sequenceIndex: number;
  actionName: string;
  loop: number;
  isLoop: boolean;
} & (K extends 'move'
  ? { moveLock: number; actionLock: number } & PackedFrames<MoveFrame>
  : PackedFrames<AnimationFrame>);

interface PatternBase<K extends PatternKind> {
  provenance: { layoutSource: 'shady-packer'; vanillaVerified: true; note: string };
  payload: K;
  version: 5;
  declaredObjectCount: number;
  onDiskRecordCount: number;
  objectCountMatched: boolean;
  records: ({ type: 'clone'; clone: CloneRecord } | { type: 'sequence'; sequence: PatternSequence<K> })[];
  clones: CloneRecord[];
  byAction: Map<number, PatternSequence<K>[]>;
  erasedDuplicateIds: number[];
}

type LegacyPattern<K extends PatternKind> = PatternBase<K> & {
  images: { name: string; slot: Uint8Array }[];
  sequences: PatternSequence<K>[];
  packedBytes?: never;
};
type SharedPattern<K extends PatternKind> = PatternBase<K> & {
  images: { length: number };
  packedBytes: Uint8Array<SharedArrayBuffer>;
  sequences?: never;
};
export type Pattern<K extends PatternKind = PatternKind> = K extends PatternKind
  ? LegacyPattern<K> | SharedPattern<K>
  : never;

interface CardTables {
  common: CardTable | null;
  byCharacter: Map<CharacterId, CardTable>;
}

export interface MatchAssets {
  /** 公共动作以 -1 为键，其余以角色 ID 为键。 */
  movePatterns: Map<CharacterId, Pattern<'move'>>;
  effectPattern: Pattern<'anim'>;
  weatherPattern: Pattern<'anim'>;
  cardTables: CardTables;
}

interface AssetStore {
  importArchives: (...args: never[]) => unknown;
  getPattern: (...args: never[]) => unknown;
  listPatterns(): readonly unknown[];
}

/** 建立共享 .pat 帧索引，帧对象在需要时解码。 */
export function indexSharedPattern<K extends PatternKind>(bytes: Uint8Array, options: K | { payload: K; path?: string }): SharedPattern<K>;
export function indexSharedPattern(bytes: Uint8Array, options: PatternOptions): SharedPattern<'move'> | SharedPattern<'anim'>;

/** 是否以 ZIP 签名开头。 */
export function a(bytes: Bytes): boolean;
export function b(bytes: Bytes): ZipEntry[];
export function c(bytes: Bytes, entry: ZipEntry): Uint8Array;
/** 原地异或解密并返回同一字节数组。 */
export function d<T extends Uint8Array>(bytes: T, seed: number, step: number, delta: number): T;
export function e(bytes: Bytes): Archive;
/** 只检查 .pat 文件头。 */
export function f(bytes: Bytes): { byteLength: number; headerHex: string; unresolved: true; reason: string };
/** 解析 .pat 的记录和帧。 */
export function g<K extends PatternKind>(bytes: Bytes, options: K | { payload: K; path?: string }, indexed: true): SharedPattern<K>;
export function g<K extends PatternKind>(bytes: Bytes, options: K | { payload: K; path?: string }, indexed?: false): LegacyPattern<K>;
export function g(bytes: Bytes, options: PatternOptions, indexed: true): SharedPattern<'move'> | SharedPattern<'anim'>;
export function g(bytes: Bytes, options: PatternOptions, indexed?: false): LegacyPattern<'move'> | LegacyPattern<'anim'>;
export function h<K extends PatternKind>(pattern: PatternBase<K>, actionId: number): PatternSequence<K>[] | null;
/** 公共动作资源的角色键。 */
export const i: -1;
export function j(sequence: PatternSequence<PatternKind>): boolean;
/** 查找动作序列，必要时恢复尾部占位序列。 */
export function k<K extends PatternKind>(pattern: PatternBase<K>, actionId: number): PatternSequence<K>[] | null;
export function l(): BattleData & { name: 'placeholder'; isPlaceholderProvider: true };
export function m(archives: readonly ArchiveInput[]): Map<CharacterId, LegacyPattern<'move'>>;
/** 由预加载资源创建对局数据查询接口。 */
export function n(assets?: (Partial<MatchAssets> & { store?: AssetStore }) | AssetStore | null): MatchData;
/** 按字节读取明文卡表的行和列。 */
export function o(bytes: Uint8Array): Uint8Array[][];
export function p(bytes: Uint8Array): CardTable;
export function q(archives: readonly ArchiveInput[]): CardTables;
/** 按角色位置和朝向把动作盒转换到世界坐标。 */
export function r(box: Box, x: number, y: number, direction: Direction): Box;
