/**
 * 【scenarios/ 场景层】定义快照记录、回放索引和分区排除信息。
 * 编解码器与来源核验器共用这些字段来定位并检查开局。
 */

import type { Side } from '../../battle/types.ts';

export const sourceTypes = ['human_replay', 'synthetic_drill', 'self_play'] as const;
/** 说明单条记录由真人回放、合成练习还是自对弈产生，整池审计状态由 provenance 表达。 */
export type SourceType = (typeof sourceTypes)[number];
/** 定位起始局面的席位、角色、回合和帧号，并记录练习类别与生成来源。 */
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
  /** 标注生成方式，训练池是否通过独立审计需另查 provenance。 */
  sourceType: SourceType;
}
/** 可直接写入池文件的记录，packed 存放压缩后的 Base64 内容。 */
export type SnapshotRow = SnapshotKey & { packed: string };
/** 兼容缺少来源字段的早期描述，加载时按类别补全。 */
export type LegacyKey = Omit<SnapshotKey, 'sourceType'> & { sourceType?: SourceType };
/** 旧格式压缩记录，允许描述中省略 sourceType。 */
export type LegacyRow = LegacyKey & { packed: string };
/** 清单中一场回放的身份、角色顺序、文件大小与验证结果。 */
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
/** 把基线样本关联到原始回放、对局组和对手。 */
export type Anchor = { replay: string; set: string | number; opponent: number };
/** 用固定摘要锁定回放内容，用编号和对局组检查归属。 */
export type Pin = { id: string; set: string | number; sha256: string };
/** 按对局组、回放编号和内容摘要三种线索排除重复来源。 */
export type Guard = { sets: Set<string>; ids: Set<string>; hashes: Set<string> };
/** 构造回放索引所需的原始清单、两类基线、固定摘要和回放根目录。 */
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
