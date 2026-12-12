/**
 * 【scenarios/ 场景层】将快照描述与可恢复的战局一起压缩保存。
 * 快照池取样时解压并核对记录，向环境返回状态和来源信息。
 */

import { deflateRawSync, inflateRawSync } from 'node:zlib';
import { serialize, deserialize } from 'node:v8';
import { isDeepStrictEqual } from 'node:util';
import { serializeBattleState, deserializeBattleState } from '../../battle/state.ts';
import type { BattleState } from '../../battle/types.ts';
import type { LegacyKey, SnapshotRow, SnapshotKey } from './types.ts';
import { snapshotSource } from './provenance.ts';
import { validateStart, validateDescriptor } from './validation.ts';

/** 封装版本化战局和描述并压缩为 Base64，新记录必须显式提供 sourceType。 */
export function packSnapshot(key: SnapshotKey, state: BattleState): SnapshotRow {
  validateDescriptor(key);
  if (!key.sourceType) throw Error('Missing snapshot sourceType');
  snapshotSource(key);
  const bytes = serialize({ key, snapshot: serializeBattleState(state) });
  return { ...key, packed: deflateRawSync(bytes).toString('base64') };
}
// Some older analysis readers decode {key,state} with v8 directly.
/** 为旧读取器直接序列化描述与原始战局，沿用旧版封装结构。 */
export function packLegacy(key: LegacyKey, state: BattleState) {
  return { ...key, packed: deflateRawSync(serialize({ key, state })).toString('base64') };
}
/** 接收压缩字节，兼容两种封装，核对内外描述、帧号、回合、双方角色和起手动作。 */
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
/** 将行内 Base64 还原为字节后执行完整校验，可指定预期训练角色。 */
export function unpackSnapshot({ packed, ...key }: SnapshotRow, targetChar?: number) {
  return restoreSnapshot(Buffer.from(packed, 'base64'), key, targetChar);
}
export { packSnapshot as pack };
