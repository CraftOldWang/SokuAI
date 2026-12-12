/**
 * 【battle/ 仿真防腐层】负责完整战局的深复制和快照往返。
 * 运行时用结构化序列化保存状态，供分支、回放和跨线程恢复。
 */

import { deserialize, serialize } from 'node:v8';
import type { BattleState } from '../types/soku.d.ts';

// Same structured-clone format as the replay snapshot pools. The prefix versions
// the battle schema. Base64 makes a snapshot portable through JSON and workers.
const prefix = 'th123:v1:';
/** 带版本前缀的 Base64 字符串，可放入 JSON 传递。 */
export type BattleSnapshot = string;

/** 深复制可变战局，使两个分支能独立推进。 */
export function cloneBattleState(state: BattleState): BattleState {
  return structuredClone(state);
}

/** 保留类型化数组和随机数状态，把二进制结果编码成文本。 */
export function serializeBattleState(state: BattleState): BattleSnapshot {
  return prefix + serialize(state).toString('base64');
}

/** Restore an engine snapshot, including the entire MT array, index and draw count. */
/** 检查版本和状态结构，恢复随机数数组、当前位置与抽取次数。 */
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
