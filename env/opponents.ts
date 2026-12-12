/**
 * 【env/ 对局编排层】按场景配置选择对手实现。
 * 环境提交对手描述，工厂调用相应玩家模块返回统一逐帧接口。
 */

import { stat } from 'node:fs/promises';
import type { FrameAgent } from '../agents/frame-agent.ts';
import { createGodAgent, createYoumuAgent } from '../agents/lua/index.ts';
import { ScriptedFrameAgent, type SparringProfile } from '../agents/scripted/index.ts';
import {
  NeuralFrameAgent,
  loadMacroModel,
  type InferenceBackend,
  type NeuralOptions,
} from '../agents/neural/index.ts';
import type { YoumuDifficulty } from '../battle/types.ts';

/** 用 type 区分对手来源，每种来源携带对应的初始化参数。 */
export type OpponentSpec =
  | { type: 'dummy' | 'noop'; word?: number }
  | { type: 'lua'; scriptId?: string; difficulty?: YoumuDifficulty }
  | { type: 'scripted'; profile: SparringProfile }
  | { type: Extract<SparringProfile, string> }
  | { type: 'defense-sparring'; wakeupMix?: boolean; whiffPunish?: boolean }
  | ({ type: 'neural'; options?: NeuralOptions } & (
      { backend: InferenceBackend } | { modelPath: string | URL }
    ));
// Actor JSON is atomically replaced during self-play. Refresh only when the file changes.
const models = new Map<string, { version: string; backend: ReturnType<typeof loadMacroModel> }>();
async function cachedOpponent(path: string | URL) {
  const file = await stat(path, { bigint: true });
  const key = String(path);
  const version = [file.ino, file.mtimeNs, file.size].join('/');
  let entry = models.get(key);
  if (entry?.version !== version) {
    entry = { version, backend: loadMacroModel(path) };
    models.set(key, entry);
  }
  try {
    return (await entry.backend).fork();
  } catch (error) {
    if (models.get(key) === entry) models.delete(key);
    throw error;
  }
}

/** 按配置装配对手，席位与本局种子在玩家 reset 时注入。 */
export async function buildOpponent(spec: OpponentSpec): Promise<FrameAgent> {
  switch (spec.type) {
    case 'dummy':
    case 'noop':
      return {
        id: spec.type,
        reset() {},
        step: () => (spec.type === 'noop' ? 0 : (spec.word ?? 0)),
      };
    case 'lua':
      return spec.scriptId ? createGodAgent(spec.scriptId) : createYoumuAgent(spec.difficulty);
    case 'scripted':
      return new ScriptedFrameAgent(spec.profile);
    case 'neural':
      return new NeuralFrameAgent(
        'backend' in spec ? spec.backend : await cachedOpponent(spec.modelPath),
        spec.options,
      );
    case 'defense-sparring':
      return new ScriptedFrameAgent({ wakeupMix: spec.wakeupMix, whiffPunish: spec.whiffPunish });
    default:
      return new ScriptedFrameAgent(spec.type);
  }
}
