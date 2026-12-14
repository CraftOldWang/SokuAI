/**
 * 【env/ 对局编排层】按场景配置选择对手实现。
 * 环境提交对手描述，工厂调用相应玩家模块返回统一逐帧接口。
 */

import { readFile, stat } from 'node:fs/promises';
import type { FrameAgent } from '../agents/frame-agent.ts';
import { isLegacyMacro } from '../agents/neural/checkpoint.ts';
import {
  createAgent,
  decodeModel,
  makeRng,
  type OpponentPlannerMode,
} from '../agents/neural/policy.ts';
import { createGodAgent, createYoumuAgent } from '../agents/lua/index.ts';
import { ScriptedFrameAgent, type SparringProfile } from '../agents/scripted/index.ts';
import {
  NeuralFrameAgent,
  decodeMacroModel,
  type InferenceBackend,
  type NeuralOptions,
} from '../agents/neural/index.ts';
import type { YoumuDifficulty } from '../battle/types.ts';

interface FrozenOpponentOptions extends NeuralOptions {
  opponentPlannerMode?: OpponentPlannerMode;
}

/** 用 type 区分对手来源，每种来源携带对应的初始化参数。 */
export type OpponentSpec =
  | { type: 'dummy' | 'noop'; word?: number }
  | { type: 'lua'; scriptId?: string; difficulty?: YoumuDifficulty }
  | { type: 'scripted'; profile: SparringProfile }
  | { type: Extract<SparringProfile, string> }
  | { type: 'defense-sparring'; wakeupMix?: boolean; whiffPunish?: boolean }
  | ({
      type: 'neural';
      options?: FrozenOpponentOptions;
      opponentTemperature?: number;
      opponentPlannerMode?: OpponentPlannerMode;
      youmuPlannerMode?: NeuralOptions['youmuPlannerMode'];
    } & ({ backend: InferenceBackend } | { modelPath: string | URL }));
/** 新配方按指纹校验，旧版冻结对手沿用原有特征和动作解码器。 */
async function loadActor(path: string | URL) {
  const source = JSON.parse(await readFile(path, 'utf8'));
  if (!isLegacyMacro(source)) return decodeMacroModel(source);
  if (
    !['generic-macro-v3', 'youmu-allchar-macro-v4', 'youmu-allchar-macro-v5'].includes(
      source.macroSchema,
    )
  )
    throw Error('Unsupported frozen macro schema');
  const policy = await decodeModel(source);
  return { policy, charId: Number(policy.charId) };
}

const models = new Map<string, { version: string; backend: ReturnType<typeof loadActor> }>();
/** 文件替换时刷新权重，每局独立创建控制器、随机源和循环记忆。 */
export async function buildFrozenOpponent(path: string | URL, options?: FrozenOpponentOptions) {
  const file = await stat(path, { bigint: true });
  const key = String(path);
  const version = [file.ino, file.mtimeNs, file.size].join('/');
  let entry = models.get(key);
  if (entry?.version !== version) {
    entry = { version, backend: loadActor(path) };
    models.set(key, entry);
  }
  try {
    const actor = await entry.backend;
    if ('fork' in actor)
      return {
        opponent: new NeuralFrameAgent(actor.fork(), options),
        charId: actor.options.charId ?? 5,
      };
    const { policy, charId } = actor;
    let player: ReturnType<typeof createAgent> | undefined;
    const opponent: FrameAgent = {
      id: options?.id ?? 'neural',
      /** 用模型绑定的角色和本局种子重新初始化旧版策略。 */
      reset(context) {
        if (context.charId !== charId) throw Error('Frozen opponent character mismatch');
        player = createAgent(policy, {
          ...context,
          profiler: options?.profiler,
          rng: options?.rng ?? makeRng(context.seed),
          temp: options?.temperature ?? 0,
          delayTemp: options?.delayTemperature ?? options?.temperature ?? 0,
          lazyMask: policy.macroMode === 'generic' && policy.skipForcedObservation,
          opponentPlannerMode: options?.opponentPlannerMode,
          youmuPlannerMode: options?.youmuPlannerMode,
          onMacroOutcome: options?.onOutcome
            ? (_side, state, result) => options.onOutcome?.(state, result)
            : undefined,
        });
      },
      /** 旧版策略直接消费当前帧的完整状态。 */
      step(view) {
        if (!player) throw Error('Frozen opponent needs reset');
        return player.word(view.state);
      },
    };
    return { opponent, charId };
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
    case 'neural': {
      const temperature = spec.opponentTemperature ?? spec.options?.temperature;
      if (temperature !== undefined && (!Number.isFinite(temperature) || temperature < 0))
        throw Error('Invalid opponent temperature');
      const options = {
        ...spec.options,
        temperature,
        opponentPlannerMode: spec.opponentPlannerMode ?? spec.options?.opponentPlannerMode,
        youmuPlannerMode: spec.youmuPlannerMode ?? spec.options?.youmuPlannerMode,
      };
      return 'backend' in spec
        ? new NeuralFrameAgent(spec.backend, options)
        : (await buildFrozenOpponent(spec.modelPath, options)).opponent;
    }
    case 'defense-sparring':
      return new ScriptedFrameAgent({ wakeupMix: spec.wakeupMix, whiffPunish: spec.whiffPunish });
    default:
      return new ScriptedFrameAgent(spec.type);
  }
}
