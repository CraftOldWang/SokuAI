/**
 * 【agents/lua/ 脚本玩家层】把脚本虚拟机接到逐帧玩家接口。
 * 脚本工厂按局创建驱动，对局循环只需传入当前帧。
 */

import { isFighting } from '../../battle/queries/index.ts';
import type {
  BattleData,
  BattleState,
  InputWord,
  Side,
  YoumuDifficulty,
} from '../../battle/types.ts';
import type { AgentContext, FrameAgent, FrameView } from '../frame-agent.ts';
import { j } from '../../battle/lua-runtime.mjs';

/** 脚本实例的按键入口和诊断信息，错误与执行耗时按实例记录。 */
export interface LuaDriver {
  /** 让脚本观察当前战局，产出本方这一帧的输入。 */
  word(state: BattleState): InputWord;
  errors: string[];
  readonly errorCount: number;
  readonly printCount: number;
  timing: { observeMs: number; scriptMs: number; calls: number };
  readonly log: string[];
  readonly superReaction: boolean;
  /** 查看脚本中的简单变量，无法读取时返回 undefined。 */
  peek(name: string): string | number | boolean | undefined;
  /** 取出脚本执行轨迹，用文件和行号定位按键来源。 */
  takeTrace(): readonly { chunk: string; line: number; key: number }[];
}

/** 按席位配置脚本的反应延迟、每帧预算和调试记录。 */
export interface LuaDriverOptions {
  side: Side;
  seed?: number;
  difficulty?: YoumuDifficulty;
  trace?: boolean;
  inputLag?: number;
  budgetPerFrame?: number;
  timePerFrameMs?: number;
  maxLog?: number;
  globals?: Record<string, unknown>;
  legacy?: boolean;
  superReaction?: 'on' | 'stage' | 'off';
  perceptionDelay?: number;
  lapseFrames?: number;
  lapseChance?: number;
  recoveryDelayMin?: number;
  recoveryDelayMax?: number;
  recoveryMissChance?: number;
}

/** 入口文件名与脚本内容表一起交给虚拟机。 */
export type ScriptBundle = { entry: string; files: Record<string, string>; format: string };
/** 用脚本包和本局的战斗数据实例化驱动。 */
export const createDriver: (
  scripts: ScriptBundle,
  options: LuaDriverOptions & { data: BattleData },
) => LuaDriver = j;

// File loading is asynchronous. A fresh Lua VM is created synchronously at reset.
/** 把按局创建的 Lua 驱动包装成可直接参赛的玩家。 */
export class LuaFrameAgent implements FrameAgent {
  readonly id: string;
  readonly #factory: (context: AgentContext) => LuaDriver;
  #driver?: LuaDriver;
  /** 保存玩家标识和工厂，等环境分配席位后再启动脚本。 */
  constructor(id: string, factory: (context: AgentContext) => LuaDriver) {
    this.id = id;
    this.#factory = factory;
  }
  /** 用本局数据重建驱动，隔离脚本全局状态。 */
  reset(context: AgentContext) {
    this.#driver = this.#factory(context);
  }
  /** 把完整状态交给已初始化的驱动，返回脚本按键。 */
  step({ state }: FrameView) {
    if (!isFighting(state)) return 0;
    if (!this.#driver) throw Error('Lua agent needs reset');
    const word = this.#driver.word(state);
    if (this.#driver.errors?.length) throw Error(this.#driver.errors.at(-1));
    return word;
  }
}
