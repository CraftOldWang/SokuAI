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

export interface LuaDriver {
  word(state: BattleState): InputWord;
  errors: string[];
  readonly errorCount: number;
  readonly printCount: number;
  timing: { observeMs: number; scriptMs: number; calls: number };
  readonly log: string[];
  readonly superReaction: boolean;
  peek(name: string): string | number | boolean | undefined;
  takeTrace(): readonly { chunk: string; line: number; key: number }[];
}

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

export type ScriptBundle = { entry: string; files: Record<string, string>; format: string };
export const createDriver: (
  scripts: ScriptBundle,
  options: LuaDriverOptions & { data: BattleData },
) => LuaDriver = j;

// File loading is asynchronous. A fresh Lua VM is created synchronously at reset.
export class LuaFrameAgent implements FrameAgent {
  readonly id: string;
  readonly #factory: (context: AgentContext) => LuaDriver;
  #driver?: LuaDriver;
  constructor(id: string, factory: (context: AgentContext) => LuaDriver) {
    this.id = id;
    this.#factory = factory;
  }
  reset(context: AgentContext) {
    this.#driver = this.#factory(context);
  }
  step({ state }: FrameView) {
    if (!isFighting(state)) return 0;
    if (!this.#driver) throw Error('Lua agent needs reset');
    const word = this.#driver.word(state);
    if (this.#driver.errors?.length) throw Error(this.#driver.errors.at(-1));
    return word;
  }
}
