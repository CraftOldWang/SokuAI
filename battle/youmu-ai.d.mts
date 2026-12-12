import type { BattleData, BattleState, InputWord, Side, YoumuDifficulty, YoumuOptions } from '../types/soku.d.ts';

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

/** 按指定侧和难度加载本地妖梦 Lua 驱动。 */
export function loadYoumuDriver(data: BattleData, options: YoumuOptions & { side: Side }): Promise<LuaDriver>;
