import type { CharacterId, HeadlessEnv } from '../types/soku.d.ts';

/** 创建独立的无画面环境。先调用 reset，再使用逐帧输入和历史观测。 */
export function createHeadlessEnv(options?: {
  /** 保留的过去帧数，默认为 120。 */
  historyFrames?: number;
  character1?: CharacterId;
  character2?: CharacterId;
}): Promise<HeadlessEnv>;
