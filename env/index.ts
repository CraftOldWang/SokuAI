/**
 * 【env/ 对局编排层】汇集对局、训练和采样的公开入口。
 * 上层可选择整场运行、逐帧交互或通过工作进程按宏决策采样。
 */

export * from './match.ts';
export * from './episode.ts';
export * from './macro-env.ts';
export * from './opponents.ts';
export * from './reset/index.ts';
export * from './workers/protocol.ts';
export * from './workers/worker.ts';
export * from './workers/pool.ts';
export * from './workers/local-rollout.ts';
