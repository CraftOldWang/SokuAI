/**
 * 【agents/ 逐帧玩家层】对局环境从这里选择玩家实现。
 * 统一导出逐帧接口、随机采样和三类控制器。
 */

export * from './frame-agent.ts';
export * from './random.ts';
export * from './neural/index.ts';
export * from './lua/index.ts';
export * from './scripted/index.ts';
