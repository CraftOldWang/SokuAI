/**
 * 【macro/ 宏动作层】统一暴露两套按帧执行宏动作的实现。
 * 控制器按角色模式选用通用或妖梦执行器，共用执行状态接口。
 */

export type { MacroExecutor, MacroState } from '../../contracts/index.ts';
export { createGenericMacroExecutor } from './generic.ts';
export { createYoumuMacroExecutor } from './youmu.ts';
