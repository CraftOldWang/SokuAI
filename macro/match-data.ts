/**
 * 【macro/ 宏动作层】为宏规划准备可复用的角色战斗数据。
 * 从仿真层加载所需角色，也可直接使用工作进程已加载的资源。
 */

import { loadMatchData } from '../battle/engine.ts';
import type { BattleData } from '../battle/types.ts';

// 链路 4 · 宏规划的对战数据入口。妖梦镜像与全角色数据分别缓存，自选名单先去重排序再加载。

let mirror: Promise<BattleData> | undefined,
  all: Promise<BattleData> | undefined,
  workerData: BattleData | undefined;
/** false 加载妖梦镜像，true 加载全角色，自定义名单先去重排序。 */
export function loadMacroMatchData(charIdsOrAll: boolean | Iterable<number> = false) {
  if (charIdsOrAll === false) return (mirror ??= loadMatchData(5, 5));
  if (charIdsOrAll === true)
    return (all ??= loadMatchData(Array.from({ length: 20 }, (_, id) => id)));
  const ids = [...new Set(charIdsOrAll)].sort((a, b) => a - b);
  return loadMatchData(ids);
}

// Workers load their roster before importing the macro runtime. Its fallback
// provider can use those assets instead of parsing Youmu and common data again.
/** 登记工作进程已备好的数据，供后续默认规划器复用。 */
export function useWorkerMacroMatchData(data: BattleData) {
  workerData = data;
}

// 默认优先使用 worker 已装载的数据，其次使用全角色缓存，最后才加载妖梦镜像。
/** 优先用工作进程数据，其次复用全角色缓存，最后加载妖梦镜像。 */
export function loadDefaultMacroMatchData() {
  return workerData ?? all ?? loadMacroMatchData(false);
}
