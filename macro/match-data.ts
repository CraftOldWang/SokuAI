import { loadMatchData } from '../battle/engine.ts';
import type { BattleData } from '../battle/types.ts';

// 链路 4 · 宏规划的对战数据入口。妖梦镜像与全角色数据分别缓存，自选名单先去重排序再加载。

let mirror: Promise<BattleData> | undefined,
  all: Promise<BattleData> | undefined,
  workerData: BattleData | undefined;
export function loadMacroMatchData(charIdsOrAll: boolean | Iterable<number> = false) {
  if (charIdsOrAll === false) return (mirror ??= loadMatchData(5, 5));
  if (charIdsOrAll === true)
    return (all ??= loadMatchData(Array.from({ length: 20 }, (_, id) => id)));
  const ids = [...new Set(charIdsOrAll)].sort((a, b) => a - b);
  return loadMatchData(ids);
}

// Workers load their roster before importing the macro runtime. Its fallback
// provider can use those assets instead of parsing Youmu and common data again.
export function useWorkerMacroMatchData(data: BattleData) {
  workerData = data;
}

// 默认优先使用 worker 已装载的数据，其次使用全角色缓存，最后才加载妖梦镜像。
export function loadDefaultMacroMatchData() {
  return workerData ?? all ?? loadMacroMatchData(false);
}
