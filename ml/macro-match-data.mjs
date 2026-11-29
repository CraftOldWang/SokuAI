import { loadMatchData } from '../battle/engine.mjs';

let mirror, all, workerData;
export function loadMacroMatchData(charIdsOrAll = false) {
  if (charIdsOrAll === false) return mirror ??= loadMatchData(5, 5);
  if (charIdsOrAll === true) return all ??= loadMatchData(Array.from({length: 20}, (_, id) => id));
  const ids = [...new Set(charIdsOrAll)].sort((a, b) => a - b);
  return loadMatchData(ids);
}

// Workers load their roster before importing the macro runtime. Its fallback
// provider can use those assets instead of parsing Youmu and common data again.
export function useWorkerMacroMatchData(data) {
  workerData = data;
}

export function loadDefaultMacroMatchData() {
  return workerData ?? all ?? loadMacroMatchData(false);
}
