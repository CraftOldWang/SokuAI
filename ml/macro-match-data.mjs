import { loadMatchData } from '../battle/engine.mjs';

let mirror, all;
export function loadMacroMatchData(allCharacters = false) {
  if (allCharacters) all ??= loadMatchData(Array.from({length: 20}, (_, id) => id));
  return all ?? (mirror ??= loadMatchData(5, 5));
}
