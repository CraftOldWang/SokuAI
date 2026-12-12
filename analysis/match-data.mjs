import { loadMatchData } from './pressure/pressure-engine.mjs';

const loaded = new Map();
export async function dataFor(ids) {
  const key = [...new Set(ids)].sort().join(',');
  if (!loaded.has(key)) {
    if (loaded.size >= 2) loaded.delete(loaded.keys().next().value);
    loaded.set(key, await loadMatchData(ids));
  }
  return loaded.get(key);
}
