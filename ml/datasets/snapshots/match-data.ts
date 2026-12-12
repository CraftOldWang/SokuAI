import { loadMatchData } from '../../analyzers/replay.ts';

const loaded = new Map<string, Awaited<ReturnType<typeof loadMatchData>>>();
export async function dataFor(ids: number[]) {
  const key = [...new Set(ids)].sort().join(',');
  if (!loaded.has(key)) {
    if (loaded.size >= 2) loaded.delete(loaded.keys().next().value!);
    loaded.set(key, await loadMatchData(ids));
  }
  return loaded.get(key)!;
}
