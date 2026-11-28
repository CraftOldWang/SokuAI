import { readdir, readFile } from 'node:fs/promises';
import { j as createTh123Ai } from './lua-runtime.mjs';
import { battleRoot } from './engine.mjs';

export async function loadYoumuDriver(data, { seed, difficulty, side, scripts = new URL('youmu/', battleRoot) }) {
  const manifest = JSON.parse(await readFile(new URL('manifest.json', scripts), 'utf8'));
  const names = (await readdir(scripts, { withFileTypes: true }))
    .filter((file) => file.isFile() && /\.(ai|lua)$/.test(file.name))
    .map((file) => file.name);
  const files = Object.fromEntries(await Promise.all(names.map(async (name) =>
    [name, await readFile(new URL(encodeURIComponent(name), scripts), 'utf8')],
  )));
  return createTh123Ai({ ...manifest, files }, { data, side, seed, difficulty });
}
