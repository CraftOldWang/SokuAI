// 链路 1｜从角色动作、效果和卡表资源构建模拟器数据。startMatch 返回开战状态，advance 接收双方输入推进一帧。
import { readFile } from 'node:fs/promises';
import { advanceFrame as advance } from './advance-frame.mjs';
import { Ha as fighting, La as initialize, Na as copy, ub as characterKey } from './game-rules.mjs';
import {
  g as parsePattern,
  indexSharedPattern,
  p as parseCardTable,
  d as decrypt,
  n as createData,
} from './move-data.mjs';

export const battleRoot = new URL('.', import.meta.url);
export const assetsGameRoot = new URL(
  '../vendor/cleista-web/2026-11-16/archive/assets/game/',
  import.meta.url,
);

async function loadPatternFile(baseUrl, relativePath, expectedPayload, virtualPath, legacy) {
  const bytes = await readFile(new URL(relativePath, baseUrl));
  const pattern = (legacy ? parsePattern : indexSharedPattern)(bytes, { path: virtualPath });
  if (pattern.payload !== expectedPayload) {
    throw new Error(`Expected ${expectedPayload} data in ${relativePath}, got ${pattern.payload}`);
  }
  return pattern;
}

async function loadCardTable(baseUrl, relativePath) {
  const bytes = (await readFile(new URL(relativePath, baseUrl))).slice();
  decrypt(bytes, 139, 113, 149);
  return parseCardTable(bytes);
}

export async function loadMatchData(character1 = 5, character2 = 5, options = {}) {
  return attachMatchData(await loadMatchAssets(character1, character2, options));
}

export async function loadMatchAssets(character1 = 5, character2 = 5, options = {}) {
  let ids;
  let opts = options;
  if (Array.isArray(character1)) {
    ids = character1;
    opts = typeof character2 === 'object' && character2 !== null ? character2 : options;
  } else {
    ids = [character1, character2];
  }

  const uniqueIds = [...new Set(ids)];
  for (const id of uniqueIds) {
    if (!Number.isInteger(id) || !characterKey(id)) {
      throw new RangeError(`Unknown character id: ${id}`);
    }
  }

  const baseUrl = opts.assetsRoot
    ? new URL(
        opts.assetsRoot.endsWith('/') ? opts.assetsRoot : `${opts.assetsRoot}/`,
        import.meta.url,
      )
    : assetsGameRoot;

  const movePatterns = new Map();
  movePatterns.set(
    -1,
    await loadPatternFile(
      baseUrl,
      'character/common/common.pat',
      'move',
      'data/character/common/common.pat',
      opts.legacy,
    ),
  );
  for (const id of uniqueIds) {
    const key = characterKey(id);
    movePatterns.set(
      id,
      await loadPatternFile(
        baseUrl,
        `character/${key}/${key}.pat`,
        'move',
        `data/character/${key}/${key}.pat`,
        opts.legacy,
      ),
    );
  }

  const [effectPattern, weatherPattern, commonCards] = await Promise.all([
    loadPatternFile(baseUrl, 'effect/effect.pat', 'anim', 'data/effect/effect.pat', opts.legacy),
    loadPatternFile(
      baseUrl,
      'weather/effect/effect.pat',
      'anim',
      'data/weather/effect/effect.pat',
      opts.legacy,
    ),
    loadCardTable(baseUrl, 'csv/common/spellcard.cv1'),
  ]);

  const byCharacter = new Map();
  for (const id of uniqueIds) {
    const key = characterKey(id);
    byCharacter.set(id, await loadCardTable(baseUrl, `csv/${key}/spellcard.cv1`));
  }

  return {
    movePatterns,
    effectPattern,
    weatherPattern,
    cardTables: { common: commonCards, byCharacter },
  };
}

export const attachMatchData = createData;

export function startMatch(data, character1 = 5, seed = 7, stageId = 14, character2 = 5) {
  let start = initialize({ character1, character2, seed, stageId }, data, {});
  // 开场阶段双方使用空输入；调用方取得的第一帧已进入 fighting。
  for (let i = 0; i < 900 && start.matchState !== fighting; i++) {
    start = advance(start, 0, 0, data, {});
  }
  if (start.matchState !== fighting) throw new Error('Match did not reach the fighting phase');
  return start;
}

export { advance, copy };
