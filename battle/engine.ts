/**
 * 【battle/ 仿真防腐层】准备开局所需的角色资源和初始状态。
 * 场景层指定角色与种子，运行时使用装配好的数据推进对局。
 */

// 链路 1｜从角色动作、效果和卡表资源构建模拟器数据。startMatch 返回开战状态，advance 接收双方输入推进一帧。
import { readFile } from 'node:fs/promises';
import { registerMoveActions } from './queries/move-timing.ts';
import { advanceFrame as advance, replayStepper } from './core/advance-frame.mjs';
import {
  Ha as fighting,
  La as initialize,
  Na as copy,
  ub as characterKey,
  type BattleData,
  type CharacterId,
} from './core/game-rules.mjs';
import {
  g as parsePattern,
  indexSharedPattern,
  p as parseCardTable,
  d as decrypt,
  n as createData,
  type MatchAssets,
  type Pattern,
} from './core/move-data.mjs';

/** 控制资源加载时使用的兼容选项。 */
export interface AssetOptions {
  assetsRoot?: string;
  legacy?: boolean;
}

type MatchArgs =
  | [character1?: CharacterId, character2?: CharacterId, options?: AssetOptions]
  | [characters: readonly CharacterId[], options?: AssetOptions]
  | [
      characters: readonly CharacterId[],
      character2: CharacterId | undefined,
      options: AssetOptions,
    ];

export const battleRoot = new URL('.', import.meta.url);
export const assetsGameRoot = new URL(
  '../vendor/cleista-web/2026-11-16/archive/assets/game/',
  import.meta.url,
);

async function loadPatternFile<K extends 'move' | 'anim'>(
  baseUrl: URL,
  relativePath: string,
  expectedPayload: K,
  virtualPath: string,
  legacy?: boolean,
) {
  const bytes = await readFile(new URL(relativePath, baseUrl));
  const pattern = (legacy ? parsePattern : indexSharedPattern)(bytes, { path: virtualPath });
  if (pattern.payload !== expectedPayload) {
    throw new Error(`Expected ${expectedPayload} data in ${relativePath}, got ${pattern.payload}`);
  }
  return pattern as Pattern<K>;
}

async function loadCardTable(baseUrl: URL, relativePath: string) {
  const bytes = (await readFile(new URL(relativePath, baseUrl))).slice();
  decrypt(bytes, 139, 113, 149);
  return parseCardTable(bytes);
}

/** 读取所需角色资源并绑定查询接口，返回仿真可直接使用的数据。 */
export async function loadMatchData(...args: MatchArgs) {
  return attachMatchData(await loadMatchAssets(...args));
}

/** 按角色去重读取动作、特效和卡表，返回尚未绑定查询方法的资源。 */
export async function loadMatchAssets(...args: MatchArgs): Promise<MatchAssets> {
  const [character1 = 5, character2 = 5, options = {}] = args;
  const opts = typeof character2 === 'object' ? character2 : options;
  const ids =
    typeof character1 === 'number'
      ? [character1, typeof character2 === 'number' ? character2 : 5]
      : character1;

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

  const movePatterns: MatchAssets['movePatterns'] = new Map();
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

  const byCharacter: MatchAssets['cardTables']['byCharacter'] = new Map();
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

function* actionIds(pattern?: Pattern<'move'>) {
  if (!pattern) return;
  yield* pattern.byAction.keys();
  for (const clone of pattern.clones) yield clone.actionId;
}

function* moveActions(patterns: MatchAssets['movePatterns']) {
  const common = new Set(actionIds(patterns.get(-1)));
  for (const [character, pattern] of patterns) {
    if (character === -1) continue;
    const ids = new Set(common);
    for (const id of actionIds(pattern)) ids.add(id);
    yield [character, ids] as const;
  }
}

/** 注册可用动作，首次查询时才解码共享资源并构建时序索引。 */
export function attachMatchData(assets?: Parameters<typeof createData>[0]) {
  const data = createData(assets);
  if (assets && 'movePatterns' in assets && assets.movePatterns)
    registerMoveActions(data, moveActions(assets.movePatterns));
  return data;
}

/** 用给定角色、种子和场地建局并推进到战斗阶段。 */
export function startMatch(
  data: BattleData,
  character1 = 5,
  seed = 7,
  stageId = 14,
  character2 = 5,
) {
  const start = initialize({ character1, character2, seed, stageId }, data, {});
  // 开场阶段双方使用空输入；调用方取得的第一帧已进入 fighting。
  const tick = replayStepper(start, data);
  for (let i = 0; i < 900 && start.matchState !== fighting; i++) {
    tick(0, 0);
  }
  if (start.matchState !== fighting) throw new Error('Match did not reach the fighting phase');
  return start;
}

export { advance, copy };
export { d as decryptAsset } from './core/move-data.mjs';
export { replayStepper, cloneYoumuTrainingFrame } from './core/advance-frame.mjs';

export {
  Ma as initializeReplay,
  Bb as matchFinished,
  Pa as fingerprint,
} from './core/game-rules.mjs';
