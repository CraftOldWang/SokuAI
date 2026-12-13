/**
 * 【features/ 观测编码层】按模型指定的块顺序计算各类特征偏移。
 * 从契约读取规格并绑定写入函数，向推理和通信层提供尺寸与指纹。
 */

import {
  loadObservationContract,
  computeLayoutFingerprint,
  assertContractCompatible,
} from '../contracts/index.ts';
import type { FeatureBlock } from './types.ts';
import { selfCore, actions } from './blocks/self-core.ts';
import { oppCore } from './blocks/opp-core.ts';
import { cards } from './blocks/cards.ts';
import { myon } from './blocks/myon.ts';
import { macroContext } from './blocks/macro-context.ts';
import { projectiles } from './blocks/projectiles.ts';
import { combatState } from './blocks/combat-state.ts';
import { moveTiming } from './blocks/move-timing.ts';
import { projectileThreats } from './blocks/projectile-threats.ts';
import { hitAndFacingBlock } from './blocks/hit-and-facing.ts';

const contract = loadObservationContract();
const blocks = [
  selfCore,
  oppCore,
  actions,
  cards,
  projectiles,
  myon,
  macroContext,
  combatState,
  moveTiming,
  projectileThreats,
  hitAndFacingBlock,
];
export const featureRegistry: ReadonlyMap<string, FeatureBlock> = new Map(
  blocks.map((block) => [block.id, Object.freeze(block)]),
);
export const defaultBlockIds = Object.freeze([
  'self',
  'environment',
  'actions',
  'cards',
  'projectiles',
  'myon',
  'macro-context',
]);
// 只消融 cards 仍会保留 combat-state 中的牌数和对手费用信息。
export const track2CoreBlockIds = Object.freeze([
  ...defaultBlockIds,
  'combat-state',
  'move-timing',
]);
export const track2BlockIds = Object.freeze([...track2CoreBlockIds, 'projectile-threats']);
export const route2BlockIds = Object.freeze([...track2BlockIds, 'hit-and-facing']);
/** 按 ids 顺序累计三类偏移，拒绝重复块或未知块，可同时校验预期指纹。 */
export function createLayout(
  ids: readonly string[] = defaultBlockIds,
  expectedFingerprint?: string,
) {
  let denseDim = 0,
    tokenDim = 0,
    entityCapacity = 0;
  const seen = new Set<string>();
  const entries = ids.map((id) => {
    const block = featureRegistry.get(id),
      spec = contract.blocks[id];
    if (!block || !spec) throw Error('Unknown feature block ' + id);
    if (seen.has(id)) throw Error('Duplicate feature block ' + id);
    seen.add(id);
    const capacity = spec.kind === 'entities' ? spec.capacity : 0;
    const dense =
      spec.kind === 'entities'
        ? spec.dense.width * capacity
        : spec.kind === 'dense'
          ? spec.width
          : 0;
    const tokens =
      spec.kind === 'entities' ? spec.tokens.tokens.length * capacity : (spec.tokens?.length ?? 0);
    const entry = Object.freeze({
      block,
      dense,
      tokens,
      capacity,
      denseOffset: denseDim,
      tokenOffset: tokenDim,
      maskOffset: entityCapacity,
    });
    denseDim += dense;
    tokenDim += tokens;
    entityCapacity += capacity;
    return entry;
  });
  const fingerprint = computeLayoutFingerprint(contract, ids);
  if (expectedFingerprint !== undefined) assertContractCompatible(fingerprint, expectedFingerprint);
  return Object.freeze({
    entries: Object.freeze(entries),
    blockIds: Object.freeze([...ids]),
    denseDim,
    tokenDim,
    entityCapacity,
    fingerprint,
  });
}
/** 一份不可变的写入计划，包含每块在三组数组中的起点和总容量。 */
export type FeatureLayout = ReturnType<typeof createLayout>;
/** 比较布局指纹，防止维度相同但块顺序不同的模型误读输入。 */
export function assertLayoutCompatible(layout: FeatureLayout, received: string) {
  assertContractCompatible(layout.fingerprint, received);
}
