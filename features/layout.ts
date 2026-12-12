import {
  loadObservationContract,
  computeContractFingerprint,
  assertContractCompatible,
} from '../contracts/index.ts';
import type { FeatureBlock } from './types.ts';
import { selfCore, actions } from './blocks/self-core.ts';
import { oppCore } from './blocks/opp-core.ts';
import { cards } from './blocks/cards.ts';
import { myon } from './blocks/myon.ts';
import { macroContext } from './blocks/macro-context.ts';
import { projectiles } from './blocks/projectiles.ts';

const contract = loadObservationContract();
const blocks = [selfCore, oppCore, actions, cards, projectiles, myon, macroContext];
export const featureRegistry: ReadonlyMap<string, FeatureBlock> = new Map(
  blocks.map((block) => [block.id, Object.freeze(block)]),
);
export const defaultBlockIds = Object.freeze([...featureRegistry.keys()]);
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
  const fingerprint = computeContractFingerprint({
    schemaVersion: contract.schemaVersion,
    layout: contract.layout,
    blocks: ids.map((id) => ({ id, spec: contract.blocks[id] })),
  });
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
export type FeatureLayout = ReturnType<typeof createLayout>;
export function assertLayoutCompatible(layout: FeatureLayout, received: string) {
  assertContractCompatible(layout.fingerprint, received);
}
