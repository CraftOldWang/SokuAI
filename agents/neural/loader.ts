/**
 * 【agents/neural/ 神经策略层】在创建推理后端前核对模型和本地约定。
 * 读取模型配方，用 contracts 指纹和 features 布局检查输入。
 */

import { readFile } from 'node:fs/promises';
import {
  computeContractFingerprint,
  assertContractCompatible,
  actionFingerprint,
  assertLegacyObservationFingerprint,
  type ModelFingerprints,
} from '../../contracts/index.ts';
import { createLayout, type FeatureLayout } from '../../features/index.ts';
import { obsDelayFrames } from '../../features/obs-delay.ts';
import { JsMacroBackend, type MacroModel } from './backend.ts';

/** 磁盘模型携带动作指纹，早期导出文件也携带全局观测摘要。 */
export type ModelSource = MacroModel & {
  fingerprints: Pick<ModelFingerprints, 'actionsFingerprint'> &
    Partial<Pick<ModelFingerprints, 'observationFingerprint'>>;
  modelFingerprint?: string;
};
/** 按观测块核对专用词表，防止同尺寸的敌我嵌入互换或零号填充被污染。 */
function checkEmbeddings(source: ModelSource, layout: FeatureLayout) {
  let index = 0;
  function group(name: string, count: number, size: number, width: number) {
    const table = name + '.weight';
    const rows = source.weights[table];
    if (
      !rows ||
      rows.length !== size ||
      !Array.isArray(rows[0]) ||
      rows[0].length !== width ||
      rows[0].some((v) => v !== 0)
    )
      throw Error('Invalid embedding table ' + table);
    for (let i = 0; i < count; i++) {
      const spec = source.recipe.embeddings[index++];
      if (spec?.table !== table || spec.vocab) throw Error('Invalid embedding order ' + table);
    }
  }
  for (const { block, tokens } of layout.entries) {
    if (block.id === 'actions') {
      group('self_act_emb', 1, 1025, 24);
      group('opp_act_emb', 1, 1025, 24);
    } else if (block.id === 'cards') {
      group('self_card_emb', tokens / 2, 257, 8);
      group('opp_card_emb', tokens / 2, 257, 8);
    } else if (block.id === 'projectiles') {
      if (!source.recipe.omitProjectileOwnerEmb) group('owner_emb', tokens, 3, 8);
    } else if (block.id === 'move-timing') {
      group('action_category_emb', 2, 18, 8);
      group('character_action_emb', 2, 40961, 8);
    }
  }
  if (index !== source.recipe.embeddings.length) throw Error('Unknown token block');
}
/** 检查指纹、记忆规则和布局后构造可直接推理的后端。 */
export function decodeMacroModel(source: ModelSource) {
  if (source?.arch !== 'gru_macro' || !source.recipe || !source.weights)
    throw Error('Expected a gru_macro recipe');
  if (source.schemaVersion !== undefined && ![1, 2].includes(source.schemaVersion))
    throw Error('Unsupported model schema');
  const {
    blockIds,
    omitProjectileOwnerEmb,
    basicHoldCadence,
    holdCadence,
    layoutFingerprint,
    macroMode,
    charId,
    recurrentSemantics: s,
    embeddings,
  } = source.recipe;
  if (
    !Array.isArray(blockIds) ||
    !blockIds.length ||
    (omitProjectileOwnerEmb !== undefined &&
      (omitProjectileOwnerEmb !== true ||
        source.schemaVersion !== 2 ||
        !blockIds.includes('projectiles') ||
        'owner_emb.weight' in source.weights)) ||
    typeof layoutFingerprint !== 'string' ||
    !Array.isArray(embeddings) ||
    !['generic', 'youmu'].includes(macroMode) ||
    typeof s?.resetOnRound !== 'boolean' ||
    typeof s.observeForcedSpan !== 'boolean'
  )
    throw Error('Invalid macro recipe');
  if (
    basicHoldCadence !== undefined &&
    (!Number.isSafeInteger(basicHoldCadence) || basicHoldCadence < 1)
  )
    throw Error('Invalid basicHoldCadence');
  if (
    holdCadence !== undefined &&
    holdCadence !== 4 &&
    (macroMode !== 'generic' || holdCadence !== 1)
  )
    throw Error('Invalid holdCadence');
  const delay = obsDelayFrames(source.obsDelayFrames ?? source.recipe.obsDelayFrames);
  if (source.recipe.obsDelayFrames !== undefined && source.recipe.obsDelayFrames !== delay)
    throw Error('Conflicting obsDelayFrames');
  const layout = createLayout(blockIds, layoutFingerprint);
  const { actionsFingerprint, observationFingerprint } = source.fingerprints ?? {};
  if (typeof actionsFingerprint !== 'string') throw Error('Missing contract fingerprint');
  assertContractCompatible(actionFingerprint(), actionsFingerprint);
  if (source.schemaVersion !== 2) {
    if (typeof observationFingerprint !== 'string') throw Error('Missing contract fingerprint');
    assertLegacyObservationFingerprint(observationFingerprint);
  } else if (
    observationFingerprint !== undefined &&
    (typeof observationFingerprint !== 'string' || !/^[a-f0-9]{64}$/.test(observationFingerprint))
  ) {
    throw Error('Invalid saved observation fingerprint');
  }
  if (source.modelFingerprint !== undefined) {
    // Older exports included their registry digest in this checksum.
    assertContractCompatible(
      computeContractFingerprint({
        arch: source.arch,
        hiddenDim: source.hiddenDim,
        ...(delay ? { obsDelayFrames: delay } : {}),
        ...(omitProjectileOwnerEmb ? { omitProjectileOwnerEmb } : {}),
        macroMode,
        ...(charId !== undefined ? { charId } : {}),
        ...(holdCadence !== undefined && holdCadence !== 4 ? { holdCadence } : {}),
        ...(basicHoldCadence && basicHoldCadence !== 1 ? { basicHoldCadence } : {}),
        layoutFingerprint,
        actionsFingerprint,
        ...(observationFingerprint === undefined ? {} : { observationFingerprint }),
      }),
      source.modelFingerprint,
    );
  }
  if (
    macroMode === 'generic'
      ? charId === undefined || !Number.isInteger(charId) || charId < 0 || charId >= 20
      : charId !== undefined && charId !== 5
  )
    throw Error('Invalid recipe charId');
  if ('charId' in source && source.charId !== (charId ?? 5))
    throw Error('Conflicting recipe charId');
  if (source.schemaVersion === 2) checkEmbeddings(source, layout);
  return new JsMacroBackend(source, layout);
}
/** 读取 JSON 模型并执行与内存加载相同的兼容性检查。 */
export async function loadMacroModel(path: string | URL) {
  return decodeMacroModel(JSON.parse(await readFile(path, 'utf8')));
}
