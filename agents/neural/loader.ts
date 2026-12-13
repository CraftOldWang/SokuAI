/**
 * 【agents/neural/ 神经策略层】在创建推理后端前核对模型和本地约定。
 * 读取模型配方，用 contracts 指纹和 features 布局检查输入。
 */

import { readFile } from 'node:fs/promises';
import {
  computeContractFingerprint,
  assertContractCompatible,
  type ModelFingerprints,
} from '../../contracts/index.ts';
import { verifyModelContracts } from './checkpoint.ts';
import { createLayout, type FeatureLayout } from '../../features/index.ts';
import { JsMacroBackend, type MacroModel } from './backend.ts';

/** 磁盘模型还须携带动作和观测的指纹。 */
export type ModelSource = MacroModel & {
  fingerprints: ModelFingerprints;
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
    } else if (block.id === 'projectiles') group('owner_emb', tokens, 3, 8);
  }
  if (index !== layout.tokenDim) throw Error('Unknown token block');
}
/** 检查指纹、记忆规则和布局后构造可直接推理的后端。 */
export function decodeMacroModel(source: ModelSource) {
  if (source?.arch !== 'gru_macro' || !source.recipe || !source.weights)
    throw Error('Expected a gru_macro recipe');
  verifyModelContracts(source.fingerprints);
  const {
    blockIds,
    layoutFingerprint,
    macroMode,
    recurrentSemantics: s,
    embeddings,
  } = source.recipe;
  if (
    !Array.isArray(blockIds) ||
    !blockIds.length ||
    typeof layoutFingerprint !== 'string' ||
    !Array.isArray(embeddings) ||
    !['generic', 'youmu'].includes(macroMode) ||
    typeof s?.resetOnRound !== 'boolean' ||
    typeof s.observeForcedSpan !== 'boolean'
  )
    throw Error('Invalid macro recipe');
  if (source.modelFingerprint !== undefined) {
    const { actionsFingerprint, observationFingerprint } = source.fingerprints;
    assertContractCompatible(
      computeContractFingerprint({
        arch: source.arch,
        hiddenDim: source.hiddenDim,
        macroMode,
        layoutFingerprint,
        actionsFingerprint,
        observationFingerprint,
      }),
      source.modelFingerprint,
    );
  }
  const layout = createLayout(blockIds, layoutFingerprint);
  if (source.schemaVersion === 2) checkEmbeddings(source, layout);
  else if (source.schemaVersion !== undefined && source.schemaVersion !== 1)
    throw Error('Unsupported model schema');
  return new JsMacroBackend(source, layout);
}
/** 读取 JSON 模型并执行与内存加载相同的兼容性检查。 */
export async function loadMacroModel(path: string | URL) {
  return decodeMacroModel(JSON.parse(await readFile(path, 'utf8')));
}
