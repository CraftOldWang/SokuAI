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
import { createLayout } from '../../features/index.ts';
import { JsMacroBackend, type MacroModel } from './backend.ts';

/** 磁盘模型还须携带动作和观测的指纹。 */
export type ModelSource = MacroModel & {
  fingerprints: ModelFingerprints;
  modelFingerprint?: string;
};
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
  return new JsMacroBackend(source, createLayout(blockIds, layoutFingerprint));
}
/** 读取 JSON 模型并执行与内存加载相同的兼容性检查。 */
export async function loadMacroModel(path: string | URL) {
  return decodeMacroModel(JSON.parse(await readFile(path, 'utf8')));
}
