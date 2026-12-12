import { readFile } from 'node:fs/promises';
import { verifyFingerprints, type ContractFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/index.ts';
import { JsMacroBackend, type MacroModel } from './backend.ts';

export type ModelSource = MacroModel & { fingerprints: ContractFingerprints };
export function decodeMacroModel(source: ModelSource) {
  if (source?.arch !== 'gru_macro' || !source.recipe || !source.weights)
    throw Error('Expected a gru_macro recipe');
  verifyFingerprints(source.fingerprints);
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
  return new JsMacroBackend(source, createLayout(blockIds, layoutFingerprint));
}
export async function loadMacroModel(path: string | URL) {
  return decodeMacroModel(JSON.parse(await readFile(path, 'utf8')));
}
