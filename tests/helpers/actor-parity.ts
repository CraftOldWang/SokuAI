/** 对照 Python 的逐步推理结果，检查掩码内最优动作及全量分数误差。 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadMacroModel } from '../../agents/neural/loader.ts';
import { sampleMasked } from '../../agents/random.ts';
import { allocateObservation } from '../../features/index.ts';

interface Row {
  dense: number[];
  tokens: number[];
  macro: number[];
  delay: number[];
  allowed: boolean[];
  bits: number;
  action: number;
  bucket: number;
  reset: boolean;
}

export async function compareActor(folder: string) {
  const actor = await loadMacroModel(join(folder, 'actor.json'));
  const rows: Row[] = JSON.parse(readFileSync(join(folder, 'reference.json'), 'utf8'));
  const { layout, semantics } = actor.options;
  const input = allocateObservation(layout!);
  let maxMacro = 0,
    maxDelay = 0,
    disagreements = 0;
  const greedy = (scores: ArrayLike<number>, allowed: (id: number) => boolean) =>
    sampleMasked(scores, allowed, 0, Math.random);
  for (const row of rows) {
    if (row.reset) actor.reset(semantics!);
    input.dense.set(row.dense.slice(0, input.dense.length));
    input.validityMask.set(row.dense.slice(input.dense.length));
    input.tokens.set(row.tokens);
    const { macroLogits, delayLogits } = actor.infer(input);
    const macro = greedy(macroLogits, (i) => row.allowed[i]);
    const delay = typeof delayLogits === 'function' ? delayLogits(row.action) : delayLogits;
    const bucket = greedy(delay, (i) => !!(row.bits & (1 << i)));
    if (macro !== row.action || bucket !== row.bucket) disagreements++;
    for (const [i, score] of row.macro.entries())
      maxMacro = Math.max(maxMacro, Math.abs(macroLogits[i] - score));
    for (const [i, score] of row.delay.entries())
      maxDelay = Math.max(maxDelay, Math.abs(delay[i] - score));
  }
  return { rows: rows.length, maxMacro, maxDelay, disagreements };
}

if (import.meta.main) console.log(JSON.stringify(await compareActor(process.argv[2])));
