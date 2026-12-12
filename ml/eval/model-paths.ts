import { existsSync } from 'node:fs';
import { basename, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '../..');

// Frozen plans still carry the original checkpoint directory. Keep generated
// checkpoints available to training and evaluation runs in output/ml-models.
export function inferenceModelPath(name: string) {
  const filename = basename(name, '.json') + '.json';
  for (const dir of ['models', '.archive/models']) {
    const path = dir + '/' + filename;
    if (existsSync(resolve(root, path))) return path;
  }
  return 'output/ml-models/' + filename;
}
