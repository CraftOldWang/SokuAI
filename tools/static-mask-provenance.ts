import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';

const files = [
  'macro/planner/static/cards.ts',
  'macro/planner/static/facts.ts',
  'macro/planner/static/generic.ts',
  'macro/planner/static/input.ts',
  'macro/planner/static/move-table.ts',
  'macro/planner/static/timeline.ts',
  'macro/planner/generic.ts',
  'macro/mechanics/generic.ts',
  'macro/executor/generic.ts',
  'agents/neural/policy.ts',
  'env/opponents.ts',
  'ml/train/worker_cli.ts',
  'tools/static-mask-spy.ts',
  'tools/route2-static-mask-validation.ts',
];

export async function staticMaskSourceSha256() {
  return Object.fromEntries(
    await Promise.all(
      files.map(async (file) => [
        file,
        createHash('sha256')
          .update(await readFile(new URL('../' + file, import.meta.url)))
          .digest('hex'),
      ]),
    ),
  );
}
