import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const paths = new Map<string, string>();
const root = mkdtempSync(join(tmpdir(), 'actor16-'));
// A suite may register more tests after top-level await. Keep cached paths for the process.
process.once('exit', () => rmSync(root, { recursive: true, force: true }));

/** Convert frozen test inputs only. Production loaders require native delay heads. */
export function migratedActor(input: string) {
  const cached = paths.get(input);
  if (cached) return cached;
  const output = join(root, paths.size + '.json');
  execFileSync('python', ['tools/migrate-actor-delay16.py', input, '--out', output]);
  paths.set(input, output);
  return output;
}
