import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { resolve, dirname, relative, sep } from 'node:path';
export function checkImports(folder: string, allowed: string[]) {
  const root = resolve(import.meta.dirname, '../..'),
    dir = resolve(root, folder);
  const graph = new Map<string, string[]>();
  for (const name of readdirSync(dir, { recursive: true, encoding: 'utf8' })) {
    if (!name.endsWith('.ts')) continue;
    const path = resolve(dir, name),
      source = readFileSync(path, 'utf8'),
      edges: string[] = [];
    assert.doesNotMatch(source, /game-rules\.mjs/);
    for (const [, spec] of source.matchAll(/(?:from\s*|import\s*\(?\s*)['"]([^'"]+)['"]/g)) {
      if (spec.startsWith('node:')) continue;
      assert.ok(spec.startsWith('.'), name + ' imports external package ' + spec);
      assert.ok(
        spec.endsWith('.ts') || spec.endsWith('.mjs'),
        name + ' lacks explicit extension ' + spec,
      );
      const target = resolve(dirname(path), spec),
        top = relative(root, target).split(sep)[0];
      assert.ok([folder, ...allowed].includes(top), name + ' imports ' + spec);
      if (top === folder) edges.push(target);
    }
    graph.set(path, edges);
  }
  const stack = new Set<string>(),
    done = new Set<string>();
  function visit(path: string) {
    assert.ok(!stack.has(path), 'Circular import at ' + path);
    if (done.has(path)) return;
    stack.add(path);
    for (const target of graph.get(path) ?? []) visit(target);
    stack.delete(path);
    done.add(path);
  }
  for (const path of graph.keys()) visit(path);
  assert.ok(done.size > 0);
}
