import { readdirSync, readFileSync } from 'node:fs';
import { resolve, relative, dirname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import assert from 'node:assert/strict';
import ts from 'typescript';

const root = resolve(import.meta.dirname, '../..');
const excluded = new Set(['tmp', 'node_modules', 'output', 'vendor', '__pycache__']);
function* sources(folder = ''): Generator<string> {
  for (const item of readdirSync(resolve(root, folder), { withFileTypes: true })) {
    const path = folder ? folder + '/' + item.name : item.name;
    if (item.isDirectory()) {
      if (
        !item.name.startsWith('.') &&
        !excluded.has(item.name.toLowerCase()) &&
        !['battle/core', 'benchmarks/held-out'].includes(path.toLowerCase())
      )
        yield* sources(path);
    } else if (item.isFile() && /\.(?:ts|mts|mjs|js)$/i.test(path)) yield path;
  }
}

function references(file: string, source: string) {
  const tree = ts.createSourceFile(file, source, ts.ScriptTarget.Latest, true);
  const results: string[] = [];
  const constants = new Map<string, ts.Expression>();
  function strings(node: ts.Node | undefined, depth = 0): string[] {
    if (!node || depth > 12) return [];
    const parts = (child: ts.Node | undefined) => strings(child, depth + 1);
    if (ts.isStringLiteralLike(node)) return [node.text];
    if (ts.isParenthesizedExpression(node) || ts.isAsExpression(node))
      return parts(node.expression);
    if (ts.isIdentifier(node)) return parts(constants.get(node.text));
    if (ts.isConditionalExpression(node))
      return [...parts(node.whenTrue), ...parts(node.whenFalse)];
    if (ts.isTemplateExpression(node))
      return [
        node.head.text +
          node.templateSpans
            .map((span) => (parts(span.expression)[0] ?? '*') + span.literal.text)
            .join(''),
      ];
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
      const rhs = parts(node.right);
      return parts(node.left).flatMap((left) =>
        rhs.length ? rhs.map((right) => left + right) : [left],
      );
    }
    if (ts.isPropertyAccessExpression(node) && node.name.text === 'href')
      return parts(node.expression);
    return [];
  }
  function visit(node: ts.Node) {
    if (ts.isVariableDeclaration(node) && node.initializer && ts.isIdentifier(node.name))
      constants.set(node.name.text, node.initializer);
    if (ts.isImportDeclaration(node) || ts.isExportDeclaration(node))
      results.push(...strings(node.moduleSpecifier));
    if (ts.isImportTypeNode(node) && ts.isLiteralTypeNode(node.argument))
      results.push(...strings(node.argument.literal));
    if (
      ts.isCallExpression(node) &&
      (node.expression.kind === ts.SyntaxKind.ImportKeyword ||
        node.expression.getText(tree) === 'require')
    )
      results.push(...strings(node.arguments[0]));
    if (
      ts.isNewExpression(node) &&
      node.expression.getText(tree) === 'URL' &&
      node.arguments?.[1]?.getText(tree) === 'import.meta.url'
    )
      results.push(...strings(node.arguments[0]));
    ts.forEachChild(node, visit);
  }
  visit(tree);
  return results;
}

const base = ['contracts', 'metrics'];
const layers = ['battle', 'macro', 'features', 'agents'];
const domains = new Set([...base, ...layers, 'scenarios', 'env', 'ml', 'dashboard', 'tools']);
const allowed: Record<string, string[]> = {
  contracts: [],
  metrics: [],
  battle: base,
  macro: [...base, 'battle'],
  features: [...base, 'battle', 'macro'],
  agents: [...base, 'battle', 'macro', 'features'],
  scenarios: [...base, 'battle'],
  env: [...base, ...layers, 'scenarios'],
  ml: [...base, ...layers, 'scenarios', 'env'],
  dashboard: [...base, 'ml'],
  tools: [...domains],
};
function violation(file: string, target: string) {
  const [from, area] = file.split('/');
  const [to, part] = target.split('/');
  if (
    from !== 'battle' &&
    (/(^|\/)battle\/core(\/|$)/.test(target) || /(^|\/)game-rules\.mjs$/.test(target))
  )
    return true;
  if (
    from === 'ml' &&
    to === 'ml' &&
    part === 'eval' &&
    ['train', 'datasets', 'analyzers', 'reporting'].includes(area)
  )
    return true;
  return domains.has(from) && domains.has(to) && from !== to && !allowed[from].includes(to);
}
test('boundary parser covers type imports, re-exports, dynamic imports and module URLs', () => {
  const found = references(
    'test.ts',
    [
      "import type {T} from './one.ts'; export {x} from './two.ts';",
      "import(flag ? './three.ts' : './four.ts'); new URL('./five.js', import.meta.url);",
      "type Row=import('./six.mts').Row; import './seven.mjs';",
    ].join('\n'),
  );
  assert.deepEqual(found, [
    './one.ts',
    './two.ts',
    './three.ts',
    './four.ts',
    './five.js',
    './six.mts',
    './seven.mjs',
  ]);
  for (const [file, target] of [
    ['tests/a.ts', 'battle/core/foo.js'],
    ['battle/a.ts', 'tools/x.ts'],
    ['ml/datasets/a.ts', 'ml/eval/x.ts'],
    ['scenarios/a.ts', 'macro/x.ts'],
    ['unknown.js', 'game-rules.mjs'],
  ])
    assert.equal(violation(file, target), true);
});
test('repository dependencies respect the battle facade and acyclic domain graph', (t) => {
  const errors: string[] = [];
  const graph = new Map<string, Set<string>>();
  let files = 0,
    edges = 0;
  for (const file of sources()) {
    files++;
    const path = resolve(root, file),
      from = file.split('/')[0];
    for (const spec of references(file, readFileSync(path, 'utf8'))) {
      if (spec.startsWith('node:')) continue;
      const clean = spec.split(/[?#]/)[0].replaceAll('\\', '/');
      const absolute = clean.startsWith('file:')
        ? fileURLToPath(clean)
        : resolve(clean.startsWith('.') ? dirname(path) : root, clean);
      const target = relative(root, absolute).split(sep).join('/').toLowerCase(),
        to = target.split('/')[0];
      edges++;
      if (violation(file, target)) errors.push(file + ' -> ' + target);
      if (from !== to && domains.has(from) && domains.has(to)) {
        if (!graph.has(from)) graph.set(from, new Set());
        graph.get(from)!.add(to);
      }
    }
  }
  assert.deepEqual(errors, []);
  const visited = new Set<string>();
  function visit(from: string, stack: string[]) {
    assert.ok(!stack.includes(from), [...stack, from].join(' -> '));
    if (visited.has(from)) return;
    for (const next of graph.get(from) ?? []) visit(next, [...stack, from]);
    visited.add(from);
  }
  for (const layer of domains) visit(layer, []);
  t.diagnostic(files + ' files, ' + edges + ' references');
});
