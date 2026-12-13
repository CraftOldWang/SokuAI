import { registerHooks } from 'node:module';

const counterKey = Symbol.for('th123.static-mask-validation.simulator-calls');
type Counters = Record<string, number>;

/**
 * Count simulator calls at the public battle facades. Install before importing
 * any consumers of these modules. The original modules still supply the engine
 * implementation and state. Only watched callbacks contribute to the result.
 */
export function installSimulatorSpy() {
  const globals = globalThis as typeof globalThis & { [counterKey]?: (name: string) => void };
  if (globals[counterKey]) throw Error('Simulator spy is already installed');
  const functions: [path: string, functions: string[], classes?: Record<string, string[]>][] = [
    [
      '../battle/engine.ts',
      [
        'copy',
        'advance',
        'cloneYoumuTrainingFrame',
        'replayStepper',
        'startMatch',
        'initializeReplay',
      ],
    ],
    [
      '../battle/forecast/index.ts',
      [
        'advance',
        'cloneYoumuTrainingFrame',
        'cloneForecastFrame',
        'replayStepper',
        'setForecastAction',
      ],
      {
        ForecastSession: ['fork', 'receipt', 'legacyReceipt', 'projectAction', 'waitNode'],
      },
    ],
    ['../battle/state.ts', ['cloneBattleState']],
    ['../battle/runtime.ts', [], { LocalSimulatorRuntime: ['step', 'clone', 'getFrameState'] }],
  ];
  const counts: Counters = { 'global.structuredClone': 0 };
  const sources = new Map<string, string>();
  for (const [path, names, classes = {}] of functions) {
    const url = new URL(path, import.meta.url);
    const original = JSON.stringify(url.href + '?static-mask-validation-original');
    const source = [
      `import * as simulator from ${original}; export * from ${original};`,
      `const count = (name) => globalThis[Symbol.for(${JSON.stringify(Symbol.keyFor(counterKey))})]?.(name);`,
    ];
    for (const name of names) {
      const label = JSON.stringify(path.replace('../battle/', '') + ':' + name);
      counts[JSON.parse(label) as string] = 0;
      const stepper = name === 'replayStepper';
      source.push(
        `export function ${name}(...args) {
          ${stepper ? '' : `count(${label});`}
          const result = simulator.${name}(...args);
          return ${stepper ? `(...args) => { count(${label}); return result(...args); }` : 'result'};
        }`,
      );
    }
    for (const [name, methods] of Object.entries(classes)) {
      counts[name] = 0;
      source.push(`export class ${name} extends simulator.${name} {
        constructor(...args) { count(${JSON.stringify(name)}); super(...args); }`);
      for (const method of methods) {
        const label = name + '.' + method;
        counts[label] = 0;
        source.push(
          `${method}(...args) { count(${JSON.stringify(label)}); return super.${method}(...args); }`,
        );
      }
      source.push('}');
    }
    sources.set(url.href, source.join('\n'));
  }
  const hook = registerHooks({
    load(url, context, next) {
      const source = sources.get(url);
      return source ? { shortCircuit: true, format: 'module', source } : next(url, context);
    },
  });
  const originalClone = globalThis.structuredClone;
  let watching = false;
  globals[counterKey] = (name) => {
    if (watching) counts[name]++;
  };
  globalThis.structuredClone = (...args) => {
    globals[counterKey]?.('global.structuredClone');
    return originalClone(...args);
  };
  return {
    counts,
    watch<T>(operation: () => T): T {
      const previous = watching;
      watching = true;
      try {
        return operation();
      } finally {
        watching = previous;
      }
    },
    dispose() {
      hook.deregister();
      globalThis.structuredClone = originalClone;
      delete globals[counterKey];
    },
  };
}
