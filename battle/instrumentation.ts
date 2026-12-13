/**
 * 【battle/ 仿真防腐层】为回放分析加载带观察点的引擎实例。
 * 分析器通过此入口监听内部事件，普通仿真沿用常规加载路径。
 */

// Only the instrumented module graph sees these observation points. The ordinary
// engine can be imported before or after this entry point, including in workers.
import { registerHooks } from 'node:module';

declare global {
  var pressureTap:
    | Partial<
        Record<
          'action' | 'dispatch' | 'sequence' | 'block' | 'spawn' | 'airTech',
          (...args: never[]) => void
        >
      >
    | null
    | undefined;
}

const taps: readonly [string, string][] = [
  ['function Y(n, i, t) {', 'if (!h1(i)) globalThis.pressureTap?.action?.(n,i,t);'],
  ['function ur(n, i, t, a) {', 'if (!h1(i)) globalThis.pressureTap?.action?.(n,i,t);'],
  ['function Oxi(n, i) {\n  let t = ft(n, i);', 'globalThis.pressureTap?.dispatch?.(n,i,t);'],
  ['function D(n, i, t) {', 'if (i.actionId === 899) globalThis.pressureTap?.sequence?.(n,i,t);'],
  [
    'function hBi(n, i, t, a, c) {',
    'const result = pressureBlock(n,i,t,a,c); if(result) globalThis.pressureTap?.block?.(n,t,a); return result; }\nfunction pressureBlock(n,i,t,a,c){',
  ],
  ['    Y(n, P, c.actionId),', 'globalThis.pressureTap?.spawn?.(n,P,p),'],
  ['function Xqi(n, i) {', 'globalThis.pressureTap?.airTech?.(n,i);'],
];

const core = new URL('./core/', import.meta.url).href;
const suffix = '?battle-observers';
const engine = new URL('./engine.ts' + suffix, import.meta.url).href;

async function loadInstrumentedEngine() {
  const hook = registerHooks({
    resolve(specifier, context, next) {
      const resolved = next(specifier, context);
      // Include the rules -> advance -> rules cycle in the same graph.
      const parent = context.parentURL;
      if (
        (parent === engine || (parent?.startsWith(core) && parent.endsWith(suffix))) &&
        resolved.url.startsWith(core) &&
        !resolved.url.endsWith(suffix)
      ) {
        return { ...resolved, url: resolved.url + suffix };
      }
      return resolved;
    },
    load(url, context, next) {
      const response = next(url, context);
      if (url !== core + 'game-rules.mjs' + suffix) return response;
      const bytes = response.source;
      if (bytes == null) throw Error('Missing battle engine source');
      let source = (typeof bytes === 'string' ? bytes : new TextDecoder().decode(bytes)).replaceAll(
        '\r\n',
        '\n',
      );
      for (const [needle, addition] of taps) {
        const at = source.indexOf(needle);
        if (at < 0 || source.indexOf(needle, at + 1) >= 0)
          throw Error('Unsupported engine observation point: ' + needle);
        source = source.replace(needle, () => needle + '\n' + addition);
      }
      return { ...response, source };
    },
  });
  try {
    const wrapper: typeof import('./engine.ts') = await import(engine);
    const rules: typeof import('./core/game-rules.mjs') = await import(
      core + 'game-rules.mjs' + suffix
    );
    const frames: typeof import('./core/advance-frame.mjs') = await import(
      core + 'advance-frame.mjs' + suffix
    );
    return {
      advance: wrapper.advance,
      loadMatchData: wrapper.loadMatchData,
      startMatch: wrapper.startMatch,
      fighting: rules.Ha,
      initialize: rules.Ma,
      stepper: frames.replayStepper,
    };
  } finally {
    hook.deregister();
  }
}

let instrumented: ReturnType<typeof loadInstrumentedEngine> | undefined;

/** Activate observation points for replay analysis. */
/** 首次调用时安装观察点并缓存实例，后续回放共用该实例。 */
export function getInstrumentedEngine() {
  return (instrumented ??= loadInstrumentedEngine());
}
