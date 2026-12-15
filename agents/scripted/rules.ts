/** 公开局面条件 + 合法宏优先级。策略文件只包含数据，不能执行代码。 */
import type { AgentContext, FrameAgent, FrameView } from '../frame-agent.ts';
import { MacroController } from '../neural/macro-controller.ts';
import type { InferenceBackend, InferenceResult } from '../neural/backend.ts';
import { sampleMasked } from '../random.ts';
import {
  CYCLE_HAND,
  DELAY_BUCKETS,
  MACRO_NAMES,
  permitsParallelCycle,
} from '../../macro/vocabulary.ts';
import { createLayout } from '../../features/index.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';

const fields = [
  'distance',
  'height',
  'enemyHeight',
  'self',
  'enemy',
  'elapsed',
  'enemyElapsed',
  'enemySequence',
  'enemyActionAge',
  'spirit',
  'enemySpirit',
  'nearWall',
  'closing',
  'facing',
  'recentLoss',
  'recentBlock',
  'sinceDamage',
  'hpLead',
  'round',
] as const;
type Field = (typeof fields)[number];
type Interval = readonly [number, number];
export type Test = number | Interval | { oneOf: number[] };
export type Rule = {
  name: string;
  when: Partial<Record<Field, Test>>;
  actions: string[];
  delay?: number;
};
export type Tactic = { name: string; charId: number; parent?: string; rules: Rule[] };
type Labels = Record<Field, number>;
function validName(name: unknown): name is string {
  return (
    typeof name === 'string' &&
    /^[\w-]{1,64}$/.test(name) &&
    !Object.hasOwn(Object.prototype, name) &&
    !/^(?:con|prn|aux|nul|com\d|lpt\d|results|feedback)$/i.test(name)
  );
}
function object(x: unknown): x is Record<string, unknown> {
  return !!x && typeof x === 'object' && !Array.isArray(x);
}
function condition(x: unknown) {
  if (typeof x === 'number') return Number.isFinite(x);
  if (Array.isArray(x)) return x.length === 2 && x.every(Number.isFinite) && x[0] <= x[1];
  return (
    object(x) &&
    Object.keys(x).length === 1 &&
    Array.isArray(x.oneOf) &&
    x.oneOf.length > 0 &&
    x.oneOf.length <= 64 &&
    x.oneOf.every(Number.isFinite)
  );
}
export function readTactic(doc: unknown): Tactic {
  if (
    !object(doc) ||
    !validName(doc.name) ||
    typeof doc.charId !== 'number' ||
    !Number.isInteger(doc.charId) ||
    doc.charId < 0 ||
    doc.charId > 19 ||
    (doc.parent !== undefined && !validName(doc.parent)) ||
    Object.keys(doc).some((k) => !['name', 'charId', 'parent', 'rules'].includes(k)) ||
    !Array.isArray(doc.rules) ||
    (doc.name === 'control' ? doc.rules.length !== 0 || doc.charId !== 5 : !doc.rules.length) ||
    doc.rules.length > 64
  )
    throw Error('Invalid tactic');
  const seen = new Set<string>();
  for (const r of doc.rules) {
    if (
      !object(r) ||
      !validName(r.name) ||
      ['base', 'idle', 'start'].includes(r.name) ||
      seen.has(r.name) ||
      Object.keys(r).some((k) => !['name', 'when', 'actions', 'delay'].includes(k)) ||
      !object(r.when) ||
      Object.entries(r.when).some(
        ([key, value]) => !fields.some((f) => f === key) || !condition(value),
      ) ||
      !Array.isArray(r.actions) ||
      !r.actions.length ||
      r.actions.length > MACRO_NAMES.length ||
      r.actions.some((a: unknown) => typeof a !== 'string' || !MACRO_NAMES.includes(a)) ||
      (r.delay !== undefined && !DELAY_BUCKETS.some((d) => d === r.delay))
    )
      throw Error('Invalid tactic rule');
    seen.add(r.name);
  }
  return structuredClone(doc) as Tactic;
}

/** 单独复测一个候选时，自动带上同组的无干预基线。 */
export function selectTactics(raw: unknown, only?: string, hybrid = false, characters?: string) {
  if (!Array.isArray(raw)) throw Error('Expected a list of tactics');
  let all = raw.map(readTactic);
  if (characters !== undefined) {
    if (
      hybrid ||
      all.length !== 1 ||
      !all[0].rules.length ||
      (characters !== 'all' && !/^(?:[0-9]|1[0-9])(?:,(?:[0-9]|1[0-9]))*$/.test(characters))
    )
      throw Error('Expected one pure tactic and characters all or IDs 0..19');
    const roles =
      characters === 'all'
        ? Array.from({ length: 20 }, (_, i) => i)
        : characters.split(',').map(Number);
    const template = all[0];
    all = roles.map((charId) =>
      readTactic({ ...template, name: template.name + '-c' + charId, charId }),
    );
  }
  if (!all.length || new Set(all.map((r) => r.name.toLowerCase())).size !== all.length)
    throw Error('Empty or duplicate tactics');
  const selected =
    only === undefined
      ? all
      : all.filter((r) => r.name === only || (hybrid && r.name === 'control'));
  if (
    !selected.some((r) => r.name !== 'control') ||
    selected.some((r) => r.name === 'control') !== hybrid ||
    (hybrid && selected.some((r) => r.charId !== 5))
  )
    throw Error('Check selected tactic, base and control');
  return selected;
}
function matches(value: number, test: Test): boolean {
  if (typeof test === 'number') return value === test;
  if ('oneOf' in test) return test.oneOf.includes(value);
  return value >= test[0] && value <= test[1];
}
export class RuleAgent implements FrameAgent {
  readonly id: string;
  readonly spec: Tactic;
  readonly #rules;
  #context!: AgentContext;
  #controller!: MacroController;
  #round = -1;
  readonly #base?: InferenceBackend;
  #output?: InferenceResult;
  #lastHp = 0;
  #lastEnemyHp = 0;
  #lastDamage = 0;
  #enemyAction = -1;
  #enemyStarted = 0;
  #lastHurt = -Infinity;
  #lastGuard = -Infinity;
  lastRule = 'start';
  lastMacro = 'WAIT';
  lastAttack = 'none';
  counts: Record<string, number> = {};
  readonly #inputsOnly: boolean;
  constructor(doc: Tactic, base?: InferenceBackend, inputsOnly = false) {
    this.spec = readTactic(doc);
    // 训练只消费双人输入。逐条统计规则命中时仍要记录所有 WAIT 决策。
    this.#inputsOnly = inputsOnly && doc.charId !== 5 && !base;
    if (!base && !doc.rules.length) throw Error('Control requires a base model');
    if (base && (doc.charId !== 5 || base.options?.macroMode !== 'youmu'))
      throw Error('Tactic fallback requires Youmu');
    this.#base = base;
    this.id = this.spec.name;
    this.#rules = this.spec.rules.map((r) => ({
      name: r.name,
      tests: Object.entries(r.when) as [Field, Test][],
      macros: r.actions.map((a) => MACRO_NAMES.indexOf(a)),
      delay: DELAY_BUCKETS.findIndex((d) => d === r.delay),
    }));
  }
  reset(context: AgentContext) {
    if (context.charId !== this.spec.charId) throw Error('Tactic character mismatch');
    this.#context = context;
    this.#round = -1;
    this.counts = {};
    this.lastRule = 'start';
    this.lastMacro = 'WAIT';
    this.lastAttack = 'none';
    const base = this.#base;
    this.#output = undefined;
    this.#controller = new MacroController(
      context,
      base
        ? { ...base.options, youmuPlannerMode: 'static' }
        : {
            layout: createLayout(['self']),
            basicHoldCadence: 1,
            holdCadence: 1,
            macroMode: context.charId === 5 ? 'youmu' : 'generic',
            youmuPlannerMode: 'static',
            opponentPlannerMode: 'forecast',
          },
      this.#inputsOnly
        ? undefined
        : {
            reset: (sem) => base?.reset(sem),
            observe: (input) => {
              this.#output = base?.infer(input);
            },
          },
    );
  }
  step(view: FrameView) {
    if (view.matchState !== MATCH_PHASE.FIGHTING) {
      if (this.#base) this.#controller.inspect(view);
      return 0;
    }
    const { side, charId } = this.#context;
    const p = view.players[side],
      q = view.players[1 - side];
    if (view.currentRound !== this.#round) {
      this.#round = view.currentRound;
      this.#lastHurt = this.#lastGuard = -Infinity;
      this.#lastHp = p.hp;
      this.#lastEnemyHp = q.hp;
      this.#lastDamage = view.frame;
      this.#enemyAction = -1;
      this.lastRule = 'start';
      this.lastMacro = 'WAIT';
      this.lastAttack = 'none';
    }
    if (p.hp < this.#lastHp) this.#lastHurt = view.frame;
    if (q.actionId !== this.#enemyAction) {
      this.#enemyAction = q.actionId;
      this.#enemyStarted = view.frame;
    }
    if (p.hp < this.#lastHp || q.hp < this.#lastEnemyHp) this.#lastDamage = view.frame;
    this.#lastEnemyHp = q.hp;
    if (p.actionId >= 150 && p.actionId <= 166) this.#lastGuard = view.frame;
    this.#lastHp = p.hp;
    const direction = Math.sign(q.positionX - p.positionX) || p.direction;
    const rank = () => {
      const values: Labels = {
        distance: Math.abs(q.positionX - p.positionX),
        height: p.positionY,
        enemyHeight: q.positionY,
        self: p.actionId,
        enemy: q.actionId,
        elapsed: p.currentFrame,
        enemyElapsed: q.currentFrame,
        enemySequence: q.sequenceId,
        enemyActionAge: view.frame - this.#enemyStarted,
        spirit: p.spirit,
        enemySpirit: q.spirit,
        nearWall: Math.min(p.positionX, 1280 - p.positionX),
        closing: -q.speedX * q.direction * direction,
        facing: p.direction * direction,
        recentLoss: view.frame - this.#lastHurt,
        recentBlock: view.frame - this.#lastGuard,
        sinceDamage: view.frame - this.#lastDamage,
        hpLead: p.hp - q.hp,
        round: view.currentRound,
      };
      const result: number[] = [];
      for (const rule of this.#rules) {
        if (!rule.tests.every(([field, test]) => matches(values[field], test))) continue;
        for (const m of rule.macros) {
          if (!result.includes(m)) {
            result.push(m);
            pick.set(m, rule);
          }
        }
        if (result.includes(0)) break;
      }
      if (!this.#base && !result.includes(0)) result.push(0);
      return result;
    };
    const pick = new Map<number, { name: string; delay: number }>();
    const d = this.#controller.inspect(view, charId === 5 ? undefined : rank);
    if (!d) return this.#controller.word();
    const output = this.#output;
    const conditional = !!this.#base?.options?.cycleHead;
    const allowed = (m: number) => !!d.masks.macroMask[m] && !(conditional && m === CYCLE_HAND);
    const preferred = charId === 5 ? rank().find(allowed) : d.masks.macroMask.indexOf(1);
    const macroId = preferred ?? sampleMasked(output!.macroLogits, allowed, 0, Math.random);
    const chosen = pick.get(macroId);
    this.lastRule = chosen?.name ?? (this.#base ? 'base' : 'idle');
    this.lastMacro = MACRO_NAMES[macroId];
    if (macroId >= 28 && macroId <= 51) this.lastAttack = this.lastMacro;
    this.counts[this.lastRule] = (this.counts[this.lastRule] ?? 0) + 1;
    const bits = d.masks.delayMask[macroId],
      wanted = chosen?.delay ?? -1;
    let delayBucket = wanted >= 0 && bits & (1 << wanted) ? wanted : Math.log2(bits & -bits);
    if (output && bits !== 1 && wanted < 0) {
      const scores =
        typeof output.delayLogits === 'function' ? output.delayLogits(macroId) : output.delayLogits;
      delayBucket = sampleMasked(scores, (i) => !!(bits & (1 << i)), 0, Math.random);
    }
    const cycle =
      conditional &&
      !!d.masks.macroMask[CYCLE_HAND] &&
      permitsParallelCycle(macroId) &&
      output!.cycleLogits![macroId] > 0;
    return this.#controller.word({ macroId, delayBucket, cycle });
  }
}
