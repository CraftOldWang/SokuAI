/** 固定 623C 起手，记录妖梦是否会主动换到手中可支付的分身并实际发动。 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { loadMatchData, startMatch, advance } from '../battle/engine.ts';
import { context, drawCard } from '../battle/queries/replay.ts';
import { createBattleView } from '../battle/view.ts';
import { MacroController } from '../agents/neural/macro-controller.ts';
import { NeuralFrameAgent } from '../agents/neural/neural-agent.ts';
import { loadMacroModel } from '../agents/neural/loader.ts';
import { didCycleHand, MACRO_COUNT, DELAY_COUNT } from '../macro/index.ts';
import { INPUT_BITS } from '../battle/constants/common.ts';

const { values } = parseArgs({
  options: {
    model: { type: 'string', multiple: true },
    out: { type: 'string' },
    'compare-timing': { type: 'boolean' },
  },
});
if (!values.model?.length || !values.out)
  throw Error('Supply --model actor.json and --out report.json');
const data = await loadMatchData([1, 5, 13]);
const sources = await Promise.all(
  values.model.map(async (path) => ({ path, backend: await loadMacroModel(path) })),
);
if (sources.some((m) => m.backend.options.macroMode !== 'youmu')) throw Error('Expected Youmu');
if (values['compare-timing'] && sources.some((m) => !m.backend.options.cycleHead))
  throw Error('Timing comparison requires a conditional cycle head');
const modes = values['compare-timing'] ? (['observed', 'stop', 'early'] as const) : [undefined];
const backends = sources.flatMap((m) => modes.map((mode) => ({ ...m, mode })));
type Setup = { card: number; slot: number; distance: number; opponent: number; guard: boolean };
function trial(s: Setup, model?: (typeof backends)[number], ordinaryWitness = false) {
  const state = startMatch(data, 5, 731, 14, s.opponent);
  const p = state.players[0];
  p.positionX = 600;
  state.players[1].positionX = p.positionX + s.distance;
  p.deck = [101, 108, 12, 101];
  p.deck.splice(s.slot, 0, s.card);
  for (let j = 0; j < 5; j++)
    if (!drawCard(context(state, data, {}), p)) throw Error('Draw failed');
  const cfg = { data, side: 0 as const, charId: 5, seed: 731 };
  const target = s.card + 400;
  const timing = model?.mode;
  let first = true,
    slot = -1;
  const backend = model?.backend.fork();
  const agent =
    backend &&
    new NeuralFrameAgent(
      {
        options: backend.options,
        reset: (sem) => backend.reset(sem),
        infer: (input) => {
          const result = backend.infer(input);
          if (!first) {
            // 仅在诊断组改 WAIT 的切牌输出。选招、合法性和是否发动符卡都由原策略控制。
            if (slot < 0 || (timing === 'stop' && slot > 0)) return result;
            if (!result.cycleLogits) throw Error('Missing conditional cycle logits');
            const cycleLogits = Float32Array.from(result.cycleLogits);
            cycleLogits[0] = slot === 0 ? -1000 : 1000;
            return { ...result, cycleLogits };
          }
          // 各组统一强制 623C 起手和零延迟，保留该次切卡输出。
          first = false;
          const macroLogits = new Float32Array(MACRO_COUNT),
            delayLogits = new Float32Array(DELAY_COUNT);
          macroLogits[46] = delayLogits[0] = 1;
          return { ...result, macroLogits, delayLogits };
        },
      },
      { temperature: 0, youmuPlannerMode: 'static' },
    );
  agent?.reset(cfg);
  const reference = agent
    ? undefined
    : new MacroController(cfg, {
        cycleHead: !ordinaryWitness,
        youmuPlannerMode: 'static',
        basicHoldCadence: 4,
      });
  let current = state,
    started = false,
    success = false,
    exposed = false;
  const swaps: number[] = [];
  for (let i = 0; i < 120; i++) {
    const view = { ...createBattleView(current), state: current };
    const a = current.players[0],
      top = a.hand.cards[0]?.id;
    let word = 0;
    if (reference) {
      const d = reference.inspect(view);
      let macroId = i === 0 ? 46 : top === s.card && d?.masks.macroMask[51] ? 51 : 0;
      const swap = !!d?.masks.macroMask[52] && top !== s.card && macroId === 0;
      // 同一个控制局面也走一遍普通版的独立切卡动作，确认它能完成这条路线。
      if (ordinaryWitness && swap) macroId = 52;
      const cycle = swap && !ordinaryWitness;
      const bits = d?.masks.delayMask[macroId] ?? 1;
      word = reference.word(
        d ? { macroId, cycle, delayBucket: Math.log2(bits & -bits) } : undefined,
      );
    } else {
      if (timing === 'stop' || timing === 'early') {
        slot =
          a.actionId === 521
            ? a.hand.cards.findIndex((c) => c.id === s.card && c.cost <= a.hand.cards.length)
            : -1;
      }
      word = agent!.step(view);
    }
    const next = advance(current, word, s.guard ? INPUT_BITS.RIGHT : 0, data);
    const b = next.players[0];
    if (word & INPUT_BITS.CHANGE_CARD && didCycleHand(a, b)) swaps.push(i);
    if (b.actionId === 521) {
      started = true;
      exposed ||= b.hand.cards[0]?.id === s.card;
    }
    if (started && b.actionId !== 521) {
      success = b.actionId === target;
      break;
    }
    current = next;
  }
  return { started, swaps, exposed, success };
}
const rows: {
  setup: Setup;
  witness: ReturnType<typeof trial>;
  ordinaryWitness?: ReturnType<typeof trial>;
  results: ReturnType<typeof trial>[];
}[] = [];
for (const card of [202, 205])
  for (const slot of [0, 1, 2, 3, 4])
    for (const distance of [48, 74])
      for (const opponent of [1, 5, 13])
        for (const guard of [false, true]) {
          const setup = { card, slot, distance, opponent, guard };
          const witness = trial(setup);
          if (!witness.success) continue;
          const ordinaryWitness = sources.some((m) => !m.backend.options.cycleHead)
            ? trial(setup, undefined, true)
            : undefined;
          rows.push({
            setup,
            witness,
            ordinaryWitness,
            results: backends.map((m) => trial(setup, m)),
          });
        }
const summary = backends.map(({ path, mode }, i) => {
  const tally = (top: boolean) => {
    const trials = rows.filter((r) => (r.setup.slot === 0) === top).map((r) => r.results[i]);
    return {
      n: trials.length,
      started: trials.filter((t) => t.started).length,
      cycled: trials.filter((t) => t.swaps.length).length,
      exposed: trials.filter((t) => t.exposed).length,
      activated: trials.filter((t) => t.success).length,
    };
  };
  return { path, mode, top: tally(true), behind: tally(false) };
});
if (!summary[0].behind.n || !summary[0].top.n) throw Error('No feasible cases');
mkdirSync(dirname(values.out), { recursive: true });
writeFileSync(values.out, JSON.stringify({ summary, rows }, null, 2) + '\n');
console.log(JSON.stringify(summary));
