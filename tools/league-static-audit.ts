/** 同一决策点对照静态和仿真合法集合，用实际输入测提交率。 */
import { parseArgs } from 'node:util';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadMatchData, replayStepper } from '../battle/engine.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { makeRng } from '../agents/random.ts';
import { createAgent, loadModel } from '../agents/neural/policy.ts';
import { genericStaticMask } from '../macro/planner/static/generic.ts';
import { createGenericMacroExecutor } from '../macro/executor/generic.ts';
import { extractMacroMasks, hasMacroDecision } from '../macro/planner/generic.ts';
import { DELAY_BUCKETS, MACRO_COUNT, MACRO_NAMES } from '../macro/vocabulary.ts';
import { startYoumuDeckMatch, selectDecks } from '../scenarios/decks/index.ts';

const { values: v } = parseArgs({
  options: {
    out: { type: 'string', default: 'output/league/static' },
    model: { type: 'string' },
    count: { type: 'string', default: '1000' },
    seed: { type: 'string', default: '21313' },
    characters: { type: 'string' },
  },
});
const roster = v.characters?.split(',').map(Number) ?? Array.from({ length: 20 }, (_, i) => i);
const count = Number(v.count);
if (!v.model || !Number.isSafeInteger(count) || count <= 0 || !Number.isSafeInteger(+v.seed))
  throw Error('Expected --model Youmu.json and positive sample count');
const youmu = await loadModel(v.model);
if (youmu.charId !== 5) throw Error('Expected Youmu');
mkdirSync(v.out, { recursive: true });
const bits = (n: number) => {
  let c = 0;
  for (; n; n &= n - 1) c++;
  return c;
};
for (const charId of roster) {
  const data = await loadMatchData([charId, 5]);
  const seed = +v.seed + charId * 1000;
  let union = 0,
    shared = 0,
    matched = 0,
    total = 0,
    committed = 0,
    rejected = 0,
    interrupted = 0,
    frames = 0;
  const diffs: Record<string, number> = {},
    rejects: Record<string, number> = {};
  const rng = makeRng(seed);
  for (let i = 0; i < 32 && total < count; i++) {
    const side = i % 2 === 0 ? 0 : 1;
    const rivalSide = side ? 0 : 1;
    const chars = side ? ([5, charId] as const) : ([charId, 5] as const);
    const decks = selectDecks(data, { characters: chars, deckPolicy: 'mainstream' }, rng);
    const s = startYoumuDeckMatch(data, seed + i, { owned: true }, chars[1], decks, chars[0]);
    const step = replayStepper(s, data);
    const rival = createAgent(youmu, {
      data,
      side: rivalSide,
      rng: makeRng(seed + i),
      temp: 0.7,
      youmuPlannerMode: 'static',
    });
    const executor = createGenericMacroExecutor({
      side,
      data,
      charId,
      plannerMode: 'static',
      basicHoldCadence: 4,
      onOutcome(_state, o) {
        if (o.committed) committed++;
        else if (o.interruptReason === 'command-rejected') {
          rejected++;
          const name = MACRO_NAMES[o.macroId!];
          rejects[name] = (rejects[name] ?? 0) + 1;
        } else interrupted++;
      },
    });
    for (let t = 0; t < 15000 && s.matchState === MATCH_PHASE.FIGHTING && total < count; t++) {
      if (executor.needsDecision(s)) {
        const a = genericStaticMask(s, side, data);
        const b = extractMacroMasks(s, side, { data, charId });
        const pick = hasMacroDecision(s, side, a);
        if (pick || hasMacroDecision(s, side, b)) {
          total++;
          const legal: number[] = [];
          for (let m = 0; m < MACRO_COUNT; m++) {
            const x = a.delayMask[m],
              y = b.delayMask[m];
            if (x) legal.push(m);
            union += Number(!!(x | y));
            shared += Number(!!(x && y));
            matched += Number(x === y);
            if (x !== y) {
              const name = MACRO_NAMES[m] + (x && y ? '~' : x ? '+' : '-');
              diffs[name] = (diffs[name] ?? 0) + 1;
            }
          }
          if (pick) {
            const m = legal[Math.floor(rng() * legal.length)];
            let j = Math.floor(rng() * bits(a.delayMask[m]));
            const k = DELAY_BUCKETS.findIndex(
              (_, idx) => (a.delayMask[m] & (1 << idx)) !== 0 && j-- === 0,
            );
            executor.startMacro(s, m, DELAY_BUCKETS[k], a.plans);
          }
        }
      }
      const left = executor.nextWord(s),
        right = rival.word(s);
      if (side) step(right, left);
      else step(left, right);
      frames++;
    }
  }
  if (total !== count || !union || !(committed + rejected))
    throw Error('Insufficient samples for ' + charId);
  const jaccard = shared / union,
    commit = committed / (committed + rejected);
  const summary = {
    charId,
    seed,
    frames,
    total,
    union,
    shared,
    jaccard,
    delayEquality: matched / (MACRO_COUNT * total),
    committed,
    rejected,
    interrupted,
    commit,
    diffs,
    rejects,
    passed: jaccard >= 0.97 && commit >= 0.98,
  };
  writeFileSync(join(v.out, 'c' + charId + '.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(charId, total, jaccard.toFixed(4), commit.toFixed(4), summary.passed);
}
