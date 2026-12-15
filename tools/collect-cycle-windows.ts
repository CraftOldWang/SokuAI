/** 离线生成切卡教学样本。固定一个起手，只在模拟器确认原策略能接出分身后接受正例。 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { createHash } from 'node:crypto';
import { loadMatchData, startMatch, advance, copy } from '../battle/engine.ts';
import { context, drawCard } from '../battle/queries/replay.ts';
import { createBattleView } from '../battle/view.ts';
import { MacroController } from '../agents/neural/macro-controller.ts';
import { loadMacroModel } from '../agents/neural/loader.ts';
import { makeRng, sampleMasked } from '../agents/random.ts';
import { CYCLE_HAND, didCycleHand } from '../macro/index.ts';
import { INPUT_BITS } from '../battle/constants/common.ts';
import { readFileSync } from 'node:fs';

const { values } = parseArgs({
  options: {
    model: { type: 'string' },
    out: { type: 'string' },
    seed: { type: 'string', default: '6391' },
  },
});
if (!values.model || !values.out) throw Error('Supply --model actor.json --out folder');
const policy = await loadMacroModel(values.model);
if (!policy.options.cycleHead) throw Error('Expected a conditional cycle actor');
const seed = Number(values.seed);
const random = makeRng(seed);
const choose = <T>(a: T[]) => a[Math.floor(random() * a.length)];
// 角色、起始距离、起始牌序及随机种子与固定起手测试隔离。
const training = [0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16];
const validation = [17, 18, 19];
const data = await loadMatchData([5, ...training, ...validation]);
const rows = [];
let attempted = 0,
  verified = 0,
  negative = 0;
const eligible = new Set([202, 205]);
for (const opp of [...training, ...validation]) {
  const base = startMatch(data, 5, seed + opp, 14, opp);
  for (let j = 0; j < 36; j++) {
    const s = copy(base),
      p = s.players[0];
    p.positionX = 300 + Math.floor(random() * 500);
    s.players[1].positionX = p.positionX + choose([33, 39, 43, 52, 58, 60, 65, 69, 77, 80, 87]);
    const target = j % 3 === 0 ? 0 : j % 3 === 1 ? 202 : 205;
    const n = target === 205 ? 5 : choose([2, 3, 4, 5]);
    const filler = [101, 108, 108, 12, 12, 203, 204, 101, 203];
    p.deck = Array.from(
      { length: n },
      () => filler.splice(Math.floor(random() * filler.length), 1)[0],
    );
    const slot = Math.floor(j / 3) % n;
    if (target) p.deck[slot] = target;
    for (let i = 0; i < n; i++)
      if (!drawCard(context(s, data, {}), p)) throw Error('Unable to draw');
    const deck = p.hand.cards.map((c) => c.id);
    if (deck.some((x) => x !== target && eligible.has(x))) throw Error('Invalid filler');
    const b = policy.fork();
    const controller = new MacroController(
      { data, charId: 5, seed, side: 0 },
      { ...b.options, youmuPlannerMode: 'static' },
    );
    const obs: { dense: number[]; tokens: number[]; label: number; score: number }[] = [];
    let current = s,
      started = false,
      success = false,
      changed = 0,
      release = -1;
    const warmup = choose([0, 0, 0, 1, 2, 5, 8]);
    const guard = choose([0, INPUT_BITS.RIGHT]);
    for (let tick = 0; tick < 130; tick++) {
      const a = current.players[0];
      const decision = controller.inspect({ ...createBattleView(current), state: current });
      let word;
      if (decision) {
        const { dense, tokens, validityMask } = decision.observation;
        const { macroMask, delayMask } = decision.masks;
        const out = b.infer(decision.observation);
        const first = obs.length === warmup;
        const m = first
          ? 46
          : obs.length < warmup
            ? 0
            : sampleMasked(out.macroLogits, (k) => !!macroMask[k] && k !== CYCLE_HAND, 0, random);
        if (!macroMask[m]) break;
        const d = first
          ? 0
          : sampleMasked(
              typeof out.delayLogits === 'function' ? out.delayLogits(m) : out.delayLogits,
              (k) => !!(delayMask[m] & (1 << k)),
              0,
              random,
            );
        const supervise =
          a.actionId === 521 && !!macroMask[CYCLE_HAND] && m === 0 && tick - release <= 26;
        const cycle = supervise && target !== 0 && a.hand.cards[0]?.id !== target;
        obs.push({
          dense: [...dense, ...validityMask],
          tokens: [...tokens],
          label: supervise ? Number(cycle) : -1,
          score: out.cycleLogits![0],
        });
        word = controller.word({ macroId: m, delayBucket: d, cycle });
      } else word = controller.word();
      const next = advance(current, word, guard, data);
      const q = next.players[0];
      if (word & INPUT_BITS.CHANGE_CARD && didCycleHand(a, q)) changed++;
      if (!started && q.actionId === 521) {
        started = true;
        release = tick;
      }
      if (started && q.actionId !== 521) {
        success = target !== 0 && q.actionId === target + 400;
        break;
      }
      if (!target && started && tick - release > 26) break;
      current = next;
    }
    if (target) attempted++;
    if (!started || !obs.some((o) => o.label >= 0) || (target && !success)) continue;
    if (target) verified++;
    else negative++;
    rows.push({
      opp,
      split: validation.includes(opp) ? 'validation' : 'train',
      target,
      slot,
      deck,
      guard,
      changed,
      obs,
    });
  }
}
if (!verified || !negative) throw Error('Need verified transitions and negative controls');
const summary = {
  sourceSha256: createHash('sha256').update(readFileSync(values.model)).digest('hex'),
  seed,
  training,
  validation,
  attempted,
  verified,
  negative,
  rows: rows.length,
};
mkdirSync(values.out, { recursive: true });
writeFileSync(
  join(values.out, 'examples.jsonl'),
  rows.map((r) => JSON.stringify(r)).join('\n') + '\n',
  { flag: 'wx' },
);
writeFileSync(join(values.out, 'meta.json'), JSON.stringify(summary, null, 2) + '\n', {
  flag: 'wx',
});
console.log(JSON.stringify(summary));
