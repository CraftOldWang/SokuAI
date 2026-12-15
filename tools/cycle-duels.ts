/** 从自由开局采集 623C 的完整决策前缀。可只改变等待时的换牌，发动时机始终由原策略选择。 */
import { parseArgs } from 'node:util';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { NeuralFrameAgent } from '../agents/neural/neural-agent.ts';
import { loadMacroModel } from '../agents/neural/loader.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { loadMatchData, initializeReplay } from '../battle/engine.ts';
import { MATCH_PHASE, INPUT_BITS } from '../battle/constants/common.ts';
import { cardWeather } from '../macro/mechanics/cards.ts';
import { CYCLE_HAND, didCycleHand } from '../macro/index.ts';
import { advanceFrame, borrowedFrame, contextFor } from '../env/match.ts';
import { buildFrozenOpponent } from '../env/opponents.ts';
import { loadFrozenTactic } from '../env/tactics.ts';
import { playerMetadata } from '../ml/eval/match.ts';
import { mainstreamDeck } from '../scenarios/decks/index.ts';
import { inputPath, sha256 } from '../scenarios/snapshots/provenance.ts';
import type { FeatureBuffers } from '../features/index.ts';

type Label = { row: number; score: number; slot: number; frame: number; label: number };
type Window = {
  round: number;
  start: number;
  slot: number;
  hand: number[];
  cut: number;
  exposed: boolean;
  usable: boolean;
  exit: number;
  labels: Label[];
  spell: boolean;
};
const { values: v } = parseArgs({
  options: {
    model: { type: 'string' },
    out: { type: 'string' },
    teach: { type: 'boolean' },
    rival: { type: 'string', multiple: true },
    holdout: { type: 'string', multiple: true },
    games: { type: 'string', default: '4' },
    seed: { type: 'string', default: '987211' },
  },
});
const games = Number(v.games),
  seed = Number(v.seed);
if (
  !v.model ||
  !v.rival?.length ||
  !v.out ||
  existsSync(v.out) ||
  !Number.isSafeInteger(games) ||
  games < 2 ||
  games > 1000 ||
  games % 2 ||
  !Number.isSafeInteger(seed) ||
  seed < 1 ||
  seed + (v.rival.length + (v.holdout?.length ?? 0)) * 1000 >= 0x100000000
)
  throw Error('Expected --model, --rival, a new --out and an even number of games');
const model = await loadMacroModel(inputPath(v.model));
const opts = model.options;
if (
  !opts.cycleHead ||
  opts.macroMode !== 'youmu' ||
  !opts.semantics?.resetOnRound ||
  opts.semantics.observeForcedSpan
)
  throw Error('Expected a round-resetting conditional Youmu policy observing decisions only');
const paths = [...v.rival, ...(v.holdout ?? [])];
const hash = (file: string) => sha256(readFileSync(inputPath(file)));
const rivals = paths.map((file, i) => ({
  file,
  sha256: hash(file),
  split: i < v.rival!.length ? 'train' : 'validation',
}));
if (new Set(rivals.map((x) => x.sha256)).size !== rivals.length)
  throw Error('Duplicated opponent weights or rules');
const root = v.out;
mkdirSync(root, { recursive: true });
const episodes: {
  split: string;
  randomSeed: number;
  side: 0 | 1;
  round: number;
  start: number;
  length: number;
  labels: Label[];
}[] = [];
const summary: Record<string, number> = {};
let offset = 0;
function writePrefix(obs: FeatureBuffers[], labels: Label[]) {
  if (!labels.length || !v.teach) return;
  const n = labels.at(-1)!.row + 1;
  const width = obs[0].dense.length + obs[0].validityMask.length;
  const dense = new Float32Array(n * width),
    tokens = new Int32Array(n * obs[0].tokens.length);
  for (let k = 0; k < n; k++) {
    const o = obs[k];
    dense.set(o.dense, k * width);
    dense.set(o.validityMask, k * width + o.dense.length);
    tokens.set(o.tokens, k * o.tokens.length);
  }
  appendFileSync(join(root, 'dense.f32'), Buffer.from(dense.buffer));
  appendFileSync(join(root, 'tokens.i32'), Buffer.from(tokens.buffer));
  const start = offset;
  offset += n;
  return { start, length: n, labels };
}

for (const [i, entry] of rivals.entries()) {
  const path = inputPath(entry.file);
  const script = path.endsWith('.tactic.json') ? await loadFrozenTactic(path) : undefined;
  for (let j = 0; j < games; j++) {
    const opponent = script
      ? script()
      : await buildFrozenOpponent(path, { temperature: 0.55, youmuPlannerMode: 'static' });
    const side = j % 2 === 0 ? 0 : 1,
      foe = side === 0 ? 1 : 0;
    const randomSeed = seed + i * 1000 + Math.floor(j / 2);
    const data = await loadMatchData([5, opponent.charId]);
    const a = playerMetadata(mainstreamDeck(data, 5), side, 5);
    const b = playerMetadata(mainstreamDeck(data, opponent.charId), foe, opponent.charId);
    const initial = initializeReplay(
      {
        player1: side ? b : a,
        player2: side ? a : b,
        randomSeed,
        postPlayer: 1,
        stageId: 14,
        musicId: 43,
      },
      data,
      {},
    );
    const runtime = new LocalSimulatorRuntime(initial, data);
    let view = borrowedFrame(runtime);
    const backend = model.fork(),
      windows: Window[] = [];
    let active: Window | undefined,
      slot = -1,
      score = 0,
      round = -1;
    const obs: FeatureBuffers[] = [];
    const finish = () => {
      const labels = windows.filter((w) => w.round === round && w.spell).flatMap((w) => w.labels);
      const index = writePrefix(obs, labels);
      if (index) episodes.push({ split: entry.split, randomSeed, side, round, ...index });
      obs.length = 0;
    };
    const agent = new NeuralFrameAgent(
      {
        options: backend.options,
        reset: (s) => backend.reset(s),
        infer(input) {
          const result = backend.infer(input);
          score = result.cycleLogits![0];
          if (!v.teach || slot < 0) return result;
          const cycleLogits = Float32Array.from(result.cycleLogits!);
          cycleLogits[0] = slot === 0 ? -1000 : 1000;
          return { ...result, cycleLogits };
        },
      },
      {
        temperature: 0,
        youmuPlannerMode: 'static',
        onDecision(d, action) {
          if (active && slot >= 0) {
            if (slot === 0 && d.masks.macroMask[51]) active.usable = true;
            if (action.macroId === 0 && d.masks.macroMask[CYCLE_HAND]) {
              const label = Number(slot > 0);
              if (v.teach && Number(!!action.cycle) !== label)
                throw Error('Cycle teaching mismatch');
              active.labels.push({ row: obs.length, score, frame: view.frame, slot, label });
            }
          }
          if (v.teach) obs.push(d.observation);
        },
      },
    );
    const pair = side
      ? ([opponent.opponent, agent] as const)
      : ([agent, opponent.opponent] as const);
    agent.reset(contextFor(view, side, data, randomSeed));
    opponent.opponent.reset(contextFor(view, foe, data, randomSeed));
    while (view.matchState !== MATCH_PHASE.MATCH_END && view.frame < 65000) {
      if (view.currentRound !== round) {
        finish();
        round = view.currentRound;
        active = undefined;
      }
      const p = view.state.players[side];
      const fighting = view.matchState === MATCH_PHASE.FIGHTING;
      const cards = p.hand.cards;
      slot = -1;
      if (fighting && p.actionId === 521) {
        const weather = cardWeather(view.state, p);
        const found = cards.findIndex(
          (c) =>
            [202, 205].includes(c.id) &&
            cards.length >= (weather === 11 ? 1 : Math.max(1, c.cost - Number(weather === 2))),
        );
        if (!active) {
          active = {
            round,
            start: view.frame,
            slot: found,
            hand: cards.map((c) => c.id),
            cut: 0,
            exposed: false,
            usable: false,
            exit: -1,
            labels: [],
            spell: false,
          };
          windows.push(active);
        }
        if (found === 0) active.exposed = true;
        if (view.frame - active.start <= 26) slot = found;
      }
      const left = pair[0].step(view),
        right = pair[1].step(view);
      const words: [number, number] = fighting ? [left, right] : [0, 0];
      const old =
        active && words[side] & INPUT_BITS.CHANGE_CARD
          ? {
              hand: { cards: { length: cards.length } },
              inputData: { keyInput: { changeCard: p.inputData.keyInput.changeCard } },
            }
          : null;
      const { after } = advanceFrame(runtime, view, words, pair, [], undefined, (w) =>
        borrowedFrame(runtime, w),
      );
      if (active) {
        const next = after.state.players[side];
        if (old && didCycleHand(old, next)) active.cut++;
        if (next.actionId !== 521 || after.matchState !== MATCH_PHASE.FIGHTING) {
          active.exit = next.actionId;
          active.spell = [602, 605].includes(next.actionId);
          active = undefined;
        }
      }
      view = after;
    }
    finish();
    const hidden = windows.filter((w) => w.slot > 0);
    const tally = {
      dp: windows.length,
      hidden: hidden.length,
      canTry: hidden.filter((w) => w.labels.some((t) => t.label)).length,
      exposed: hidden.filter((w) => w.exposed).length,
      usable: hidden.filter((w) => w.usable).length,
      hiddenSuccess: hidden.filter((w) => w.cut && w.spell).length,
      anyAfterCut: windows.filter((w) => w.cut && w.spell).length,
      anyClone: windows.filter((w) => w.spell).length,
    };
    const row = {
      rival: i,
      split: entry.split,
      seed: randomSeed,
      side,
      frames: view.frame,
      complete: view.matchState === MATCH_PHASE.MATCH_END,
      score: [view.players[side].roundsWon, view.players[foe].roundsWon],
      ...tally,
      windows,
    };
    for (const [key, n] of Object.entries(tally)) summary[key] = (summary[key] ?? 0) + n;
    appendFileSync(join(root, 'matches.jsonl'), JSON.stringify(row) + '\n');
    console.log(i, j, row.score.join('-'), ...Object.values(tally));
  }
}
writeFileSync(
  join(root, 'meta.json'),
  JSON.stringify(
    {
      sourceSha256: hash(v.model),
      teacher: !!v.teach,
      games,
      seed,
      rivals,
      summary,
      rows: offset,
      episodes,
    },
    null,
    2,
  ) + '\n',
);
console.log(JSON.stringify(summary));
