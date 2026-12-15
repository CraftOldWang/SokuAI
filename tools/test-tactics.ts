/** 固定目标与开局，记录脚本在什么动作、距离和对手行为下失血。 */
import { parseArgs } from 'node:util';
import { inputPath, sha256 as sha } from '../scenarios/snapshots/provenance.ts';
import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { decodeMacroModel } from '../agents/neural/loader.ts';
import { NeuralFrameAgent } from '../agents/neural/neural-agent.ts';
import { RuleAgent, selectTactics } from '../agents/scripted/rules.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { loadMatchData, initializeReplay } from '../battle/engine.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { advanceFrame, borrowedFrame, contextFor } from '../env/match.ts';
import { playerMetadata } from '../ml/eval/match.ts';
import { mainstreamDeck } from '../scenarios/decks/index.ts';
import { MACRO_NAMES } from '../macro/vocabulary.ts';
import { encodeReplay } from './export-replay.ts';

const { values: v } = parseArgs({
  options: {
    model: { type: 'string' },
    base: { type: 'string' },
    scripts: { type: 'string' },
    only: { type: 'string' },
    characters: { type: 'string' },
    'unmask-primary': { type: 'boolean' },
    out: { type: 'string' },
    games: { type: 'string', default: '2' },
    seed: { type: 'string', default: '71231' },
    temp: { type: 'string', default: '0' },
    cap: { type: 'string', default: '48000' },
  },
});
const games = Number(v.games),
  seed = Number(v.seed),
  temp = Number(v.temp),
  cap = Number(v.cap);
if (
  !v.model ||
  !v.scripts ||
  !v.out ||
  !Number.isSafeInteger(seed) ||
  seed <= 0 ||
  seed + games / 2 > 0x100000000 ||
  !Number.isSafeInteger(games) ||
  games <= 0 ||
  games % 2 ||
  !Number.isSafeInteger(cap) ||
  cap < 1 ||
  !Number.isFinite(temp) ||
  temp < 0
)
  throw Error('Expected model, scripts, out, positive even game count and valid budget');
const load = (path: string) => {
  const bytes = readFileSync(inputPath(path));
  return { model: decodeMacroModel(JSON.parse(bytes.toString('utf8'))), hash: sha(bytes) };
};
const { model, hash } = load(v.model);
const base = v.base ? load(v.base) : undefined;
if (model.options.charId !== 5 || model.options.macroMode !== 'youmu')
  throw Error('Expected a Youmu target');
const scriptBytes = readFileSync(inputPath(v.scripts));
const candidates = selectTactics(
  JSON.parse(scriptBytes.toString('utf8')),
  v.only,
  !!base,
  v.characters,
);
const cfg = {
  target: v.model,
  hash,
  base: v.base ?? null,
  baseHash: base?.hash ?? null,
  scripts: v.scripts,
  scriptHash: sha(scriptBytes),
  only: v.only,
  characters: v.characters,
  unmaskPrimary: !!v['unmask-primary'],
  games,
  seed,
  temp,
  cap,
};
mkdirSync(v.out, { recursive: true });
const report = join(v.out, 'results.json');
if (existsSync(report)) throw Error('Use a fresh output directory');
const results = [];
const feedback = [];
function add(counter: Record<string, number>, key: string, amount = 1) {
  counter[key] = (counter[key] ?? 0) + amount;
}
for (const tactic of candidates) {
  const data = await loadMatchData([5, tactic.charId]);
  const rows = [];
  const hitByAction: Record<string, number> = {},
    opener: Record<string, number> = {},
    openingsAgainst: Record<string, number> = {};
  const reasons: Record<string, number> = {},
    taken: Record<string, number> = {},
    byRange: Record<string, number> = {};
  const damage: Record<string, number> = {},
    leads: Record<string, number> = {},
    threats: Record<string, number> = {},
    damageByAction: Record<string, number> = {},
    precedingAttack: Record<string, number> = {},
    lossByRule: Record<string, number> = {},
    choices: Record<string, number> = {};
  for (let j = 0; j < games; j++) {
    const randomSeed = seed + Math.floor(j / 2);
    const side = j % 2 === 0 ? 1 : 0,
      foe = side ? 0 : 1;
    const p = playerMetadata(mainstreamDeck(data, tactic.charId), side, tactic.charId),
      q = playerMetadata(mainstreamDeck(data, 5), foe, 5);
    const replay = {
      player1: side ? q : p,
      player2: side ? p : q,
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed,
    };
    const runtime = new LocalSimulatorRuntime(initializeReplay(replay, data, {}), data);
    const bot = new RuleAgent(tactic, base?.model.fork());
    let primary = 'WAIT',
      lastAttack = 'none',
      round = -1,
      previousDamage = -100,
      previousHit = -100;
    let targetDecisions = 0,
      unplanned = 0;
    const target = new NeuralFrameAgent(model.fork(), {
      temperature: temp,
      youmuPlannerMode: 'static',
      unmaskPrimary: v['unmask-primary'],
      onDecision: (d, a) => {
        targetDecisions++;
        if (d.plannedMask && !d.plannedMask[a.macroId]) unplanned++;
        primary = MACRO_NAMES[a.macroId];
        if (a.macroId >= 28 && a.macroId <= 51) lastAttack = primary;
      },
    });
    let view = borrowedFrame(runtime);
    const pair = side ? ([target, bot] as const) : ([bot, target] as const);
    bot.reset(contextFor(view, side, data, randomSeed));
    target.reset(contextFor(view, foe, data, randomSeed));
    let dealt = 0,
      lost = 0,
      frames = 0,
      guards = 0,
      blocks = 0,
      crushed = 0,
      crushes = 0,
      first = 'none';
    const inputs: [number, number][] = [];
    const openings = [];
    let stale = 0,
      longest = 0,
      endOfStreak = 0;
    for (let k = 0; k < cap && view.matchState !== MATCH_PHASE.MATCH_END; k++) {
      if (view.currentRound !== round) {
        round = view.currentRound;
        primary = 'WAIT';
        lastAttack = 'none';
        previousHit = previousDamage = -100;
        stale = 0;
      }
      const left = pair[0].step(view),
        right = pair[1].step(view);
      const fighting = view.matchState === MATCH_PHASE.FIGHTING;
      const words: [number, number] = fighting ? [left, right] : [0, 0];
      const mine = view.players[side],
        enemy = view.players[foe];
      const d = Math.abs(mine.positionX - enemy.positionX);
      const { after, events } = advanceFrame(runtime, view, words, pair, [], undefined, (w) =>
        borrowedFrame(runtime, w),
      );
      if (after.inputIndex > view.inputIndex) inputs.push(words);
      if (fighting) {
        frames++;
        const plus = Math.max(0, enemy.hp - after.players[foe].hp),
          minus = Math.max(0, mine.hp - after.players[side].hp);
        dealt += plus;
        lost += minus;
        stale = plus || minus ? 0 : stale + 1;
        if (stale > longest) {
          longest = stale;
          endOfStreak = view.frame;
        }
        if (plus) {
          add(damage, bot.lastMacro, plus);
          add(damageByAction, String(mine.actionId), plus);
          if (view.frame - previousHit > 50) add(leads, bot.lastAttack + ' vs ' + enemy.actionId);
          previousHit = view.frame;
        }
        if (minus) {
          add(hitByAction, String(enemy.actionId), minus);
          if (view.frame - previousDamage > 50) {
            add(opener, String(enemy.actionId));
            add(openingsAgainst, bot.lastRule);
            add(precedingAttack, lastAttack);
            add(threats, lastAttack + ' vs ' + bot.lastRule);
            if (openings.length < 40)
              openings.push({
                frame: view.frame,
                round,
                rule: bot.lastRule,
                own: mine.actionId,
                ownLastAttack: bot.lastAttack,
                enemy: enemy.actionId,
                enemyElapsed: enemy.currentFrame,
                enemySequence: enemy.sequenceId,
                enemyLastAttack: lastAttack,
                distance: Math.round(d),
              });
          }
          previousDamage = view.frame;
          add(taken, primary, minus);
          add(reasons, bot.lastMacro, minus);
          add(lossByRule, bot.lastRule, minus);
          add(byRange, d < 85 ? 'close' : d < 180 ? 'mid' : d < 320 ? 'far' : 'screen', minus);
        }
        for (const e of events) {
          if (e.kind === 'guard_occurred') {
            if (e.defender === side) guards++;
            else blocks++;
          }
          if (e.kind === 'guard_crushed') {
            if (e.defender === side) crushed++;
            else crushes++;
          }
        }
      }
      if (first === 'none' && (after.players[side].roundsWon || after.players[foe].roundsWon))
        first = after.players[side].roundsWon > after.players[foe].roundsWon ? 'win' : 'loss';
      view = after;
    }
    for (const [key, n] of Object.entries(bot.counts)) add(choices, key, n);
    const score = [view.players[side].roundsWon, view.players[foe].roundsWon];
    // BO3 有两胜才计分，未决出胜负的拖延局不算赢。
    const outcome =
      score[0] === 2 && score[1] === 2
        ? 'draw'
        : score[0] >= 2
          ? 'win'
          : score[1] >= 2
            ? 'loss'
            : 'cutoff';
    writeFileSync(
      join(v.out, tactic.name + '-' + j + '.rep'),
      encodeReplay(replay, inputs, view.frame),
    );
    rows.push({
      seed: randomSeed,
      side,
      score,
      first,
      outcome,
      dealt,
      lost,
      net: dealt - lost,
      frames,
      guards,
      blocks,
      crushed,
      crushes,
      maxFramesWithoutDamage: longest,
      targetDecisions,
      unplanned,
      lastFrameWithoutDamage: endOfStreak,
      openings,
    });
    console.log(tactic.name, j, outcome, score.join('-'), dealt, lost, frames);
  }
  const sorted = (o: Record<string, number>) =>
    Object.fromEntries(Object.entries(o).sort((a, b) => b[1] - a[1]));
  const result = {
    name: tactic.name,
    parent: tactic.parent,
    charId: tactic.charId,
    hash: sha(JSON.stringify(tactic)),
    wins: rows.filter((r) => r.outcome === 'win').length,
    draws: rows.filter((r) => r.outcome === 'draw').length,
    losses: rows.filter((r) => r.outcome === 'loss').length,
    cutoffs: rows.filter((r) => r.outcome === 'cutoff').length,
    netPerK:
      (1000 * rows.reduce((s, r) => s + r.net, 0)) /
      Math.max(
        1,
        rows.reduce((s, r) => s + r.frames, 0),
      ),
    damageByLastMacro: sorted(damage),
    ownActionsOnDamage: sorted(damageByAction),
    enemyLastAttacksAtOpening: sorted(precedingAttack),
    myLastAttacksAtOpening: sorted(leads),
    enemyLastAttacksByRule: sorted(threats),
    lostByOpponentLastMacro: sorted(taken),
    lostByLastMacro: sorted(reasons),
    enemyActionsOnDamage: sorted(hitByAction),
    enemyActionsAtOpening: sorted(opener),
    vulnerableRules: sorted(openingsAgainst),
    lostByRange: sorted(byRange),
    lostByRule: sorted(lossByRule),
    rules: sorted(choices),
    rows,
  };
  results.push(result);
  const top = (values: Record<string, number>) =>
    Object.fromEntries(Object.entries(sorted(values)).slice(0, 6));
  feedback.push({
    name: tactic.name,
    parent: tactic.parent,
    charId: tactic.charId,
    wins: result.wins,
    draws: result.draws,
    losses: result.losses,
    cutoffs: result.cutoffs,
    netPerK: Math.round(result.netPerK),
    maxFramesWithoutDamage: Math.max(...rows.map((r) => r.maxFramesWithoutDamage)),
    rules: top(choices),
    openingsFor: top(leads),
    openingsAgainst: top(threats),
    lossByRange: byRange,
    examples: rows
      .filter((r) => r.outcome === 'loss')
      .slice(0, 2)
      .map((r) => ({ seed: r.seed, side: r.side, openings: r.openings.slice(0, 3) })),
  });
  writeFileSync(
    join(v.out, tactic.name + '.json'),
    JSON.stringify({ cfg, ...result }, null, 2) + '\n',
  );
}
writeFileSync(join(v.out, 'feedback.json'), JSON.stringify({ cfg, feedback }, null, 2) + '\n');
writeFileSync(report + '.tmp', JSON.stringify({ cfg, results }, null, 2) + '\n');
renameSync(report + '.tmp', report);
