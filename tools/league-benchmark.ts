/** 一批固定对手、左右席位和种子构成一组 BO3 对照。记录实际切卡回执及 623C 后续。 */
import { mkdirSync, readFileSync, writeFileSync, renameSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { createHash } from 'node:crypto';
import { loadMacroModel } from '../agents/neural/loader.ts';
import { NeuralFrameAgent } from '../agents/neural/neural-agent.ts';
import { createGodAgent, godOpponent } from '../agents/lua/god-ai.ts';
import { loadMatchData, initializeReplay, fingerprint } from '../battle/engine.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { buildFrozenOpponent } from '../env/opponents.ts';
import { runMatch } from '../env/match.ts';
import { mainstreamDeck, explicitDeck } from '../scenarios/decks/index.ts';
import { playerMetadata } from '../ml/eval/match.ts';
import { CYCLE_HAND, permitsParallelCycle, didCycleHand } from '../macro/index.ts';
import { encodeReplay, verifyReplay } from './export-replay.ts';
import { MATCH_PHASE, INPUT_BITS } from '../battle/constants/common.ts';
import { godDeck } from '../battle/god-profile.ts';
import { stunInputs } from './stun-inputs.ts';

type Rival = {
  name: string;
  script?: string;
  model?: string;
  deck?: number[];
  temperature?: number;
  delayTemperature?: number;
  planner?: 'static' | 'forecast';
};
const { values: v } = parseArgs({
  options: {
    model: { type: 'string' },
    panel: { type: 'string' },
    out: { type: 'string' },
    games: { type: 'string', default: '2' },
    seed: { type: 'string', default: '306001' },
    temp: { type: 'string', default: '0' },
    'clear-memory': { type: 'boolean' },
    'disable-cycle': { type: 'boolean' },
    'wait-cycle-only': { type: 'boolean' },
    'audit-inputs': { type: 'boolean' },
    planner: { type: 'string', default: 'static' },
    'unmask-primary': { type: 'boolean' },
    'save-replays': { type: 'string', default: '0' },
  },
});
if (!v.out || !v.model || !v.panel) throw Error('Expected --model --panel --out');
const panel: Rival[] = JSON.parse(readFileSync(v.panel, 'utf8'));
const games = Number(v.games),
  temp = Number(v.temp),
  seed = Number(v.seed),
  limit = Number(v['save-replays']);
if (
  !Number.isInteger(games) ||
  games <= 0 ||
  !Number.isSafeInteger(seed) ||
  seed < 0 ||
  !Number.isFinite(temp) ||
  temp < 0 ||
  !panel.length ||
  new Set(panel.map((m) => m.name)).size !== panel.length
)
  throw Error('Invalid evaluation jobs');
const model = await loadMacroModel(v.model);
if (model.options.macroMode !== 'youmu') throw Error('Expected Youmu as focal policy');
const planner = v.planner;
if (planner !== 'static' && planner !== 'forecast') throw Error('Invalid focal planner');
if (v['unmask-primary'] && (planner !== 'static' || !model.options.cycleHead))
  throw Error('Unmasked attempts require static planning and the conditional head');
if ((v['disable-cycle'] || v['wait-cycle-only']) && !model.options.cycleHead)
  throw Error('This model uses an independent cycle action');
if (v['disable-cycle'] && v['wait-cycle-only']) throw Error('Choose one cycle intervention');
const sha = (file: string) => createHash('sha256').update(readFileSync(file)).digest('hex');
const settings = {
  schemaVersion: 2,
  model: v.model,
  modelSha: sha(v.model),
  panelSha: sha(v.panel),
  games,
  seed,
  temp,
  clearMemory: !!v['clear-memory'],
  disableCycle: !!v['disable-cycle'],
  ...(v['wait-cycle-only'] ? { waitCycleOnly: true } : {}),
  ...(v['audit-inputs'] ? { auditInputs: true } : {}),
  ...(planner === 'forecast' ? { planner } : {}),
  ...(v['unmask-primary'] ? { unmaskPrimary: true } : {}),
  limit,
};
mkdirSync(v.out, { recursive: true });
const file = join(v.out, 'results.json');
const jobs: { outcome: string; stats: Record<string, number> }[] = [];
const invalid: { key: string; error: string }[] = [];
for (const [i, rival] of panel.entries()) {
  if (!/^[\w-]+$/.test(rival.name) || Boolean(rival.script) === Boolean(rival.model))
    throw Error('Invalid rival');
  const script = rival.script ? godOpponent(rival.script) : null;
  const actorSha = rival.model ? sha(rival.model) : null;
  const frozen = rival.model
    ? await buildFrozenOpponent(rival.model, {
        temperature: rival.temperature ?? 0.55,
        delayTemperature: rival.delayTemperature,
        opponentPlannerMode: rival.planner ?? 'forecast',
        youmuPlannerMode: 'static',
      })
    : null;
  const charId = frozen?.charId ?? script!.charId;
  const data = await loadMatchData([charId, 5]);
  for (let j = 0; j < games; j++) {
    const randomSeed = seed + 1000 * i + Math.floor(j / 2);
    const side = j % 2 === 0 ? 0 : 1,
      other = side ? 0 : 1;
    const key = rival.name + '-' + j;
    const path = join(v.out, key + '.json');
    if (existsSync(path)) {
      const row = JSON.parse(readFileSync(path, 'utf8'));
      if (JSON.stringify(row.settings) !== JSON.stringify(settings) || row.actorSha !== actorSha)
        throw Error('Changed benchmark inputs');
      jobs.push(row);
      continue;
    }
    const opponent = frozen?.opponent ?? (await createGodAgent(script!.id));
    const stats = {
      cyclePress: 0,
      cycleReceipt: 0,
      cycleParallel: 0,
      cycleEligible: 0,
      dpStarts: 0,
      dpCycle: 0,
      dpHiddenCard: 0,
      dpToSpell: 0,
      dpToClone: 0,
      cycleToClone: 0,
      spells: 0,
      attacks: 0,
      unplanned: 0,
      decisions: 0,
    };
    const examples: { frame: number; round: number; top: number; after: number; action: number }[] =
      [];
    let macro = -1,
      dpPrefix = false;
    const backend = model.fork();
    const audit = v['audit-inputs'] ? stunInputs() : undefined;
    let raw: ArrayLike<number>;
    const focal = new NeuralFrameAgent(
      v['disable-cycle'] || v['wait-cycle-only'] || audit
        ? {
            options: backend.options,
            reset: (s) => backend.reset(s),
            infer: (o) => {
              const result = backend.infer(o);
              raw = result.macroLogits;
              if (result.cycleLogits && (v['disable-cycle'] || v['wait-cycle-only'])) {
                const off = new Float32Array(result.cycleLogits.length).fill(-1000);
                if (v['wait-cycle-only']) off[0] = result.cycleLogits[0];
                result.cycleLogits = off;
              }
              return result;
            },
          }
        : backend,
      {
        temperature: temp,
        unmaskPrimary: v['unmask-primary'],
        youmuPlannerMode: planner,
        semantics: v['clear-memory']
          ? { ...model.options.semantics!, resetOnRound: true }
          : model.options.semantics,
        onDecision({ masks, plannedMask }, action) {
          stats.decisions++;
          audit?.decision(
            raw,
            plannedMask ?? masks.macroMask,
            action.macroId,
            !!model.options.cycleHead,
          );
          if (plannedMask && !plannedMask[action.macroId]) stats.unplanned++;
          macro = action.macroId;
          dpPrefix = false;
          if (macro >= 28 && macro <= 51) stats.attacks++;
          if (masks.macroMask[CYCLE_HAND] && permitsParallelCycle(macro)) stats.cycleEligible++;
        },
      },
    );
    const p = playerMetadata(mainstreamDeck(data, 5), side, 5);
    const q = playerMetadata(
      rival.deck
        ? explicitDeck(data, rival.deck, charId)
        : script
          ? godDeck(data, charId, script.defaultDeck)
          : mainstreamDeck(data, charId),
      other,
      charId,
    );
    const replay = {
      player1: side ? q : p,
      player2: side ? p : q,
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed,
    };
    const initial = initializeReplay(replay, data, {});
    const save = jobs.length < limit;
    const hashes = save ? [fingerprint(initial, true)] : null;
    let dpChanged = false;
    const result = await runMatch({
      runtime: new LocalSimulatorRuntime(initial, data),
      data,
      seed: randomSeed,
      agents: side ? [opponent, focal] : [focal, opponent],
      maxFrames: 30000,
      matchFrameLimit: 65000,
      observers: [
        {
          onFrame({ before, after, inputs }) {
            if (hashes) hashes.push(fingerprint(after.state, true));
            if (before.matchState !== MATCH_PHASE.FIGHTING) {
              audit?.reset();
              return;
            }
            const a = before.state.players[side],
              b = after.state.players[side];
            audit?.frame(a.actionId, a.hitstop, inputs[side]);
            if (inputs[side] & INPUT_BITS.CHANGE_CARD) {
              stats.cyclePress++;
              if (macro > 0 && macro !== CYCLE_HAND) stats.cycleParallel++;
              if (didCycleHand(a, b)) {
                stats.cycleReceipt++;
                if (macro === 46) dpPrefix = true;
                if (a.actionId === 521) {
                  stats.dpCycle++;
                  dpChanged = true;
                }
                if (examples.length < 10)
                  examples.push({
                    frame: before.frame,
                    round: before.currentRound,
                    top: a.hand.cards[0]?.id,
                    after: b.hand.cards[0]?.id,
                    action: a.actionId,
                  });
              }
            }
            if (a.actionId !== 521 && b.actionId === 521) {
              stats.dpStarts++;
              dpChanged = dpPrefix;
              dpPrefix = false;
              if (
                b.hand.cards
                  .slice(1)
                  .some((c) => [202, 205].includes(c.id) && c.cost <= b.hand.cards.length)
              )
                stats.dpHiddenCard++;
            }
            if (b.actionId !== a.actionId && b.actionId >= 600 && b.actionId < 690) {
              stats.spells++;
              if (a.actionId === 521) {
                stats.dpToSpell++;
                if ([602, 605].includes(b.actionId)) {
                  stats.dpToClone++;
                  if (dpChanged) stats.cycleToClone++;
                }
              }
            }
            macro = -1;
          },
        },
      ],
    }).catch((error: unknown) => {
      if (!script || !(error instanceof Error) || !/\.ai:\d+:/.test(error.message)) throw error;
      invalid.push({ key, error: error.message });
      console.warn('Script failed', key, error.message);
      return null;
    });
    if (!result) continue;
    const rounds = result.rounds.map((r) => ({
      frames: r.frames,
      ko: r.ko,
      score: [r.score[side], r.score[other]],
      net: side ? r.p2Hp - r.p1Hp : r.p1Hp - r.p2Hp,
    }));
    if ('errors' in opponent && Array.isArray(opponent.errors) && opponent.errors.length)
      throw Error('Lua error: ' + opponent.errors.join(','));
    const outcome =
      result.stop !== 'match-complete'
        ? 'truncated'
        : rounds.at(-1)!.score[0] === rounds.at(-1)!.score[1]
          ? 'draw'
          : rounds.at(-1)!.score[0] >= 2
            ? 'win'
            : 'loss';
    let verified;
    if (hashes) {
      const bytes = encodeReplay(replay, result.inputPairs, result.finalFrame);
      verified = verifyReplay(bytes, data, hashes, result.finalFrame);
      writeFileSync(join(v.out, key + '.rep'), bytes);
    }
    const row = {
      settings,
      actorSha,
      rival: rival.name,
      charId,
      side,
      randomSeed,
      outcome,
      stop: result.stop,
      rounds,
      stats,
      ...(audit ? { inputs: audit.counts } : {}),
      examples,
      verified,
    };
    writeFileSync(path + '.tmp', JSON.stringify(row) + '\n');
    renameSync(path + '.tmp', path);
    jobs.push(row);
    console.log(key, outcome, stats.cycleReceipt, stats.dpCycle, stats.dpToClone);
  }
}
if (!jobs.length) throw Error('No completed evaluation jobs');
const summary = {
  settings,
  invalid,
  total: jobs.length,
  wins: jobs.filter((g) => g.outcome === 'win').length,
  draws: jobs.filter((g) => g.outcome === 'draw').length,
  losses: jobs.filter((g) => g.outcome === 'loss').length,
  timeouts: jobs.filter((g) => g.outcome === 'truncated').length,
  stats: Object.fromEntries(
    Object.keys(jobs[0].stats).map((k) => [k, jobs.reduce((s, g) => s + g.stats[k], 0)]),
  ),
  jobs,
};
writeFileSync(file, JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify({ ...summary, jobs: undefined }));
