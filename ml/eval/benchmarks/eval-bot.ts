import { advanceWithEvents } from '../../../battle/events.ts';
import { hitHistory } from '../../../battle/queries/index.ts';
// 链路 3｜评测模型对 Lua 或另一模型的表现，按对局记录结果并输出 JSON 汇总。
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, relative, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';
import { advance, loadMatchData, startMatch } from '../../../battle/engine.ts';
import { fighting } from '../../../battle/queries/replay.ts';
import { loadGodDriver, godOpponent } from '../../../agents/lua/god-ai.ts';
import { loadYoumuDriver } from '../../../agents/lua/youmu-ai.ts';
import { evaluationDecks } from '../decks.ts';
import { startYoumuDeckMatch } from '../../../scenarios/decks/index.ts';
import { BUTTON_NAMES, DIR9_NAMES } from '../../../features/frame.ts';
import { createAgent, loadModel, makeRng, matchWinner } from '../../../agents/neural/policy.ts';

import { spiritObserver, spiritSummary } from '../../analyzers/spirit-economy.ts';
import { simulate, playerMetadata } from '../match.ts';

export { loadPolicy, loadGRUPolicy, sampleDir, makeRng } from '../../../agents/neural/policy.ts';

function hasSpiritCounts(
  row: Partial<Parameters<typeof spiritSummary>[0][number]>,
): row is Parameters<typeof spiritSummary>[0][number] {
  return row.fightingFrames !== undefined;
}
const SPECIALS = [500, 510, 511, 520, 521, 540, 541, 560, 561];
const SPELLS = [601, 602, 603, 604, 605];
const BORDER_ESCAPES = [220, 222, 223, 224, 225, 226];
const UKEMI = [180, 181, 197, 198, 199];
const selectEntries = (entries: Record<string, any>, ids: number[]) =>
  Object.fromEntries(ids.map((id: number) => [id, entries[id] ?? 0]));
const specialEntries = (entries: any) =>
  selectEntries(
    entries,
    [
      ...new Set([
        ...SPECIALS,
        ...Object.keys(entries)
          .map(Number)
          .filter((id) => id >= 500 && id <= 561),
      ]),
    ].sort((a, b) => a - b),
  );

function parseArgs(argv: string[]) {
  const args: import('../match.ts').SimulationOptions & {
    model: string;
    opponent: string;
    seed: number;
    matches: number;
    maxFrames: number;
    btnThresh: number;
    sampleBtns: boolean;
    btnTemp: number;
    temp: number;
    deck: string;
    oppTemp: number;
    oppBtnTemp: number;
    difficulty: import('../../../battle/types.ts').YoumuDifficulty;
    p1Deck?: string;
    p2Deck?: string;
    p1Char?: number;
    out?: string;
    neutral?: boolean;
    recordInputs?: boolean;
    projectileNeutral?: boolean;
  } = {
    model: resolve('models/youmu_ppo_macro_v5_3_final.json'),
    matches: 10,
    seed: 1,
    maxFrames: 3600,
    temp: 0.7,
    btnThresh: 0.5,
    sampleBtns: true,
    btnTemp: 1.0,
    opponent: 'lua',
    difficulty: 'normal',
    deck: 'auto',
    oppTemp: 0.5,
    oppBtnTemp: 0.8,
  };
  for (let i = 0; i < argv.length; i++) {
    const t = argv[i];
    if (t === '--model') args.model = resolve(argv[++i]);
    else if (t === '--mode') args.mode = argv[++i];
    else if (t === '--youmu-planner-mode' || t === '--opponent-planner-mode') {
      const mode = argv[++i];
      if (mode !== 'forecast' && mode !== 'static') throw Error('Invalid ' + t);
      if (t === '--youmu-planner-mode') args.youmuPlannerMode = mode;
      else args.opponentPlannerMode = mode;
    } else if (t === '--out') args.out = resolve(argv[++i]);
    else if (t === '--matches') args.matches = Number(argv[++i]);
    else if (t === '--seed') args.seed = Number(argv[++i]);
    else if (t === '--max-frames') args.maxFrames = Number(argv[++i]);
    else if (t === '--match-frame-limit') args.matchFrameLimit = Number(argv[++i]);
    else if (t === '--audit') args.audit = true;
    else if (t === '--neutral') args.neutral = true;
    else if (t === '--record-inputs') args.recordInputs = true;
    else if (t === '--projectile-neutral') args.projectileNeutral = true;
    else if (t === '--owned-playback') args.ownedPlayback = true;
    else if (t === '--temp') args.temp = Number(argv[++i]);
    else if (t === '--btn-thresh') args.btnThresh = Number(argv[++i]);
    else if (t === '--sample-btns') args.sampleBtns = true;
    else if (t === '--no-sample-btns') args.sampleBtns = false;
    else if (t === '--btn-temp') args.btnTemp = Number(argv[++i]);
    else if (t === '--delay-temp') args.delayTemp = Number(argv[++i]);
    else if (t === '--combat-stats') args.combatStats = true;
    else if (t === '--difficulty') args.difficulty = argv[++i] as typeof args.difficulty;
    else if (t === '--script-id') args.scriptId = argv[++i];
    else if (t === '--deck') args.deck = argv[++i];
    else if (t === '--p1-char') {
      const value = argv[++i];
      if (!/^(?:[0-9]|1[0-9])$/.test(value))
        throw Error('--p1-char must be an integer from 0 to 19');
      args.p1Char = Number(value);
    } else if (t === '--p1-deck') {
      args.p1Deck = argv[++i];
      if (!args.p1Deck || args.p1Deck.startsWith('--')) throw Error('--p1-deck requires a deck');
    } else if (t === '--p2-deck') args.p2Deck = argv[++i];
    else if (t === '--opponent' || t === '--p2-model') {
      const opponent = argv[++i];
      args.opponent = opponent === 'lua' ? opponent : resolve(opponent);
    } else if (t === '--opp-temp') args.oppTemp = Number(argv[++i]);
    else if (t === '--opp-btn-temp') args.oppBtnTemp = Number(argv[++i]);
    else if (t === '--action-repeat') args.actionRepeat = Number(argv[++i]);
  }
  if (!['easy', 'normal', 'hard', 'super', 'human'].includes(args.difficulty)) {
    throw new Error('--difficulty must be one of easy, normal, hard, super, human');
  }
  if (!['auto', 'empty', 'default'].includes(args.deck))
    throw new Error('--deck must be auto, empty, or default');
  if (args.mode && !['single-round', 'full-match'].includes(args.mode))
    throw Error('Invalid --mode');
  if (!Number.isSafeInteger(args.seed)) throw new Error('--seed must be an integer');
  if (
    args.matchFrameLimit !== undefined &&
    !(Number.isSafeInteger(args.matchFrameLimit) && args.matchFrameLimit > 0)
  )
    throw new Error('Invalid --match-frame-limit');
  if (args.delayTemp !== undefined && !(args.delayTemp >= 0 && Number.isFinite(args.delayTemp)))
    throw new Error('Invalid --delay-temp');
  args.out ??= resolve(
    args.scriptId
      ? `output/ml-models/eval_vs_${godOpponent(args.scriptId).id}.json`
      : args.opponent === 'lua'
        ? 'output/ml-models/eval_vs_lua_v0.json'
        : 'output/ml-models/eval_nvn.json',
  );
  return { ...args, out: args.out };
}

function portablePath(path: string) {
  return relative(process.cwd(), path).replace(/\\/g, '/');
}

export function attackConcentration(
  macroChoices: Record<string, number>,
  attackCardChoices: number,
  macroNames: readonly string[],
) {
  // The contiguous offensive block runs from A through 22C. Top-card
  // activations join it only when they select a skill or spell.
  const attacks: [string, number][] = macroNames
    .slice(28, 51)
    .map((name: string) => [name, macroChoices[name] ?? 0]);
  attacks.push(['ACTIVATE_TOP_CARD', attackCardChoices]);
  const ranked = attacks.filter(([, count]) => count > 0).sort((a, b) => b[1] - a[1]);
  const total = ranked.reduce((sum: number, [, count]: [string, number]) => sum + count, 0);
  const top = ranked.slice(0, 5);
  const entropy = ranked.reduce(
    (sum: number, [, count]: [string, number]) => sum - (count / total) * Math.log(count / total),
    0,
  );
  return {
    top5AttackShare: total
      ? top.reduce((sum: number, [, count]: [string, number]) => sum + count, 0) / total
      : 0,
    top5AttackMacros: top.map(([name, count]: [string, number]) => ({
      name,
      percent: (100 * count) / total,
    })),
    effectiveAttackMacros: total ? Math.exp(entropy) : 0,
  };
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const script = args.scriptId ? godOpponent(args.scriptId) : null;
  if (script && args.opponent !== 'lua') throw new Error('--script-id requires a Lua opponent');
  const policy = await loadModel(args.model);
  const featureVersion = policy.featureVersion ?? 1;
  const isMacro = policy.arch === 'gru_macro';
  const combatStats = isMacro || args.combatStats;
  const actionRepeat = args.actionRepeat ?? (isMacro ? 1 : policy.actionRepeat);
  if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
    throw new Error('--action-repeat must be a positive integer');
  }
  const oppPolicy = args.opponent === 'lua' ? null : await loadModel(args.opponent);
  const p1Char = policy.charId ?? 5;
  if (args.p1Char !== undefined && args.p1Char !== p1Char) {
    throw Error(`--p1-char ${args.p1Char} does not match model character ${p1Char}`);
  }
  const oppChar = oppPolicy?.charId ?? script?.charId ?? 5;
  const opponent = oppPolicy ? portablePath(args.opponent) : (script?.id ?? 'lua');
  const opponentType = oppPolicy ? 'neural' : 'lua';
  const opponentLabel = oppPolicy
    ? oppPolicy.version
    : (script?.id ?? `2025 Lua Youmu (${args.difficulty})`);
  const hpLabel = oppPolicy ? 'P2' : 'Lua';
  const data = await loadMatchData(p1Char, oppChar);
  const decks = evaluationDecks(data, policy, args, script, oppPolicy).map((deck) => [...deck]);
  // 完整比赛复用回放导出的 simulate；每场沿用选定牌组，以递增种子构造录像头。下方另有按帧数运行的评测循环。
  if (args.mode === 'full-match') {
    const neutral = args.neutral ? await import('./neutral.ts') : null;
    const measureNeutral = neutral?.measureNeutral;
    const matchResults: (Parameters<typeof spiritSummary>[0][number] & Record<string, any>)[] = [];
    for (let i = 0; i < args.matches; i++) {
      const seed = args.seed + i;
      const replay = {
        player1: playerMetadata(decks[0], 0, p1Char),
        player2: playerMetadata(decks[1], 1, oppChar),
        postPlayer: 1,
        stageId: 14,
        musicId: 43,
        randomSeed: seed >>> 0,
      };
      const { inputPairs, hashes, ...result } = await simulate(
        { ...args, seed, combatStats: true },
        replay,
        data,
        policy,
        oppPolicy,
      );
      if (result.stop !== 'match-complete')
        throw Error('Incomplete BO3 at seed ' + seed + ': ' + result.stop);
      const score = result.rounds.at(-1)?.score;
      if (!score || !hasSpiritCounts(result)) throw Error('Missing round metrics');
      const neutralCounts = measureNeutral?.(
        {
          ...replay,
          frameCount: inputPairs.length,
          player1: { ...replay.player1, inputWords: inputPairs.map((pair) => pair[0]) },
          player2: { ...replay.player2, inputWords: inputPairs.map((pair) => pair[1]) },
        },
        data,
        [0],
        args.projectileNeutral,
      );
      const wins = score[0];
      matchResults.push({
        ...result,
        seed,
        win: wins >= 2,
        dmgDealt: result.rounds.reduce((s: number, r) => s + 10000 - r.p2Hp, 0),
        dmgTaken: result.rounds.reduce((s: number, r) => s + 10000 - r.p1Hp, 0),
        ...(neutralCounts ? { neutralCounts } : {}),
        ...(args.recordInputs ? { inputPairs } : {}),
      });
      console.log('BO3', seed, score.join('-'), JSON.stringify(result.activity));
    }
    const sum = (f: (...args: any[]) => any) => matchResults.reduce((s, r) => s + f(r), 0);
    const guardContacts = [0, 1].map((i) => sum((r) => r.guardContacts[i]));
    const economy = spiritSummary(matchResults);
    const { fightingFrames } = economy;
    const summary: Record<string, any> = {
      mode: 'bo3',
      youmuPlannerMode: args.youmuPlannerMode,
      opponentPlannerMode: args.opponentPlannerMode,
      model: portablePath(args.model),
      opponent,
      p1Char,
      oppChar,
      ...(policy.v4 || policy.v5
        ? {
            featureVersion,
            macroSchema: policy.macroSchema,
            myonDeliveryGate: policy.myonDeliveryGate,
          }
        : {}),
      difficulty: oppPolicy ? null : args.difficulty,
      deckMode: args.deck,
      decks,
      matches: args.matches,
      completeMatches: matchResults.length,
      wins: sum((r) => Number(r.win)),
      seed: args.seed,
      temp: args.temp,
      oppTemp: args.oppTemp,
      oppBtnTemp: args.oppBtnTemp,
      maxFramesPerRound: args.maxFrames,
      btnTemp: args.btnTemp,
      matchFrameLimit: args.matchFrameLimit,
      avgDmgDealt: sum((r) => r.dmgDealt) / args.matches,
      avgDmgTaken: sum((r) => r.dmgTaken) / args.matches,
      opponentBlocks: guardContacts[1],
      guardContacts,
      guardsPer1kFightingFrames: fightingFrames
        ? guardContacts.map((n) => (1000 * n) / fightingFrames)
        : [null, null],
      p2Spirit: spiritSummary(matchResults.map((r) => r.p2Spirit)),
      ...economy,
      matchResults,
    };
    if (p1Char === 13 && args.audit) {
      summary.iku4aStarts = sum((r) => r.combatAudit.normals[330]);
      summary.iku4aStartsPer1kFightingFrames = fightingFrames
        ? (1000 * summary.iku4aStarts) / fightingFrames
        : null;
    }
    if (isMacro) {
      const names = policy.macroRuntime.MACRO_NAMES;
      Object.assign(
        summary,
        attackConcentration(
          Object.fromEntries(
            names.map((name: string, i: number) => [name, sum((r) => r.macroCounts[i])]),
          ),
          sum((r) => r.attackCards),
          names,
        ),
      );
    }
    await mkdir(dirname(args.out), { recursive: true });
    await writeFile(args.out, JSON.stringify(summary, null, 2) + '\n');
    return;
  }

  const matchResults: (Parameters<typeof spiritSummary>[0][number] & Record<string, any>)[] = [];
  const totalActions = new Set<number>();
  const dirHist = new Array(9).fill(0);
  const btnHist = new Array(6).fill(0);
  const totalEntries: Record<string, any> = {};
  let totalEvalFrames = 0;
  const t0 = performance.now();

  for (let m = 0; m < args.matches; m++) {
    const seed = args.seed + m;
    let state = decks.some((deck) => deck.length)
      ? startYoumuDeckMatch(data, seed, {}, oppChar, decks, p1Char)
      : startMatch(data, p1Char, seed, 14, oppChar);
    const p1 = createAgent(policy, {
      ...args,
      side: 0,
      rng: makeRng(seed * 9973),
      actionRepeat,
      data,
    });
    const p2: Record<string, any> = oppPolicy
      ? createAgent(oppPolicy, {
          side: 1,
          youmuPlannerMode: args.youmuPlannerMode,
          opponentPlannerMode: args.opponentPlannerMode,
          rng: makeRng(seed * 1315423911),
          temp: args.oppTemp,
          btnTemp: args.oppBtnTemp,
          data,
        })
      : args.scriptId
        ? await loadGodDriver(data, args.scriptId, { seed, side: 1 })
        : await loadYoumuDriver(data, { seed, difficulty: args.difficulty, side: 1 });

    const economy = spiritObserver([0]);
    let hits = hitHistory(state);
    const matchActions = new Set<number>();
    const matchEntries: Record<string, any> = {};
    let frames = 0;
    let twoCStarts = 0;
    let twoCTo623C = 0;
    let twoCToJump = 0;
    while (state.matchState === fighting && frames < args.maxFrames) {
      const p1Word = p1.word(state, frames, hits);
      const p2Word = oppPolicy ? p2.word(state, frames, hits) : p2.word(state);
      matchActions.add(p1.selfAction);
      totalActions.add(p1.selfAction);
      for (let b = 0; b < 6; b++) btnHist[b] += (p1.buttons6 >> b) & 1;
      dirHist[p1.dir9] += 1;

      economy.before(state);
      const tick = advanceWithEvents(advance, state, p1Word, p2Word, data, economy);
      state = tick.state;
      hits = hitHistory(state, hits, tick.events);
      economy.after(state);
      const nextAction = state.players[0].actionId;
      if (combatStats && nextAction !== p1.selfAction) {
        matchEntries[nextAction] = (matchEntries[nextAction] ?? 0) + 1;
        totalEntries[nextAction] = (totalEntries[nextAction] ?? 0) + 1;
        matchActions.add(nextAction);
        totalActions.add(nextAction);
      }
      // Youmu 2C and the three possible 623C skill variants.
      if (nextAction === 412 && p1.selfAction !== 412) twoCStarts++;
      if (p1.selfAction === 412 && [521, 526, 531].includes(nextAction)) twoCTo623C++;
      if (p1.selfAction === 412 && nextAction >= 208 && nextAction <= 210) twoCToJump++;
      frames += 1;
      totalEvalFrames += 1;
    }

    if (p2.errors?.length) throw new Error(p2.errors.join('\n'));
    const p1Hp = state.players[0].hp;
    const p2Hp = state.players[1].hp;
    const dmgDealt = 10000 - p2Hp;
    const dmgTaken = 10000 - p1Hp;
    const winner = matchWinner(p1Hp, p2Hp, opponentType);
    matchResults.push({
      seed,
      frames,
      ...spiritSummary([economy.counts]),
      p1Hp,
      p2Hp,
      dmgDealt,
      dmgTaken,
      score: state.players.map((p) => p.score),
      winner,
      endedByKo: p1Hp === 0 || p2Hp === 0,
      twoCStarts,
      twoCTo623C,
      twoCToJump,
      distinctActions: matchActions.size,
      actionsSample: [...matchActions].sort((a, b) => a - b).slice(0, 20),
      ...(combatStats
        ? {
            specialEntries: specialEntries(matchEntries),
            spellEntries: selectEntries(matchEntries, SPELLS),
            borderEscapeEntries: selectEntries(matchEntries, BORDER_ESCAPES),
            ukemiEntries: selectEntries(matchEntries, UKEMI),
            actionEntries: matchEntries,
          }
        : {}),
      ...(isMacro
        ? {
            macroDecisions: p1.macroDecisions,
            macroChoices: Array.from(p1.macroCounts),
            attackCardChoices: p1.attackCardChoices,
            cancelDelayChoices: Array.from(p1.cancelDelayCounts),
            multiCancelDelayChoices: Array.from(p1.multiCancelDelayCounts),
          }
        : {}),
    });
    console.log(
      `Match ${m + 1}/${args.matches} (seed=${seed}): frames=${frames} | P1_HP=${p1Hp} vs ${hpLabel}_HP=${p2Hp} | dealt=${dmgDealt} taken=${dmgTaken} | actions=${matchActions.size} | ${winner}`,
    );
  }

  const elapsedMs = performance.now() - t0;
  const avgP1Hp = Math.round(matchResults.reduce((s, r) => s + r.p1Hp, 0) / matchResults.length);
  const avgP2Hp = Math.round(matchResults.reduce((s, r) => s + r.p2Hp, 0) / matchResults.length);
  const avgDmgDealt = Math.round(
    matchResults.reduce((s, r) => s + r.dmgDealt, 0) / matchResults.length,
  );
  const avgDmgTaken = Math.round(
    matchResults.reduce((s, r) => s + r.dmgTaken, 0) / matchResults.length,
  );
  const wins = matchResults.filter((r) => r.winner === 'neural_p1').length;
  const btnRates = Object.fromEntries(
    BUTTON_NAMES.map((n, i) => [n, Number((btnHist[i] / totalEvalFrames).toFixed(4))]),
  );
  const dirRates = Object.fromEntries(
    DIR9_NAMES.map((n, i) => [n, Number((dirHist[i] / totalEvalFrames).toFixed(4))]),
  );

  const summary: Record<string, any> = {
    model: portablePath(args.model),
    opponent,
    difficulty: oppPolicy ? null : args.difficulty,
    version: policy.version,
    youmuPlannerMode: args.youmuPlannerMode,
    opponentPlannerMode: args.opponentPlannerMode,
    featureVersion,
    ...(policy.v3 || policy.v4 || policy.v5
      ? { macroSchema: policy.macroSchema, myonDeliveryGate: policy.myonDeliveryGate }
      : {}),
    deckMode: args.p1Deck !== undefined ? 'custom' : decks[0].length ? 'default' : 'empty',
    decks,
    delayFrames: policy.delay,
    maskPrevInput: policy.maskPrevInput,
    actionRepeat,
    temp: args.temp,
    sampleBtns: args.sampleBtns,
    btnTemp: args.btnTemp,
    btnThresh: args.btnThresh,
    matches: matchResults.length,
    totalFrames: totalEvalFrames,
    ...spiritSummary(matchResults),
    elapsedMs: Math.round(elapsedMs),
    evalFps: Math.round(totalEvalFrames / (elapsedMs / 1000)),
    wins,
    avgP1Hp,
    avgP2Hp,
    avgDmgDealt,
    avgDmgTaken,
    totalDistinctActions: totalActions.size,
    btnRates,
    dirRates,
    ...(combatStats
      ? {
          avgNetDamage: Math.round(
            matchResults.reduce((s, r) => s + r.dmgDealt - r.dmgTaken, 0) / matchResults.length,
          ),
          koDealt: matchResults.filter((r) => r.p2Hp === 0).length,
          koTaken: matchResults.filter((r) => r.p1Hp === 0).length,
          distinctActionIds: [...totalActions].sort((a, b) => a - b),
          specialEntries: specialEntries(totalEntries),
          spellEntries: selectEntries(totalEntries, SPELLS),
          borderEscapeEntries: selectEntries(totalEntries, BORDER_ESCAPES),
          ukemiEntries: selectEntries(totalEntries, UKEMI),
          twoCStarts: matchResults.reduce((s, r) => s + r.twoCStarts, 0),
          twoCTo623C: matchResults.reduce((s, r) => s + r.twoCTo623C, 0),
          twoCToJump: matchResults.reduce((s, r) => s + r.twoCToJump, 0),
        }
      : {}),
    ...(isMacro
      ? {
          arch: policy.arch,
          delayTemp: args.delayTemp ?? args.temp,
          macroDecisions: matchResults.reduce((s, r) => s + r.macroDecisions, 0),
          macroChoices: Object.fromEntries(
            policy.macroRuntime.MACRO_NAMES.map((name: string, id: number) => [
              name,
              matchResults.reduce((total, match) => total + match.macroChoices[id], 0),
            ]),
          ),
          ...Object.fromEntries(
            ['cancelDelayChoices', 'multiCancelDelayChoices'].map((field) => [
              field,
              Object.fromEntries(
                policy.macroRuntime.DELAY_BUCKETS.map((delay: number, i: number) => [
                  delay,
                  matchResults.reduce((sum, match) => sum + match[field][i], 0),
                ]),
              ),
            ]),
          ),
        }
      : {}),
    matchResults,
  };

  if (isMacro) {
    summary.distinctMacros = Object.values(summary.macroChoices).filter(Boolean).length;
    const attackCards = matchResults.reduce((sum, r) => sum + r.attackCardChoices, 0);
    Object.assign(
      summary,
      attackConcentration(summary.macroChoices, attackCards, policy.macroRuntime.MACRO_NAMES),
    );
    const top = summary.top5AttackMacros.map(
      (m: Record<string, any>) => m.name + ' ' + m.percent.toFixed(1) + '%',
    );
    console.log(
      `Distinct macros: ${summary.distinctMacros} | top5AttackShare=${summary.top5AttackShare.toFixed(4)} | effectiveAttackMacros=${summary.effectiveAttackMacros.toFixed(2)} | top5AttackMacros=[${top.join(', ')}]`,
    );
  }
  await mkdir(dirname(args.out), { recursive: true });
  await writeFile(args.out, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(
    `\n=== ARENA SUMMARY (${policy.version} [${policy.delay}f delay] vs ${opponentLabel}) ===`,
  );
  console.log(
    `Wins: ${wins}/${matchResults.length} | Avg HP: Neural=${avgP1Hp} vs ${hpLabel}=${avgP2Hp} | Avg Dmg Dealt=${avgDmgDealt}, Taken=${avgDmgTaken}`,
  );
  console.log(`Distinct actions executed: ${totalActions.size} | Button press rates:`, btnRates);
  const pct = (share: any) => (share === null ? '—' : (100 * share).toFixed(2) + '%');
  console.log(
    `Spirit: lowSpiritShare=${pct(summary.lowSpiritShare)} zeroSpiritShare=${pct(summary.zeroSpiritShare)} flightFrameShare=${pct(summary.flightFrameShare)} flightSpiritSpent=${summary.flightSpiritSpent} (${summary.flightSpiritSpentPerMatch?.toFixed(2) ?? '—'}/match) selfGuardCrushes=${summary.selfGuardCrushes}`,
  );
  console.log(`Saved: ${portablePath(args.out)}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
