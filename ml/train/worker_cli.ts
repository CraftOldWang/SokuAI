/**
 * 【ml/train/ 采样入口】把训练奖励、场景和对手注入常驻决策环境。
 * 常驻模式只传协议包，清单模式单独输出快照来源与行号。
 */
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { loadMatchData } from '../../battle/engine.ts';
import { createGodAgent, trainingOpponents } from '../../agents/lua/index.ts';
import { createLayout } from '../../features/index.ts';
import type { PlannerMode } from '../../agents/neural/macro-controller.ts';
import {
  inputPath,
  readJson,
  sha256,
  snapshotSource,
} from '../../scenarios/snapshots/provenance.ts';
import { sourceTypes, type LegacyRow } from '../../scenarios/snapshots/types.ts';
import { loadTrainingPool } from '../../scenarios/snapshots/pool.ts';
import {
  MacroEnv,
  WorkerRuntime,
  buildOpponent,
  buildFrozenOpponent,
  serveWorker,
  type EpisodeSpec,
  type StepTiming,
  createTrainingSampler,
} from '../../env/index.ts';
import { rewardFromRecipe } from './rewards/index.ts';
import { loadFrozenTactic } from '../../env/tactics.ts';

type LeagueMember = {
  path: string;
  charId: number;
  role: string;
  temperature: number;
  delayTemperature?: number | null;
  deck?: number[] | null;
  plannerMode?: PlannerMode | null;
};

/** 从对局配置解析对手，神经对手使用独立的推理状态。 */
async function opponentFor(
  { opponent, difficulty }: EpisodeSpec,
  temperature: number,
  profiler: StepTiming,
  opponentPlannerMode: PlannerMode,
  youmuPlannerMode: PlannerMode,
  luaCharacter = 5,
) {
  if (opponent === 'lua') {
    const level = difficulty ?? 'normal';
    if (
      level !== 'easy' &&
      level !== 'normal' &&
      level !== 'hard' &&
      level !== 'super' &&
      level !== 'human'
    )
      throw Error('Invalid Lua difficulty');
    if (luaCharacter !== 5) {
      const entry = trainingOpponents.find(
        (o) => o.charId === luaCharacter && o.id.endsWith('_main'),
      );
      if (!entry) throw Error('Missing Lua script for snapshot character ' + luaCharacter);
      return { opponent: await createGodAgent(entry.id, { difficulty: level }) };
    }
    return { opponent: await buildOpponent({ type: 'lua', difficulty: level }) };
  }
  if (opponent === 'scripted' || opponent === 'masher')
    return { opponent: await buildOpponent({ type: 'scripted', profile: 'masher' }) };
  if (opponent === 'always-tech' || opponent === 'patient_punisher' || opponent === 'iron_turtle')
    return { opponent: await buildOpponent({ type: 'scripted', profile: opponent }) };
  const path = opponent === 'neural' ? difficulty : opponent.replace(/^neural:/, '');
  if (!path?.endsWith('.json')) throw Error('Unknown opponent');
  return buildFrozenOpponent(inputPath(path), {
    temperature,
    profiler,
    opponentPlannerMode,
    youmuPlannerMode,
  });
}

/** 同一进程共享只读战斗数据和快照池，各环境独立持有计分和循环状态。 */
async function main() {
  const { values } = parseArgs({
    options: {
      'worker-id': { type: 'string' },
      'learner-char': { type: 'string', default: '5' },
      'macro-mode': { type: 'string', default: 'youmu' },
      blocks: { type: 'string' },
      rewards: { type: 'string' },
      'basic-hold-cadence': { type: 'string' },
      'hold-cadence': { type: 'string' },
      'cycle-head': { type: 'boolean' },
      'unmask-primary': { type: 'boolean' },
      'league-members': { type: 'string' },
      'league-both-sides': { type: 'boolean' },
      'damage-taken-weight': { type: 'string' },
      gamma: { type: 'string' },
      horizon: { type: 'string' },
      'reset-on-round': { type: 'string' },
      'external-reset': { type: 'boolean' },
      'observe-forced': { type: 'string' },
      snapshots: { type: 'string' },
      'snapshot-metadata': { type: 'boolean' },
      'snapshot-lua-fallback': { type: 'boolean' },
      'opponent-temperature': { type: 'string', default: '0.55' },
      'opponent-planner-mode': { type: 'string', default: 'forecast' },
      'youmu-planner-mode': { type: 'string', default: 'forecast' },
      'opponent-paths': { type: 'string' },
      'snapshot-category': { type: 'string' },
      'snapshot-max-frames': { type: 'string' },
      'snapshot-sha256': { type: 'string' },
      'source-type': { type: 'string' },
      'deck-policy': { type: 'string' },
    },
  });
  const opponentPlannerMode = values['opponent-planner-mode'];
  const profiles: Record<string, LeagueMember> = JSON.parse(values['league-members'] ?? '{}');
  const tactics = new Map<string, Awaited<ReturnType<typeof loadFrozenTactic>>>();
  for (const [name, entry] of Object.entries(profiles)) {
    if (
      !entry.path?.endsWith('.json') ||
      !Number.isInteger(entry.charId) ||
      entry.charId < 0 ||
      entry.charId > 19 ||
      ![entry.temperature, entry.delayTemperature ?? entry.temperature].every(
        (x) => Number.isFinite(x) && x >= 0,
      ) ||
      !['static', 'forecast'].includes(entry.plannerMode ?? 'forecast')
    )
      throw Error('Invalid league member');
    if (entry.path.endsWith('.tactic.json')) {
      if (
        entry.role !== 'exploiter' ||
        entry.temperature !== 0 ||
        entry.delayTemperature != null ||
        entry.deck != null ||
        entry.plannerMode != null
      )
        throw Error('Unexpected tactic overrides');
      tactics.set(name, await loadFrozenTactic(entry.path));
    }
  }
  const learnerChar = Number(values['learner-char']);
  const macroMode = values['macro-mode'];
  if (
    !Number.isInteger(learnerChar) ||
    learnerChar < 0 ||
    learnerChar >= 20 ||
    (macroMode !== 'youmu' && macroMode !== 'generic') ||
    (macroMode === 'youmu' && learnerChar !== 5) ||
    (macroMode === 'generic' && values['cycle-head'])
  )
    throw Error('Invalid learner character or macro mode');
  if (opponentPlannerMode !== 'forecast' && opponentPlannerMode !== 'static')
    throw Error('Invalid opponent planner mode');
  const youmuPlannerMode = values['youmu-planner-mode'];
  if (youmuPlannerMode !== 'forecast' && youmuPlannerMode !== 'static')
    throw Error('Invalid Youmu planner mode');
  if (values['snapshot-metadata']) {
    const poolBytes = values.snapshots ? await readFile(inputPath(values.snapshots)) : null;
    const { snapshots, targetChar } = poolBytes
      ? (JSON.parse(poolBytes.toString('utf8')) as { snapshots: LegacyRow[]; targetChar?: number })
      : { snapshots: [], targetChar: undefined };
    const poolSha = poolBytes ? sha256(poolBytes) : '';
    const characters: Record<string, number> = {};
    const blockCounts: Record<string, number> = {};
    for (const path of JSON.parse(values['opponent-paths'] ?? '[]') as string[]) {
      const model = await readJson<{
        recipe?: { blockIds?: string[]; charId?: number; macroMode?: string };
        charId?: number;
      }>(path);
      if (model.recipe?.macroMode === 'generic' && model.recipe.charId === undefined)
        throw Error('Missing opponent character');
      const id = model.recipe ? (model.recipe.charId ?? 5) : (model.charId ?? 5);
      if (!Number.isInteger(id) || id < 0 || id >= 20) throw Error('Invalid opponent character');
      characters[path] = id;
      blockCounts[path] = model.recipe?.blockIds?.length ?? 0;
    }
    const rows = snapshots.map((row, i) => ({
      id: String(i),
      sourceType: snapshotSource(row),
      category: row.category,
      targetChar: String(row.targetChar ?? targetChar ?? 5),
      opponent: String(row.opponent),
    }));
    process.stdout.write(JSON.stringify({ rows, characters, blockCounts, poolSha }));
    return;
  }
  const deckPolicy = values['deck-policy'];
  if (
    deckPolicy !== 'default' &&
    deckPolicy !== 'mainstream' &&
    deckPolicy !== 'modern' &&
    deckPolicy !== 'god'
  )
    throw Error('Invalid deck policy');
  function flag(value?: string) {
    if (value !== '0' && value !== '1') throw Error('Expected 0 or 1');
    return value === '1';
  }
  const temperature = Number(values['opponent-temperature']);
  if (!Number.isFinite(temperature) || temperature < 0) throw Error('Invalid opponent temperature');
  const id = Number(values['worker-id']),
    gamma = Number(values.gamma),
    horizon = Number(values.horizon),
    snapshotMaxFrames = Number(values['snapshot-max-frames'] ?? horizon);
  if (
    !Number.isInteger(id) ||
    id < 0 ||
    id > 0xffffffff ||
    !(gamma >= 0 && gamma <= 1) ||
    !Number.isSafeInteger(horizon) ||
    horizon < 1 ||
    !Number.isSafeInteger(snapshotMaxFrames) ||
    snapshotMaxFrames < 1
  )
    throw Error('Invalid worker options');
  const layout = createLayout((values.blocks ?? '').split(','));
  const basicHoldCadence = Number(values['basic-hold-cadence'] ?? 1);
  const holdCadence = Number(values['hold-cadence'] ?? 4);
  if (holdCadence !== 4 && (macroMode !== 'generic' || holdCadence !== 1))
    throw Error('Invalid holdCadence');
  const damageTakenWeight = Number(values['damage-taken-weight'] ?? 1);
  if (!Number.isSafeInteger(basicHoldCadence) || basicHoldCadence < 1)
    throw RangeError('Invalid basicHoldCadence');
  if (!Number.isFinite(damageTakenWeight) || damageTakenWeight <= 0)
    throw RangeError('Invalid damageTakenWeight');
  const rewardTerms = (values.rewards ?? '').split(',').filter(Boolean);
  const semantics = {
    resetOnRound: flag(values['reset-on-round']),
    observeForcedSpan: flag(values['observe-forced']),
  };
  const pool = values.snapshots
    ? await loadTrainingPool(values.snapshots, {
        verifiedSha256: values['snapshot-sha256'],
      })
    : undefined;
  const sample = createTrainingSampler(
    deckPolicy,
    pool,
    sourceTypes.find((s) => s === values['source-type']),
    learnerChar,
  );
  const freshMatch = createTrainingSampler(
    deckPolicy,
    undefined,
    undefined,
    learnerChar,
    values['league-both-sides'],
  );
  const matches = new Map<string, ReturnType<typeof loadMatchData>>();
  const worker = new WorkerRuntime(id, new Map(), layout, semantics, undefined, async (spec) => {
    const timing = { advanceMs: 0, p1PlanMs: 0, p2MaskMs: 0, p2NnMs: 0 };
    const luaCharacter =
      values['snapshot-lua-fallback'] && spec.opponent === 'lua' && spec.anchor != null
        ? (pool?.rows[Number(spec.anchor)]?.opponent ?? 5)
        : 5;
    const profile = Object.hasOwn(profiles, spec.opponent) ? profiles[spec.opponent] : undefined;
    const script = tactics.get(spec.opponent);
    const rival = script
      ? script()
      : profile
        ? await buildFrozenOpponent(inputPath(profile.path), {
            temperature: profile.temperature,
            delayTemperature: profile.delayTemperature ?? profile.temperature,
            profiler: timing,
            opponentPlannerMode: profile.plannerMode ?? opponentPlannerMode,
            youmuPlannerMode,
          })
        : await opponentFor(
            spec,
            temperature,
            timing,
            opponentPlannerMode,
            youmuPlannerMode,
            luaCharacter,
          );
    const { opponent } = rival;
    const hasCharacter = 'charId' in rival;
    const charId = hasCharacter ? rival.charId : luaCharacter;
    if (profile && charId !== profile.charId) throw Error('League member character mismatch');
    // 空索引表示课程明确选择新开局，指定索引必须按原池行号成功恢复。
    const { reset, characters, side } =
      spec.anchor == null
        ? freshMatch(spec.seed, null, hasCharacter, charId)
        : sample(spec.seed, spec.anchor, hasCharacter, charId);
    if (reset.kind === 'match' && profile?.deck) {
      if (side === 0) reset.scenario.p2Deck = profile.deck;
      else reset.scenario.p1Deck = profile.deck;
    }
    if (reset.kind === 'snapshot') {
      const row = reset.pool.rows[reset.index];
      if (
        characters[side] !== learnerChar ||
        (row.targetChar ?? 5) !== learnerChar ||
        ((hasCharacter || spec.opponent === 'lua') && characters[1 - side] !== charId)
      )
        throw Error('Snapshot character mismatch');
      if (values['snapshot-category'] && values['snapshot-category'] !== row.category)
        throw Error('Snapshot category mismatch');
    }
    const key = characters.join(',');
    if (!matches.has(key)) matches.set(key, loadMatchData(characters));
    const data = await matches.get(key)!;
    const env = new MacroEnv({
      data,
      charId: learnerChar,
      macroMode,
      opponentPlannerMode,
      youmuPlannerMode,
      basicHoldCadence,
      holdCadence,
      cycleHead: values['cycle-head'] ?? false,
      unmaskPrimary: values['unmask-primary'],
      layout,
      semantics,
      gamma,
      horizon: reset.kind === 'snapshot' ? Math.min(snapshotMaxFrames, horizon) : horizon,
      emitForced: true,
      autoReset: !values['external-reset'],
      opponent,
      timing,
      profiledOpponent: hasCharacter && !script,
      retainFrames: false,
      rewards: [rewardFromRecipe({ rewardTerms, damageTakenWeight }, side)],
    });
    return { env, initial: env.reset(reset) };
  });
  await serveWorker(worker, process.stdin, async (reply) => {
    if (!process.stdout.write(reply)) await once(process.stdout, 'drain');
  });
}

console.log = console.info = console.warn = console.error;
await main();
