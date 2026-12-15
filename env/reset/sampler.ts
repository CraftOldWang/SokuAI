/**
 * 【env/ 对局编排层】为训练逐局抽取对手与起始场景。
 * 采样端提供种子和候选池，场景层负责读取并恢复所选快照。
 */

// 链路 4 · worker 的开局采样器。将 reset 配置解析成对手和可选快照；种子与用途名共同派生随机流。
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { godOpponent } from '../../agents/lua/god-ai.ts';
import { loadTrainingPool, poolFormat } from '../../scenarios/snapshots/index.ts';
import { makeRng } from '../../agents/random.ts';
import { specialistProfiles } from '../../scenarios/drills/index.ts';

import { youmuMatchScenario, type DeckPolicy } from '../../scenarios/decks/index.ts';
import type { SourceType } from '../../scenarios/snapshots/types.ts';
import type { SnapshotPool, PoolOptions } from '../../scenarios/snapshots/index.ts';
interface OpponentConfig {
  type?: string;
  oppCharId?: number;
  scriptId?: string;
  pool?: string;
  wakeupMix?: boolean;
  whiffPunish?: boolean;
  modelPath?: string;
  name?: string;
}
/** 把对手范围、专项池和可复现的固定索引放在同一份采样配置中。 */
export interface SamplingConfig extends OpponentConfig {
  seed: number;
  opponent?: OpponentConfig;
  oppChars?: number[];
  specialistPool?: string;
  comboPool?: string;
  snapshotPool?: string;
  grpoPool?: string;
  normalPoolSha256?: string;
  normalIndex?: number;
  normalChar?: number;
  grpoPoolSha256?: string;
  grpoIndex?: number;
  grpoChar?: number;
  comboPoolSha256?: string;
}
type Pool = Pick<SnapshotPool, 'groups' | 'format' | 'at' | 'sample' | 'opponentModel'>;
type Loader = (path: string, options: PoolOptions & { grpo?: boolean }) => Promise<Pool>;
// Adjacent rollout seeds should sample unrelated first draws from xorshift.
/** 从种子和用途名称派生独立随机流，让不同抽样步骤互不挤占序列。 */
export function episodeRng(seed: number, stream: string) {
  return makeRng(
    createHash('sha256')
      .update(stream + '/' + seed)
      .digest()
      .readUInt32LE(),
  );
}

/** 创建带池缓存的异步抽样器，mirrorOnly 限制默认角色范围。 */
export function createEpisodeSampler(
  mirrorOnly: boolean,
  generic = false,
  loadPool: Loader = loadTrainingPool,
) {
  const defaults = mirrorOnly ? [5] : Array.from({ length: 20 }, (_, i) => i);
  const pools = new Map<string, Pool>();
  return async (config: SamplingConfig) => {
    if (
      [config.specialistPool, config.comboPool, config.snapshotPool, config.grpoPool].filter(
        Boolean,
      ).length > 1
    )
      throw Error('Choose one reset pool per episode');
    if (config.normalPoolSha256 !== undefined || config.normalIndex !== undefined) {
      if (
        !generic ||
        config.normalIndex === undefined ||
        !config.normalPoolSha256 ||
        !config.snapshotPool ||
        !/^[a-f0-9]{64}$/.test(config.normalPoolSha256) ||
        !Number.isInteger(config.normalIndex) ||
        config.normalIndex < 0
      )
        throw Error('Expected a verified generic normal snapshot reset');
      const path = resolve(config.snapshotPool),
        options = { normal: true, verifiedSha256: config.normalPoolSha256 };
      const cacheKey = JSON.stringify(['normal', path, options.verifiedSha256]);
      if (!pools.has(cacheKey)) pools.set(cacheKey, await loadPool(path, options));
      const snapshot = pools.get(cacheKey)!.at(config.normalIndex);
      if (
        snapshot.key.targetChar !== config.normalChar ||
        snapshot.key.opponent !== config.opponent?.oppCharId ||
        (config.oppChars && !config.oppChars.includes(snapshot.key.opponent))
      )
        throw Error('Normal snapshot matchup mismatch');
      return { opponent: { ...config.opponent }, snapshot };
    }
    // GRPO 用指定索引取同一锚点，按角色和快照标签选陪练，使组内轨迹共享起点。
    if (config.grpoPool) {
      const path = resolve(config.grpoPool),
        key = JSON.stringify(['grpo', path, config.grpoPoolSha256]);
      const verifiedSha256 = config.grpoPoolSha256;
      if (!pools.has(key)) pools.set(key, await loadPool(path, { grpo: true, verifiedSha256 }));
      const pool = pools.get(key)!,
        snapshot = pool.format === poolFormat ? undefined : pool.at?.(config.grpoIndex!);
      if (!snapshot || snapshot.key.targetChar !== config.grpoChar)
        throw Error('GRPO anchor character mismatch');
      const { category, opponent: oppCharId } = snapshot.key;
      let opponent: OpponentConfig = { type: 'always-tech', oppCharId };
      if (snapshot.key.tag === 'post_guard_28' || snapshot.key.tag === 'post_guard_2dd')
        opponent = { type: 'masher', oppCharId };
      if (snapshot.key.tag === 'blocked_623c') opponent = { type: 'patient_punisher', oppCharId };
      if (category === 'remilia_22b') opponent = { type: 'remilia_22b', oppCharId };
      if (snapshot.key.tag === 'okizeme')
        opponent = {
          type: 'defense-sparring',
          oppCharId,
          wakeupMix: true,
          whiffPunish: config.whiffPunish,
        };
      if (snapshot.key.targetChar !== 5) {
        if (!pool.opponentModel) throw Error('Rival GRPO pool must supply its Youmu policy');
        opponent = { type: 'neural', oppCharId, modelPath: pool.opponentModel, name: 'Youmu V4_3' };
      }
      return { opponent, snapshot };
    }
    const drill = config.comboPool || config.specialistPool;
    const opp: OpponentConfig = drill
      ? {
          type: config.comboPool ? 'always-tech' : 'specialist',
          oppCharId: config.opponent?.oppCharId,
        }
      : { ...config.opponent };
    if (!drill && config.scriptId !== undefined) opp.scriptId = config.scriptId;
    let allowed = config.oppChars ?? defaults;
    if (
      !Array.isArray(allowed) ||
      !allowed.length ||
      allowed.some((id) => !defaults.includes(id))
    ) {
      throw Error('Invalid worker oppChars');
    }
    const poolPath = config.specialistPool || config.comboPool || config.snapshotPool;
    let pool;
    if (poolPath) {
      const path = resolve(poolPath);
      const genericCombo = generic && !!config.comboPool;
      const verifiedSha256 = config.comboPool ? config.comboPoolSha256 : undefined;
      const cacheKey = JSON.stringify([
        config.specialistPool ? 'specialist' : config.comboPool ? 'combo' : 'pressure',
        path,
        verifiedSha256,
      ]);
      if (!pools.has(cacheKey))
        pools.set(
          cacheKey,
          await loadPool(path, {
            specialist: !!config.specialistPool,
            combo: !!config.comboPool,
            generic: genericCombo,
            verifiedSha256,
          }),
        );
      pool = pools.get(cacheKey)!;
      allowed = allowed.filter((id) => pool!.groups.has(id));
    }
    const rng = episodeRng(config.seed, 'snapshot');
    let char = config.oppCharId ?? opp.oppCharId;
    if (char === undefined) {
      if (opp.scriptId) char = godOpponent(opp.scriptId).charId;
      else if (opp.type === 'neural') char = 5;
      else if (config.oppChars || pool || opp.type === 'defense-sparring') {
        char = allowed[Math.floor(rng() * allowed.length)];
      } else char = 5;
    }
    if (
      !allowed.includes(char) ||
      (!generic && opp.type === 'neural' && opp.pool !== 'human-bc' && char !== 5)
    )
      throw Error('Opponent outside configured pool');
    const snapshot = pool?.sample(char, rng);
    if (
      pool?.at &&
      pool.format !== poolFormat &&
      !(config.snapshotPool && snapshot?.key.tag === 'okizeme')
    ) {
      throw Error('Use --grpo-pool for tagged grouped snapshots');
    }
    if (config.specialistPool) {
      const profiles: Readonly<Record<string, string>> = specialistProfiles;
      opp.type = profiles[snapshot!.key.category];
    }
    if (snapshot?.key.tag === 'okizeme')
      return {
        opponent: {
          type: 'defense-sparring',
          oppCharId: char,
          wakeupMix: true,
          whiffPunish: config.whiffPunish,
        },
        snapshot,
      };
    if (opp.type === 'defense-sparring' && (config.wakeupMix || config.whiffPunish)) {
      Object.assign(opp, { wakeupMix: config.wakeupMix, whiffPunish: config.whiffPunish });
    }
    return { opponent: { ...opp, oppCharId: char }, snapshot };
  };
}

/** 课程传递原池索引。恢复时 codec 再核对实际角色、席位和来源。 */
export function createTrainingSampler(
  deckPolicy: Exclude<DeckPolicy, 'empty'>,
  pool?: Pick<SnapshotPool, 'rows' | 'at' | 'sample' | 'targetChar'>,
  sourceType?: SourceType,
  learnerChar = 5,
  bothSides = false,
) {
  const indices = pool?.rows.flatMap((row, i) => (row.sourceType === sourceType ? [i] : []));
  if (indices && !indices.length) throw Error('No matching sourceType');
  return (seed: number, anchor?: string | null, neural = false, opponentChar = 5) => {
    if (!pool || !indices) {
      if (anchor != null) throw Error('Snapshot anchor requires a pool');
      const scenario = youmuMatchScenario(deckPolicy, neural, opponentChar, learnerChar);
      // 仅交换新开局。席位按种子单独派生，牌组随角色一起交换。
      if (bothSides && episodeRng(seed, 'league-seat')() < 0.5) {
        const characters = [opponentChar, learnerChar] as const;
        const reversed = {
          ...scenario,
          characters,
          p1Deck: scenario.p2Deck,
          p2Deck: scenario.p1Deck,
          p1DeckId: scenario.p2DeckId,
          p2DeckId: scenario.p1DeckId,
        };
        return {
          characters,
          side: 1 as const,
          reset: { kind: 'match' as const, seed, side: 1 as const, scenario: reversed },
        };
      }
      return {
        characters: scenario.characters,
        side: 0 as const,
        reset: { kind: 'match' as const, seed, scenario },
      };
    }
    const index =
      anchor == null
        ? indices[Math.floor(episodeRng(seed, 'snapshot')() * indices.length)]
        : Number(anchor);
    const row = pool.rows[index];
    if (!row || !Number.isSafeInteger(index) || (anchor != null && String(index) !== anchor))
      throw Error('Invalid snapshot index');
    if (row.sourceType !== sourceType) throw Error('Snapshot sourceType mismatch');
    const target = pool.targetChar ?? row.targetChar ?? 5;
    const characters: [number, number] =
      row.side === 0 ? [target, row.opponent] : [row.opponent, target];
    return {
      characters,
      side: row.side,
      reset: { kind: 'snapshot' as const, seed, pool, index, side: row.side },
    };
  };
}
