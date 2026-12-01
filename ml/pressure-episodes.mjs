import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { godOpponent } from '../battle/god-ai.mjs';
import { loadTrainingPool } from '../analysis/pressure/training-snapshot-pool.mjs';
import { makeRng } from './policy-runtime.mjs';
import { specialistProfiles } from './specialist-drill.mjs';

// Adjacent rollout seeds should sample unrelated first draws from xorshift.
export function episodeRng(seed, stream) {
  return makeRng(createHash('sha256').update(stream + '/' + seed).digest().readUInt32LE());
}

export function createEpisodeSampler(mirrorOnly, generic=false, loadPool=loadTrainingPool) {
  const defaults = mirrorOnly ? [5] : Array.from({length:20}, (_,i) => i);
  const pools = new Map();
  return async config => {
    if ([config.specialistPool,config.comboPool,config.snapshotPool,config.grpoPool].filter(Boolean).length>1) throw Error('Choose one reset pool per episode');
    if (config.grpoPool) {
      const path = resolve(config.grpoPool), key = 'grpo/' + path;
      if (!pools.has(key)) pools.set(key,await loadPool(path,{grpo:true}));
      const pool = pools.get(key), snapshot = pool.at?.(config.grpoIndex);
      if (!snapshot || snapshot.key.targetChar !== config.grpoChar) throw Error('GRPO anchor character mismatch');
      const {category, opponent:oppCharId} = snapshot.key;
      let opponent = {type:'always-tech', oppCharId};
      if (category === 'remilia_22b') opponent = {type:'remilia_22b', oppCharId};
      if (snapshot.key.targetChar !== 5) {
        if (!pool.opponentModel) throw Error('Rival GRPO pool must supply its Youmu policy');
        opponent = {type:'neural', oppCharId, modelPath:pool.opponentModel, name:'Youmu V4_3'};
      }
      return {opponent,snapshot};
    }
    const drill = config.comboPool || config.specialistPool;
    const opp = drill ? {type:config.comboPool?'always-tech':'specialist', oppCharId:config.opponent?.oppCharId} : {...config.opponent};
    if (!drill && config.scriptId !== undefined) opp.scriptId = config.scriptId;
    let allowed = config.oppChars ?? defaults;
    if (!Array.isArray(allowed) || !allowed.length || allowed.some(id => !defaults.includes(id))) {
      throw Error('Invalid worker oppChars');
    }
    const poolPath = config.specialistPool || config.comboPool || config.snapshotPool;
    let pool;
    if (poolPath) {
      const path = resolve(poolPath);
      const genericCombo = generic && !!config.comboPool;
      const cacheKey = (config.specialistPool?'specialist/':config.comboPool?'combo/':'pressure/') + path;
      if (!pools.has(cacheKey)) pools.set(cacheKey, await loadPool(path,
        {specialist:!!config.specialistPool,combo:!!config.comboPool,generic:genericCombo}));
      pool = pools.get(cacheKey);
      if (pool.at) throw Error('Use --grpo-pool for tagged grouped snapshots');
      allowed = allowed.filter(id => pool.groups.has(id));
    }
    const rng = episodeRng(config.seed,'snapshot');
    let char = config.oppCharId ?? opp.oppCharId;
    if (char === undefined) {
      if (opp.scriptId) char = godOpponent(opp.scriptId).charId;
      else if (opp.type === 'neural') char = 5;
      else if (config.oppChars || pool || opp.type === 'defense-sparring') {
        char = allowed[Math.floor(rng()*allowed.length)];
      } else char = 5;
    }
    if (!allowed.includes(char) || !generic && opp.type === 'neural' && opp.pool !== 'human-bc' && char !== 5) throw Error('Opponent outside configured pool');
    const snapshot=pool?.sample(char,rng);
    if (config.specialistPool) opp.type=specialistProfiles[snapshot.key.category];
    return {opponent:{...opp, oppCharId:char}, snapshot};
  };
}
