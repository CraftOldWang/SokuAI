/**
 * 【agents/neural/ 神经策略层】让不同格式的策略共用逐帧出招入口。
 * 对局驱动加载模型后，按模型类型连接特征、采样和宏执行器。
 */

import { obsDelayFrames, observationBuffer } from '../../features/obs-delay.ts';
import type { BattleState } from '../../battle/types.ts';
import type { MacroState } from '../../contracts/index.ts';
import type { PlannerMode } from './macro-controller.ts';
import {
  ENV_DIM_V2,
  GENERIC_MACRO_V3_SCHEMA,
  SELF_DIM_V2,
  decodeEgoAction,
  extractActionIds,
  extractActionMaskV2,
  extractEnvFeatures,
  extractEnvFeaturesV2,
  macroEnvFeatures,
  extractHandCardTokens,
  extractSelfFeatures,
  extractSelfFeaturesV2,
  writeSelfFeaturesV2,
  encodeEgoAction,
  toEgoWord,
} from '../../features/frame.ts';
import { sampleMasked } from '../random.ts';
import { loadPolicy, loadGRUPolicy, readModelSource, sampleDir } from './checkpoint.ts';
import { decodeMacroModel, type ModelSource } from './loader.ts';
import { recipeDriver, decisionCounters, type MacroCallbacks } from './recipe-driver.ts';
import * as vocabulary from '../../macro/vocabulary.ts';
import { isStaticForcedTick } from '../../macro/mechanics/generic.ts';
import { genericStaticMask } from '../../macro/planner/static/generic.ts';
import { planYoumuStaticFromState } from '../../macro/planner/static/youmu.ts';
export {
  loadPolicy,
  loadGRUPolicy,
  sampleDir,
  loadSharedModelSource,
  loadFlatGRUPolicy,
  readPolicyWeights,
} from './checkpoint.ts';
export { makeRng, sampleMasked } from '../random.ts';
/** 允许替换模型读取方式，读取后统一解码成策略。 */
export async function loadModel(path: string, readSource = readModelSource) {
  const model = await readSource(path);
  return decodeModel(model);
}

// 两类宏策略共享 GRU；macroMode 决定加载通用角色还是妖梦的特征扩展、合法掩码和逐帧执行器。
async function attachMacroRuntime(policy: Record<string, any>) {
  policy.macroRuntime = await import(
    policy.macroMode === 'generic' ? '../../features/generic.ts' : '../../features/youmu.ts'
  );
  return policy;
}

/** 根据模型结构选择推理实现，并带上动作重复设置。 */
export async function decodeModel(model: Record<string, any>) {
  if (model.arch === 'gru_macro' && model.recipe) {
    const source = model as ModelSource;
    // Validate the contract at load time. Each player owns its recurrent state.
    const backend = decodeMacroModel(source);
    return {
      arch: source.arch,
      source,
      charId: backend.options.charId ?? 5,
      version: model.version ?? 'recipe-v1',
      actionRepeat: 1,
      featureVersion: 1,
      macroMode: source.recipe.macroMode,
      obsDelayFrames: backend.options.obsDelayFrames,
      basicHoldCadence: backend.options.basicHoldCadence,
      macroRuntime: vocabulary,
      macroSchema: 'recipe-v1',
      delay: 0,
    };
  }
  if (model.arch === 'gru_macro') {
    if ((model.actionRepeat ?? 1) !== 1 || (model.delay ?? 0) !== 0)
      throw new Error('Macro policies require one engine tick per word and causal observations');
    const policy: Record<string, any> = loadGRUPolicy(model);
    return attachMacroRuntime({
      ...policy,
      actionRepeat: 1,
      actionableDecisions:
        model.actionableDecisions ??
        (policy.v3 || policy.v4 || policy.v5 || policy.macroMode === 'generic'),
      obsDelayFrames: obsDelayFrames(model.obsDelayFrames),
      holdCadence: model.holdCadence,
      skipForcedObservation: Boolean(model.skipForcedObservation),
    });
  }
  if (model.arch === 'youmu-2c-jump') {
    throw Error('Legacy 2C controller is archived');
  }
  const policy = model.arch === 'gru' ? loadGRUPolicy(model) : loadPolicy(model);
  return { ...policy, actionRepeat: model.actionRepeat ?? 1 };
}

export type OpponentPlannerMode = PlannerMode;

interface AgentOptions extends MacroCallbacks {
  side: import('../../battle/types.ts').Side;
  data: import('../../battle/types.ts').BattleData;
  rng: () => number;
  actionRepeat?: number;
  temp?: number;
  btnTemp?: number;
  delayTemp?: number;
  sampleBtns?: boolean;
  btnThresh?: number;
  advanceOptions?: object;
  profiler?: { p2MaskMs: number; p2NnMs: number };
  lazyMask?: boolean;
  defensePlanVersion?: number;
  opponentPlannerMode?: OpponentPlannerMode;
  youmuPlannerMode?: PlannerMode;
}
/** 把已加载的策略绑定到席位和随机源，返回按帧给出输入的玩家。 */
export function createAgent(
  policy: Record<string, any>,
  {
    side,
    rng,
    actionRepeat = policy.actionRepeat ?? 1,
    temp,
    btnTemp,
    delayTemp,
    sampleBtns = true,
    btnThresh = 0.5,
    data,
    advanceOptions,
    profiler,
    lazyMask = false,
    defensePlanVersion = policy.defensePlanVersion,
    opponentPlannerMode = 'forecast',
    youmuPlannerMode = 'forecast',
    onMacro,
    onMacroOutcome,
  }: AgentOptions,
) {
  if (!Number.isSafeInteger(actionRepeat) || actionRepeat < 1) {
    throw new Error('actionRepeat must be a positive integer');
  }
  if (opponentPlannerMode !== 'forecast' && opponentPlannerMode !== 'static')
    throw RangeError('Invalid opponent planner mode');
  if (youmuPlannerMode !== 'forecast' && youmuPlannerMode !== 'static')
    throw RangeError('Invalid Youmu planner mode');
  if (
    lazyMask &&
    (policy.arch !== 'gru_macro' || policy.macroMode !== 'generic' || !policy.macroMaskIndependent)
  ) {
    throw new Error('Lazy macro masks require a generic policy with mask-independent observations');
  }
  if (policy.arch === 'gru_macro') {
    if (actionRepeat !== 1) throw new Error('Macro policies require actionRepeat=1');
    if (policy.source)
      return recipeDriver(policy.source, {
        side,
        rng,
        data,
        temp,
        delayTemp,
        youmuPlannerMode,
        opponentPlannerMode,
        onMacro,
        onMacroOutcome,
        charId: policy.charId,
      });
    return createMacroAgent(policy, {
      side,
      rng,
      temp: temp ?? 0.5,
      delayTemp: delayTemp ?? temp ?? btnTemp ?? 0.5,
      data,
      advanceOptions,
      profiler,
      lazyMask,
      defensePlanVersion,
      staticGeneric:
        opponentPlannerMode === 'static' &&
        policy.macroMode === 'generic' &&
        policy.macroSchema === GENERIC_MACRO_V3_SCHEMA &&
        Number(policy.charId) !== 5,
      staticYoumu: youmuPlannerMode === 'static' && policy.macroMode !== 'generic',
      onMacro,
      onMacroOutcome,
    });
  }
  const selfHist: Float32Array[] = [];
  const envHist: Float32Array[] = [];
  const selfActHist: number[] = [];
  const oppActHist: number[] = [];
  let prevEgoWord = 0;
  let h = policy.hiddenDim === undefined ? null : new Float32Array(policy.hiddenDim);
  const envFeatures = policy.featureVersion === 2 ? extractEnvFeaturesV2 : extractEnvFeatures;
  const agent = {
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    ...decisionCounters(),
    /** 按策略节奏决定是否重新采样，返回当前世界方向的按键。 */
    word(state: BattleState, frame = 0) {
      const [selfAct, oppAct] = extractActionIds(state, side);
      agent.selfAction = selfAct;
      selfHist.push(
        policy.featureVersion === 2
          ? extractSelfFeaturesV2(state, side, data)
          : extractSelfFeatures(state, side, prevEgoWord, data),
      );
      envHist.push(envFeatures(state, side, data));
      selfActHist.push(selfAct);
      oppActHist.push(oppAct);

      if (frame % actionRepeat === 0) {
        const envFrame = Math.max(0, frame - policy.delay);
        const started = profiler ? performance.now() : 0;
        const result =
          h === null
            ? policy.forward(selfHist, envHist, selfActHist, oppActHist)
            : policy.forward(selfHist[frame], envHist[envFrame], selfAct, oppActHist[envFrame], h);
        if (profiler) profiler.p2NnMs += performance.now() - started;
        if (h !== null) h = result.hNext;
        const { dirLogits, btnLogits } = result;
        if (frame === 0 && (!Number.isFinite(dirLogits[0]) || !Number.isFinite(btnLogits[0]))) {
          throw new Error(`Non-finite logits for player ${side + 1} at frame 0`);
        }
        agent.dir9 = sampleDir(dirLogits, temp ?? 0, rng);
        agent.buttons6 = 0;
        for (let b = 0; b < 6; b++) {
          const prob = 1 / (1 + Math.exp(-btnLogits[b] / (btnTemp ?? 1)));
          if (sampleBtns ? rng() < prob : prob >= btnThresh) agent.buttons6 |= 1 << b;
        }
      }
      if (policy.useActionMask) agent.buttons6 &= extractActionMaskV2(state, side).btnMask;
      const { direction } = state.players[side];
      /** 按策略节奏决定是否重新采样，返回当前世界方向的按键。 */
      const word = decodeEgoAction(agent.dir9, agent.buttons6, direction);
      prevEgoWord = toEgoWord(word, direction);
      return word;
    },
  };
  return agent;
}

// 仅在合法项间采样：温度非正时选最高分，正温度时按温度缩放后的 softmax 抽样。
/** 按温度生成候选宏的尝试顺序，供策略按排名逐个检查是否合法。 */
export function createMacroRanking(count: number, temp: number, rng: () => number) {
  const order = Array.from({ length: count }, (_, i) => i);
  const scores = new Float64Array(count);
  const noise = new Float64Array(count);
  let logits: ArrayLike<number>;
  const compare = (a: number, b: number) => {
    if (scores[a] !== scores[b]) return scores[b] - scores[a];
    // Equal scores can also arise from overflow at very low temperatures.
    return logits[b] - logits[a] || noise[b] - noise[a] || a - b;
  };
  return (values: ArrayLike<number>) => {
    logits = values;
    for (let i = 0; i < count; i++) {
      const logit = logits[i];
      if (!Number.isFinite(logit)) throw new Error('Non-finite macro policy logits');
      if (temp > 0) {
        const u = Math.max(Number.EPSILON, Math.min(1 - Number.EPSILON, rng()));
        noise[i] = -Math.log(-Math.log(u));
        scores[i] = logit / temp + noise[i];
      } else scores[i] = logit;
    }
    return order.sort(compare);
  };
}

/** 按模型配置创建独立执行器，重复询问同一帧时复用按键。 */
function createMacroAgent(
  policy: Record<string, any>,
  {
    side,
    rng,
    temp,
    delayTemp,
    data,
    advanceOptions,
    profiler,
    lazyMask,
    defensePlanVersion,
    staticGeneric,
    staticYoumu,
    onMacro,
    onMacroOutcome,
  }: Record<string, any>,
) {
  const {
    createCancelClock,
    createMacroExecutor,
    extractMacroMasks,
    extractMacroExtraFeatures,
    hasMacroDecision,
    MACRO_COUNT,
    MACRO_EXTRA_DIM,
    DELAY_BUCKETS,
    isKnownForcedTick,
    createLazyPlanSession,
  } = policy.macroRuntime;
  const actionable = policy.actionableDecisions;
  const v4 = !!(policy.v4 || policy.v5);
  const v3 = policy.v3 || v4;
  const options = {
    defensePlanVersion,
    decisionPlans: staticYoumu ? undefined : policy.macroRuntime.createYoumuDecisionPlans?.(),
    youmuPlannerMode: staticYoumu ? 'static' : 'forecast',
    cancelContactAge: 0,
    data,
    charId: policy.charId,
    macroSchema: policy.macroSchema,
    actionable,
    advanceOptions,
    v3,
    v4,
    v5: policy.v5,
    myonDeliveryGate: policy.myonDeliveryGate,
    macroMask: new Uint8Array(MACRO_COUNT),
    delayMask: new Uint16Array(MACRO_COUNT),
  };
  const reportOutcome = onMacroOutcome
    ? (state: BattleState, outcome: MacroState) => onMacroOutcome(side, state, outcome)
    : undefined;
  const executorOptions = {
    ...options,
    side,
    exactHold: v3,
    holdCadence: policy.holdCadence,
    basicHoldCadence: policy.basicHoldCadence,
    interruptOnOpponentAction: obsDelayFrames(policy.obsDelayFrames) === 0,
    legacyActiveHold: policy.legacyActiveHold,
    plannerMode: staticGeneric || staticYoumu ? 'static' : 'forecast',
    onOutcome: reportOutcome,
  };
  let executor = createMacroExecutor(executorOptions);
  const history = observationBuffer(policy.obsDelayFrames);
  const clock = v3 && createCancelClock();
  let hidden = new Float32Array(policy.hiddenDim);
  const self = new Float32Array(policy.selfDim ?? SELF_DIM_V2 + MACRO_EXTRA_DIM);
  const selfBase = self.subarray(0, SELF_DIM_V2);
  const selfExtra = self.subarray(SELF_DIM_V2);
  const rankMacros = lazyMask && createMacroRanking(MACRO_COUNT, temp, rng);
  const lazyForecast = lazyMask && !staticGeneric;
  let previous: BattleState | undefined,
    previousFrame = -1,
    previousRound = -1,
    previousWord = 0,
    observingForced = false;
  const agent = {
    dir9: 0,
    buttons6: 0,
    selfAction: 0,
    ...decisionCounters(),
    /** 按策略节奏决定是否重新采样，返回当前世界方向的按键。 */
    word(state: BattleState) {
      if (
        state === previous &&
        state.frame === previousFrame &&
        state.currentRound === previousRound
      )
        return previousWord;
      if (previous && (state.currentRound !== previousRound || state.frame < previousFrame)) {
        if (reportOutcome && state.currentRound !== previousRound) executor.needsDecision(state);
        executor = createMacroExecutor(executorOptions);
        hidden.fill(0);
        observingForced = false;
      }
      const player = state.players[side];
      agent.selfAction = player.actionId;
      if (clock) options.cancelContactAge = clock(state, side);
      history?.push(state, undefined, options.cancelContactAge, executor.status());
      if (executor.needsDecision(state)) {
        let maskStart = profiler && performance.now();
        const knownForced =
          actionable &&
          (staticGeneric
            ? policy.skipForcedObservation && isStaticForcedTick(state, side, policy.charId)
            : isKnownForcedTick?.(state, side, policy.charId, data));
        // 跳过强制观察时，攻击硬直帧可先判断能否出招，再决定是否运行网络。
        using precheck =
          !knownForced &&
          lazyForecast &&
          actionable &&
          policy.skipForcedObservation &&
          (temp === 0 || (player.actionId >= 300 && player.actionId < 600))
            ? createLazyPlanSession(state, side, options)
            : undefined;
        const masks =
          knownForced || lazyForecast
            ? undefined
            : staticGeneric
              ? genericStaticMask(state, side, data)
              : staticYoumu
                ? planYoumuStaticFromState(state, side, data, options)
                : extractMacroMasks(state, side, options);
        let forced =
          knownForced ||
          (precheck && !precheck.hasDecision()) ||
          (!lazyForecast && actionable && !hasMacroDecision(state, side, masks));
        const observeForced = !observingForced && !policy.skipForcedObservation;
        // 旧版在负结果上仍为每个宏抽一次 Gumbel 噪声。保留随机序列和后续延迟采样。
        if (precheck && forced && temp > 0) for (let i = 0; i < MACRO_COUNT; i++) rng();
        if (profiler) profiler.p2MaskMs += performance.now() - maskStart;
        if (!forced || observeForced) {
          const delayed = history?.view();
          const observed = delayed?.state ?? state;
          writeSelfFeaturesV2(observed, side, selfBase, data);
          extractMacroExtraFeatures(
            observed,
            side,
            delayed ? { ...options, cancelContactAge: delayed.cancelContactAge } : options,
            selfExtra,
          );
          const cards = policy.hasCardTokens ? extractHandCardTokens(observed, side) : null;
          const features = macroEnvFeatures(observed, side, policy.envDim ?? ENV_DIM_V2, data);
          // 旧模型按恒零腾空列训练，归一化前只改本次推理的私有缓冲区。
          if (policy.legacyAirborneZero) {
            self[3] = 0;
            features[4] = 0;
          }
          let nnStart = profiler && performance.now();
          const result = policy.forward(
            self,
            features,
            observed.players[side].actionId,
            observed.players[1 - side].actionId,
            hidden,
            cards?.selfCards,
            cards?.oppCards,
          );
          if (profiler) profiler.p2NnMs += performance.now() - nnStart;
          let macroId,
            bits = 0,
            cancel;
          if (lazyForecast && !knownForced) {
            const candidates = rankMacros(result.macroLogits);
            maskStart = profiler && performance.now();
            using localSession = precheck ? undefined : createLazyPlanSession(state, side, options);
            const session = precheck ?? localSession!;
            macroId = candidates.find(session.planSingleMacro);
            forced = !precheck && actionable && !session.hasDecision(macroId);
            if (!forced) ({ bits, cancel } = session.completeMacro(macroId));
            if (profiler) profiler.p2MaskMs += performance.now() - maskStart;
          }
          if (!forced || observeForced) hidden = result.hNext;
          if (!forced) {
            // 先选宏，再用该宏的位掩码限制延迟桶；执行器将这次决策展开为后续各帧的输入字。
            if (!lazyForecast) {
              const legal = (i: number) => masks.macroMask[i] !== 0;
              macroId = rankMacros
                ? rankMacros(result.macroLogits).find(legal)!
                : sampleMasked(result.macroLogits, legal, temp, rng);
              bits = masks.delayMask[macroId];
              cancel = masks.isCancelContext;
            }
            nnStart = profiler && bits !== 1 && performance.now();
            const logits = bits === 1 ? null : policy.delayLogits(result.output, macroId);
            if (profiler && bits !== 1) profiler.p2NnMs += performance.now() - nnStart;
            const index =
              bits === 1 ? 0 : sampleMasked(logits, (i) => (bits & (1 << i)) !== 0, delayTemp, rng);
            const delay = DELAY_BUCKETS[index];
            executor.startMacro(state, macroId, delay, masks?.plans);
            onMacro?.(side, state, macroId, delay, masks);
            agent.macroDecisions++;
            agent.macroCounts[macroId]++;
            if (macroId === 51 && player.hand.cards[0]?.id >= 100) agent.attackCardChoices++;
            if (cancel && macroId >= 5 && macroId !== 52 && macroId !== 53) {
              agent.cancelDelayCounts[index]++;
              if (bits & (bits - 1)) agent.multiCancelDelayCounts[index]++;
            }
          }
        }
        observingForced = forced;
      }
      previous = state;
      previousFrame = state.frame;
      previousRound = state.currentRound;
      previousWord = executor.nextWord(state);
      const action = encodeEgoAction(previousWord, player.direction);
      agent.dir9 = action.dir9;
      agent.buttons6 = action.buttons6;
      return previousWord;
    },
  };
  return agent;
}

/** 比较双方剩余体力，按第二方的策略类型返回胜者标签，等血记平局。 */
export function matchWinner(p1Hp: number, p2Hp: number, opponentType: string) {
  if (p1Hp > p2Hp) return 'neural_p1';
  if (p2Hp > p1Hp) return opponentType === 'neural' ? 'neural_p2' : 'lua_p2';
  return 'draw';
}
