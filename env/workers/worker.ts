import { matchOutcome } from '../outcome.ts';
/**
 * 【env/ 对局编排层】在采样端接收请求并推进指定环境。
 * 将协议中的环境编号映射到决策环境，编码后回传同批结果。
 */

import type { FeatureLayout } from '../../features/index.ts';
import type { RecurrentSemantics } from '../../contracts/index.ts';
import type { DecisionEnv, Decision } from '../macro-env.ts';
import {
  checkHello,
  makeHello,
  readBinaryPackets,
  decodePacket,
  encodePacket,
  type Hello,
  type EpisodeSpec,
  type DecisionPayload,
  type TransitionRecord,
} from './protocol.ts';

/** 抽象本地或远端采样入口，支持同步和异步应答。 */
export interface WorkerEndpoint {
  /** 接收一份完整二进制请求并返回对应响应。 */
  request(packet: Buffer): Buffer | Promise<Buffer>;
  /** 将给定版本的共享参数绑定到本端策略。 */
  installActor?(version: number, weights: SharedArrayBuffer): void | Promise<void>;
}
/** 场景方负责创建并重置环境，运行时只管理路由。 */
export type EnvFactory = (spec: EpisodeSpec) => Promise<{ env: DecisionEnv; initial: Decision }>;

function payload(envId: number, d: Decision): DecisionPayload {
  return {
    envId,
    observation: d.observation,
    macroMask: d.masks.macroMask,
    delayMask: d.masks.delayMask,
    forced: d.forced ?? false,
    roundReset: d.roundReset ?? d.resetRecurrent,
  };
}
/** 接管场景方已重置的环境，按收到的动作批次逐个推进。 */
export class WorkerRuntime implements WorkerEndpoint {
  readonly #id: number;
  readonly #layout: FeatureLayout;
  readonly #hello: Hello;
  readonly #envs: Map<number, DecisionEnv>;
  readonly #factory?: EnvFactory;
  readonly #install?: WorkerEndpoint['installActor'];
  #ready = false;
  #actorVersion = 0;
  /** 绑定端点编号、环境映射和协议配置，可附带参数安装函数。 */
  constructor(
    id: number,
    envs: ReadonlyMap<number, DecisionEnv>,
    layout: FeatureLayout,
    semantics?: RecurrentSemantics,
    install?: WorkerEndpoint['installActor'],
    factory?: EnvFactory,
  ) {
    this.#id = id;
    this.#envs = new Map(envs);
    this.#factory = factory;
    this.#layout = layout;
    this.#hello = makeHello(layout, semantics);
    this.#install = install;
    for (const env of envs.values()) this.#check(env);
  }
  #check(env: DecisionEnv) {
    const layout = this.#layout;
    if (env.layout && env.layout.fingerprint !== layout.fingerprint)
      throw Error('Worker observation layout mismatch');
    if (env.semantics) checkHello(this.#hello, { ...this.#hello, ...env.semantics });
  }
  /** 等待本端安装回调完成后再向工作池确认版本。 */
  async installActor(version: number, weights: SharedArrayBuffer) {
    if (!this.#install || version !== this.#actorVersion + 1)
      throw Error('Unexpected actor update');
    await this.#install(version, weights);
    this.#actorVersion = version;
  }
  /** 解码并核对请求路由，握手后按 envId 推进并编码转移。 */
  async request(bytes: Buffer) {
    const packet = decodePacket(bytes, this.#layout);
    const { workerId, requestId } = packet;
    if (workerId !== this.#id) throw Error('Worker route mismatch');
    if (packet.type === 'hello') {
      this.#ready = false;
      checkHello(this.#hello, packet.hello);
      this.#ready = true;
      return encodePacket({ workerId, requestId, type: 'hello', hello: this.#hello }, this.#layout);
    }
    if (!this.#ready) throw Error('Expected hello');
    if (packet.type === 'reset') {
      if (!this.#factory) throw Error('Missing environment factory');
      const decisions = [];
      for (const { envId, spec } of packet.episodes) {
        const { env, initial } = await this.#factory(spec);
        this.#check(env);
        this.#envs.set(envId, env);
        decisions.push(payload(envId, initial));
      }
      return encodePacket({ workerId, requestId, type: 'resetResult', decisions }, this.#layout);
    }
    if (packet.type !== 'step') throw Error('Expected step or reset');
    const start = performance.now();
    let advanceMs = 0,
      p1PlanMs = 0,
      oppPlanMs = 0,
      oppInferMs = 0;
    let episodesCompleted = 0,
      fightingFrames = 0,
      damageDealt = 0,
      damageTaken = 0,
      wins = 0,
      losses = 0,
      dealt = 0,
      taken = 0;
    const { actions } = packet;
    const envs = new Array<DecisionEnv>(actions.length);
    for (let i = 0; i < actions.length; i++) {
      const { envId } = actions[i];
      const env = this.#envs.get(envId);
      if (!env) throw Error('Unknown environment ' + envId);
      envs[i] = env;
    }
    const transitions = new Array<TransitionRecord>(actions.length);
    for (let i = 0; i < actions.length; i++) {
      const action = actions[i];
      const {
        next,
        summary,
        combat,
        reward,
        durationFrames,
        discount,
        terminated,
        truncated,
        finalObservation,
      } = envs[i].step(action);
      if (combat) {
        fightingFrames += combat.fightingFrames;
        damageDealt += combat.damageDealt;
        damageTaken += combat.damageTaken;
      }
      const timing = envs[i].timing;
      if (timing) {
        advanceMs += timing.advanceMs;
        p1PlanMs += timing.p1PlanMs;
        oppPlanMs += timing.p2MaskMs;
        oppInferMs += timing.p2NnMs;
      }
      if (terminated || truncated) episodesCompleted++;
      if ((terminated || truncated) && !summary) throw Error('Terminal match missing score');
      const outcome =
        terminated || truncated
          ? matchOutcome(truncated, summary!.score, summary!.doubleKO)
          : undefined;
      if (summary) {
        wins += Number(outcome === 'win');
        losses += Number(outcome === 'loss');
        dealt += summary.dealt;
        taken += summary.taken;
      }
      transitions[i] = {
        outcome,
        envId: action.envId,
        observation: next.observation,
        macroMask: next.masks.macroMask,
        delayMask: next.masks.delayMask,
        forced: next.forced ?? false,
        roundReset: next.roundReset ?? next.resetRecurrent,
        reward,
        durationFrames,
        discount,
        terminated,
        truncated,
        finalObservation,
      };
    }
    const telemetry = {
      simMs: performance.now() - start,
      advanceMs,
      p1PlanMs,
      oppPlanMs,
      oppInferMs,
      episodesCompleted,
      wins,
      losses,
      meanDamageDealt: dealt / Math.max(1, episodesCompleted),
      meanDamageTaken: taken / Math.max(1, episodesCompleted),
      fightingFrames,
      damageDealt,
      damageTaken,
    };
    return encodePacket(
      { workerId, requestId, type: 'stepResult', transitions, telemetry },
      this.#layout,
    );
  }
}
/** 从输入流拆出完整包，按顺序处理并等待响应发送完成。 */
export async function serveWorker(
  worker: WorkerEndpoint,
  input: AsyncIterable<Uint8Array>,
  send: (reply: Buffer) => void | Promise<void>,
) {
  for await (const packet of readBinaryPackets(input)) await send(await worker.request(packet));
}
