/**
 * 【env/ 对局编排层】在采样端接收请求并推进指定环境。
 * 将协议中的环境编号映射到决策环境，编码后回传同批结果。
 */

import type { FeatureLayout } from '../../features/index.ts';
import type { RecurrentSemantics } from '../../contracts/index.ts';
import type { DecisionEnv } from '../macro-env.ts';
import {
  checkHello,
  makeHello,
  readBinaryPackets,
  decodePacket,
  encodePacket,
  type Hello,
} from './protocol.ts';

/** 抽象本地或远端采样入口，支持同步和异步应答。 */
export interface WorkerEndpoint {
  /** 接收一份完整二进制请求并返回对应响应。 */
  request(packet: Buffer): Buffer | Promise<Buffer>;
  /** 将给定版本的共享参数绑定到本端策略。 */
  installActor?(version: number, weights: SharedArrayBuffer): void | Promise<void>;
}
/** Environments have already been reset by the scenario owner. */
/** 接管场景方已重置的环境，按收到的动作批次逐个推进。 */
export class WorkerRuntime implements WorkerEndpoint {
  readonly #id: number;
  readonly #layout: FeatureLayout;
  readonly #hello: Hello;
  readonly #envs: ReadonlyMap<number, DecisionEnv>;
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
  ) {
    this.#id = id;
    this.#envs = envs;
    this.#layout = layout;
    this.#hello = makeHello(layout, semantics);
    for (const env of envs.values()) {
      if (env.layout && env.layout.fingerprint !== layout.fingerprint)
        throw Error('Worker observation layout mismatch');
      if (env.semantics) checkHello(this.#hello, { ...this.#hello, ...env.semantics });
    }
    this.#install = install;
  }
  /** 等待本端安装回调完成后再向工作池确认版本。 */
  async installActor(version: number, weights: SharedArrayBuffer) {
    if (!this.#install || version !== this.#actorVersion + 1)
      throw Error('Unexpected actor update');
    await this.#install(version, weights);
    this.#actorVersion = version;
  }
  /** 解码并核对请求路由，握手后按 envId 推进并编码转移。 */
  request(bytes: Buffer) {
    const packet = decodePacket(bytes, this.#layout);
    const { workerId, requestId } = packet;
    if (workerId !== this.#id) throw Error('Worker route mismatch');
    if (packet.type === 'hello') {
      this.#ready = false;
      checkHello(this.#hello, packet.hello);
      this.#ready = true;
      return encodePacket({ workerId, requestId, type: 'hello', hello: this.#hello }, this.#layout);
    }
    if (!this.#ready || packet.type !== 'step') throw Error('Expected hello then step');
    const envs = packet.actions.map(({ envId }) => {
      const env = this.#envs.get(envId);
      if (!env) throw Error('Unknown environment ' + envId);
      return env;
    });
    const transitions = packet.actions.map((action, i) => {
      const { next, ...transition } = envs[i].step(action);
      return { ...transition, envId: action.envId, observation: next.observation };
    });
    return encodePacket({ workerId, requestId, type: 'stepResult', transitions }, this.#layout);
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
