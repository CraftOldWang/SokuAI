/**
 * 【env/ 对局编排层】协调多个采样端的请求和共享权重版本。
 * 采集器先握手再分发动作，所有端点空闲时才能替换参数。
 */

import type { FeatureLayout } from '../../features/index.ts';
import type { RecurrentSemantics } from '../../contracts/index.ts';
import type { WorkerEndpoint } from './worker.ts';
import {
  checkHello,
  makeHello,
  decodePacket,
  encodePacket,
  type ActionRecord,
  type Hello,
} from './protocol.ts';

// The shared buffer must never change under an outstanding rollout. The first
// version becomes visible only after every worker has installed its view.
/** 用忙碌标志和待确认集合防止采样途中读到新旧混合权重。 */
export class ActorBarrier {
  readonly busy: Uint8Array;
  #buffer?: SharedArrayBuffer;
  #pending = new Set<number>();
  #version = 0;
  /** 按工作端数量预分配忙碌标志，每端同时只接一个请求。 */
  constructor(count: number) {
    if (!Number.isSafeInteger(count) || count < 1) throw RangeError('Invalid worker count');
    this.busy = new Uint8Array(count);
  }
  /** 最近一次已完成发布的权重版本。 */
  get version() {
    return this.#version;
  }
  /** 仍需确认安装新权重的端点数。 */
  get pending() {
    return this.#pending.size;
  }
  /** 为一次采样占用端点，权重待确认或端点已忙时拒绝。 */
  begin(id: number) {
    if (this.pending || this.busy[id] !== 0) throw Error('Invalid request for macro worker ' + id);
    this.busy[id] = 1;
  }
  /** 请求结束时释放端点，让后续采样或更新继续。 */
  end(id: number) {
    this.busy[id] = 0;
  }
  /** 仅空闲时写入等长共享缓冲区，按需等待全部确认后发布。 */
  update(bytes: Uint8Array, initialize: boolean, requireAck = initialize) {
    if (this.pending || this.busy.some(Boolean))
      throw Error('Actor weights can only change between rollouts');
    if (initialize && this.#buffer) throw Error('Actor weights already initialized');
    if (initialize) this.#buffer = new SharedArrayBuffer(bytes.length);
    if (this.#buffer?.byteLength !== bytes.length) throw Error('Actor weight size mismatch');
    const start = performance.now();
    new Uint8Array(this.#buffer).set(bytes);
    const copyMs = performance.now() - start;
    if (requireAck) for (let i = 0; i < this.busy.length; i++) this.#pending.add(i);
    else this.#version++;
    return { buffer: this.#buffer, copyMs };
  }
  /** 登记一个端点的安装结果，最后一个确认会推进版本并返回真。 */
  acknowledge(id: number) {
    if (!this.#pending.delete(id)) throw Error('Unexpected actor initialization acknowledgement');
    if (!this.pending) this.#version++;
    return !this.pending;
  }
}
/** 复用协议布局向各工作端发送请求，校验响应归属和样本顺序。 */
export class WorkerPool {
  readonly #workers: readonly WorkerEndpoint[];
  readonly #barrier: ActorBarrier;
  readonly #layout: FeatureLayout;
  readonly #hello: Hello;
  #requestId = 0;
  #ready = new Set<number>();
  /** 为所有端点建立统一握手参数与权重同步状态。 */
  constructor(
    workers: readonly WorkerEndpoint[],
    layout: FeatureLayout,
    semantics?: RecurrentSemantics,
  ) {
    this.#workers = workers;
    this.#layout = layout;
    this.#barrier = new ActorBarrier(workers.length);
    this.#hello = makeHello(layout, semantics);
  }
  /** 采样端已共同确认的策略版本。 */
  get actorVersion() {
    return this.#barrier.version;
  }
  async #send(workerId: number, actions?: ActionRecord[]) {
    this.#barrier.begin(workerId);
    try {
      const requestId = this.#requestId++ >>> 0;
      const bytes = encodePacket(
        actions
          ? { type: 'step', actions, workerId, requestId }
          : { type: 'hello', hello: this.#hello, workerId, requestId },
        this.#layout,
      );
      const packet = decodePacket(await this.#workers[workerId].request(bytes), this.#layout);
      if (packet.workerId !== workerId || packet.requestId !== requestId)
        throw Error('Reply route mismatch');
      return packet;
    } finally {
      this.#barrier.end(workerId);
    }
  }
  /** 逐端核对契约、特征块顺序与记忆规则，通过后允许采样。 */
  async handshake() {
    for (let id = 0; id < this.#workers.length; id++) {
      this.#ready.delete(id);
      const reply = await this.#send(id);
      if (reply.type !== 'hello') throw Error('Expected hello');
      checkHello(this.#hello, reply.hello);
      this.#ready.add(id);
    }
  }
  /** 向指定端点提交一批动作，按原环境顺序返回对应转移。 */
  async step(id: number, actions: ActionRecord[]) {
    if (!this.#ready.has(id)) throw Error('Worker requires hello');
    const reply = await this.#send(id, actions);
    if (
      reply.type !== 'stepResult' ||
      reply.transitions.length !== actions.length ||
      reply.transitions.some((t, i) => t.envId !== actions[i].envId)
    )
      throw Error('Invalid step reply');
    return reply.transitions;
  }
  /** 写入共享权重并等待每个端点安装，失败时阻止继续混用版本。 */
  async updateActor(bytes: Uint8Array) {
    if (this.#workers.some((w) => !w.installActor)) throw Error('Missing actor installer');
    const version = this.actorVersion + 1;
    const { buffer } = this.#barrier.update(bytes, version === 1, true);
    // Failure leaves the pool closed to rollouts to prevent mixed versions.
    for (const [id, worker] of this.#workers.entries()) {
      await worker.installActor!(version, buffer);
      this.#barrier.acknowledge(id);
    }
    return version;
  }
}
