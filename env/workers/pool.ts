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
export class ActorBarrier {
  readonly busy: Uint8Array;
  #buffer?: SharedArrayBuffer;
  #pending = new Set<number>();
  #version = 0;
  constructor(count: number) {
    if (!Number.isSafeInteger(count) || count < 1) throw RangeError('Invalid worker count');
    this.busy = new Uint8Array(count);
  }
  get version() {
    return this.#version;
  }
  get pending() {
    return this.#pending.size;
  }
  begin(id: number) {
    if (this.pending || this.busy[id] !== 0) throw Error('Invalid request for macro worker ' + id);
    this.busy[id] = 1;
  }
  end(id: number) {
    this.busy[id] = 0;
  }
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
  acknowledge(id: number) {
    if (!this.#pending.delete(id)) throw Error('Unexpected actor initialization acknowledgement');
    if (!this.pending) this.#version++;
    return !this.pending;
  }
}
export class WorkerPool {
  readonly #workers: readonly WorkerEndpoint[];
  readonly #barrier: ActorBarrier;
  readonly #layout: FeatureLayout;
  readonly #hello: Hello;
  #requestId = 0;
  #ready = new Set<number>();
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
  async handshake() {
    for (let id = 0; id < this.#workers.length; id++) {
      this.#ready.delete(id);
      const reply = await this.#send(id);
      if (reply.type !== 'hello') throw Error('Expected hello');
      checkHello(this.#hello, reply.hello);
      this.#ready.add(id);
    }
  }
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
