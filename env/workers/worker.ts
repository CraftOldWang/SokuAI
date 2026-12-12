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

export interface WorkerEndpoint {
  request(packet: Buffer): Buffer | Promise<Buffer>;
  installActor?(version: number, weights: SharedArrayBuffer): void | Promise<void>;
}
/** Environments have already been reset by the scenario owner. */
export class WorkerRuntime implements WorkerEndpoint {
  readonly #id: number;
  readonly #layout: FeatureLayout;
  readonly #hello: Hello;
  readonly #envs: ReadonlyMap<number, DecisionEnv>;
  readonly #install?: WorkerEndpoint['installActor'];
  #ready = false;
  #actorVersion = 0;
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
  async installActor(version: number, weights: SharedArrayBuffer) {
    if (!this.#install || version !== this.#actorVersion + 1)
      throw Error('Unexpected actor update');
    await this.#install(version, weights);
    this.#actorVersion = version;
  }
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
export async function serveWorker(
  worker: WorkerEndpoint,
  input: AsyncIterable<Uint8Array>,
  send: (reply: Buffer) => void | Promise<void>,
) {
  for await (const packet of readBinaryPackets(input)) await send(await worker.request(packet));
}
