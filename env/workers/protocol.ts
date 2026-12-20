/**
 * 【env/ 对局编排层】规定采集器和工作端如何交换二进制消息。
 * 按契约和特征布局编解码握手、动作批次与决策结果。
 */

import {
  assertContractCompatible,
  contractFingerprints,
  loadActionContract,
  verifyFingerprints,
  loadWorkerProtocolContract,
  type ContractFingerprints,
  type RecurrentSemantics,
  type SemiMdpTransition,
} from '../../contracts/index.ts';
import {
  allocateObservation,
  createLayout,
  type FeatureLayout,
  type FeatureBuffers,
} from '../../features/index.ts';
import type { MacroAction } from '../../agents/neural/macro-controller.ts';

const protocol = loadWorkerProtocolContract();
const HEADER = 16;
const HELLO_FIXED_BYTES = 3 * 32 + 3 * 4 + 2 + 2;
/** 握手同时比较契约指纹、特征块顺序和循环记忆规则。 */
export type Hello = ContractFingerprints &
  RecurrentSemantics &
  Pick<FeatureLayout, 'blockIds' | 'denseDim' | 'tokenDim' | 'entityCapacity'> & {
    layoutFingerprint: string;
  };
/** 用 envId 将宏编号和延迟桶路由到指定环境。 */
export type ActionRecord = MacroAction & { envId: number };
/** 重置时每个环境独立指定种子、对手和快照。 */
export type EpisodeSpec = {
  seed: number;
  opponent: string;
  difficulty?: string | null;
  anchor?: string | null;
};
export type ResetRecord = { envId: number; spec: EpisodeSpec };
export type DecisionPayload = {
  envId: number;
  observation: FeatureBuffers;
  macroMask: Uint8Array;
  delayMask: Uint16Array;
  forced: boolean;
  roundReset: boolean;
};
export type Telemetry = {
  simMs: number;
  episodesCompleted: number;
  wins: number;
  losses: number;
  meanDamageDealt: number;
  meanDamageTaken: number;
  fightingFrames: number;
  damageDealt: number;
  damageTaken: number;
  advanceMs: number;
  p1PlanMs: number;
  oppPlanMs: number;
  oppInferMs: number;
};
const OUTCOMES = ['win', 'loss', 'draw', 'double-ko', 'timeout'] as const;
export type TransitionRecord = SemiMdpTransition<FeatureBuffers & { roundReset: boolean }> &
  DecisionPayload & { outcome?: (typeof OUTCOMES)[number] };
const actions = loadActionContract();
const MACROS = actions.macroNames.length;

const FLAGS = MACROS * 3 + 2;
const TELEMETRY = 52;
/** 用工作端和请求编号配对消息，type 决定后续载荷。 */
export type Packet = { workerId: number; requestId: number } & (
  | { type: 'hello'; hello: Hello }
  | { type: 'step'; actions: ActionRecord[] }
  | { type: 'reset'; episodes: ResetRecord[] }
  | { type: 'resetResult'; decisions: DecisionPayload[] }
  | { type: 'stepResult'; telemetry: Telemetry; transitions: TransitionRecord[] }
);
/** 将本地指纹、布局顺序和记忆配置组成握手内容。 */
export function makeHello(layout: FeatureLayout, semantics = protocol.recurrentSemantics): Hello {
  const { blockIds, denseDim, tokenDim, entityCapacity, fingerprint } = layout;
  return {
    ...contractFingerprints(),
    blockIds,
    denseDim,
    tokenDim,
    entityCapacity,
    layoutFingerprint: fingerprint,
    ...semantics,
  };
}
/** 任一契约、块顺序或记忆开关不匹配时中止握手。 */
export function checkHello(expected: Hello, received: Hello) {
  verifyFingerprints(expected, received);
  assertContractCompatible(expected.layoutFingerprint, received.layoutFingerprint);
  if (
    expected.denseDim !== received.denseDim ||
    expected.tokenDim !== received.tokenDim ||
    expected.entityCapacity !== received.entityCapacity
  )
    throw Error('Observation buffer width mismatch');
  if (JSON.stringify(expected.blockIds) !== JSON.stringify(received.blockIds))
    throw Error('Observation block order mismatch');
  if (
    expected.resetOnRound !== received.resetOnRound ||
    expected.observeForcedSpan !== received.observeForcedSpan
  )
    throw Error('Recurrent semantics mismatch');
}
/** 从包头推算含头总长度，头未收齐时返回 Infinity，超大载荷会报错。 */
export function packetSize(header: Buffer) {
  if (header.length < HEADER) return Infinity;
  if (header.readUInt16LE(0) !== protocol.schemaVersion)
    throw Error('Unsupported protocol version');
  const bytes = header.readUInt32LE(12);
  if (bytes > 256 * 1024 * 1024) throw RangeError('Oversized worker packet');
  return HEADER + bytes;
}
// 链路 4 · 流式二进制拆包。调用方用 packetLength 解释各自的包头，生成器按顺序交出完整包，能处理半包和同一块里的多个包。
// Pipe chunks can split a header or payload at any byte. Copy a fragmented
// payload once into its final buffer instead of concatenating it per chunk.
/** 把任意分块的字节流拼成完整消息逐包交出，流结束时检查残包。 */
export async function* readBinaryPackets(
  stream: AsyncIterable<Uint8Array> | Iterable<Uint8Array>,
  packetLength: (header: Buffer) => number = packetSize,
): AsyncGenerator<Buffer> {
  let header: Buffer | null = null,
    packet: Buffer | null = null,
    written = 0;
  for await (const bytes of stream) {
    let chunk: Buffer = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
    if (header) {
      chunk = Buffer.concat([header, chunk]);
      header = null;
    }
    while (chunk.length) {
      if (packet) {
        const count = Math.min(packet.length - written, chunk.length);
        chunk.copy(packet, written, 0, count);
        written += count;
        chunk = chunk.subarray(count);
        if (written === packet.length) {
          yield packet;
          packet = null;
        }
      } else {
        const length = packetLength(chunk);
        // 包头不足时暂存到下次读取；总长已知但负载不全时，一次分配最终缓冲区再分段填充。
        if (!Number.isFinite(length)) {
          header = chunk;
          break;
        }
        if (!Number.isSafeInteger(length) || length <= 0) throw Error('Invalid packet length');
        if (chunk.length >= length) {
          yield chunk.subarray(0, length);
          chunk = chunk.subarray(length);
        } else {
          packet = Buffer.allocUnsafe(length);
          chunk.copy(packet);
          written = chunk.length;
          break;
        }
      }
    }
  }
  if (packet || header) throw Error('Incomplete binary macro request');
}

// Symmetric cursor: supplied values are written, omitted values are decoded.
class Cursor {
  readonly bytes: Buffer;
  offset = 0;
  constructor(bytes: Buffer) {
    this.bytes = bytes;
  }
  u16(n?: number) {
    const i = this.offset;
    this.offset += 2;
    if (n === undefined) return this.bytes.readUInt16LE(i);
    if (!Number.isInteger(n)) throw Error('Invalid uint16');
    this.bytes.writeUInt16LE(n, i);
    return n;
  }
  u32(n?: number) {
    const i = this.offset;
    this.offset += 4;
    if (n === undefined) return this.bytes.readUInt32LE(i);
    if (!Number.isInteger(n)) throw Error('Invalid uint32');
    this.bytes.writeUInt32LE(n, i);
    return n;
  }
  float(n?: number) {
    const i = this.offset;
    this.offset += 4;
    if (n !== undefined) this.bytes.writeFloatLE(n, i);
    const f = this.bytes.readFloatLE(i);
    if (!Number.isFinite(f)) throw Error('Invalid float');
    return f;
  }
  bool(v?: boolean) {
    if (v !== undefined) this.bytes.writeUInt8(Number(v), this.offset);
    const b = this.bytes.readUInt8(this.offset++);
    if (b > 1) throw Error('Invalid boolean');
    return b === 1;
  }
  digest(value?: string) {
    const i = this.offset;
    this.offset += 32;
    if (value !== undefined) {
      if (!/^[a-f0-9]{64}$/.test(value)) throw Error('Invalid digest');
      this.bytes.write(value, i, 32, 'hex');
    }
    return this.bytes.toString('hex', i, this.offset);
  }
  hello(value?: Hello): Hello {
    const actionsFingerprint = this.digest(value?.actionsFingerprint);
    const layoutFingerprint = this.digest(value?.layoutFingerprint);
    const workerProtocolFingerprint = this.digest(value?.workerProtocolFingerprint);
    const denseDim = this.u32(value?.denseDim);
    const tokenDim = this.u32(value?.tokenDim);
    const entityCapacity = this.u32(value?.entityCapacity);
    const count = this.u16(value?.blockIds.length);
    const blockIds: string[] = [];
    for (let i = 0; i < count; i++) {
      const name = value?.blockIds[i];
      const size = this.u16(name === undefined ? undefined : Buffer.byteLength(name));
      if (name !== undefined) this.bytes.write(name, this.offset, size);
      blockIds.push(this.bytes.toString('utf8', this.offset, this.offset + size));
      this.offset += size;
    }
    return {
      actionsFingerprint,
      layoutFingerprint,
      workerProtocolFingerprint,
      denseDim,
      tokenDim,
      entityCapacity,
      blockIds,
      resetOnRound: this.bool(value?.resetOnRound),
      observeForcedSpan: this.bool(value?.observeForcedSpan),
    };
  }
  /** 继续采样用的观测，跨局时旧局末帧单独保存在 finalObservation。 */
  observation(layout: FeatureLayout, source?: FeatureBuffers) {
    const result = source ?? allocateObservation(layout);
    const { dense, tokens, validityMask } = result;
    if (
      dense.length !== layout.denseDim ||
      tokens.length !== layout.tokenDim ||
      validityMask.length !== layout.entityCapacity
    )
      throw Error('Observation buffer size mismatch');
    // Entity slots are interleaved per row even though feature writers use separate arrays.
    for (const e of layout.entries) {
      const rows = e.capacity || 1;
      let d = e.denseOffset,
        t = e.tokenOffset;
      for (let r = 0; r < rows; r++) {
        for (let i = 0; i < e.dense / rows; i++) {
          const n = this.float(source?.dense[d]);
          if (!source) dense[d] = n;
          d++;
        }
        for (let i = 0; i < e.tokens / rows; i++) {
          if (source) this.bytes.writeInt32LE(tokens[t], this.offset);
          else tokens[t] = this.bytes.readInt32LE(this.offset);
          this.offset += 4;
          t++;
        }
        if (e.capacity) {
          const j = e.maskOffset + r;
          if (source && validityMask[j] > 1) throw Error('Invalid entity mask');
          const valid = this.bool(source ? !!validityMask[j] : undefined);
          if (!source) validityMask[j] = Number(valid);
        }
      }
    }
    return result;
  }
  reset(v?: ResetRecord): ResetRecord {
    const envId = this.u32(v?.envId);
    const text = v && JSON.stringify(v.spec);
    const size = this.u32(text === undefined ? undefined : Buffer.byteLength(text));
    const start = this.offset;
    this.offset += size;
    if (this.offset > this.bytes.length) throw Error('Short EpisodeSpec');
    if (v && text) {
      this.bytes.write(text, start, size);
      return v;
    }
    const spec = JSON.parse(
      new TextDecoder('utf-8', { fatal: true }).decode(this.bytes.subarray(start, this.offset)),
    );
    if (
      !Number.isSafeInteger(spec?.seed) ||
      typeof spec.opponent !== 'string' ||
      (spec.difficulty != null && typeof spec.difficulty !== 'string') ||
      (spec.anchor != null && typeof spec.anchor !== 'string')
    )
      throw Error('Invalid EpisodeSpec');
    return { envId, spec };
  }
  telemetry(v?: Telemetry): Telemetry {
    return {
      simMs: this.float(v?.simMs),
      episodesCompleted: this.u32(v?.episodesCompleted),
      wins: this.u32(v?.wins),
      losses: this.u32(v?.losses),
      meanDamageDealt: this.float(v?.meanDamageDealt),
      meanDamageTaken: this.float(v?.meanDamageTaken),
      advanceMs: this.float(v?.advanceMs),
      p1PlanMs: this.float(v?.p1PlanMs),
      oppPlanMs: this.float(v?.oppPlanMs),
      oppInferMs: this.float(v?.oppInferMs),
      fightingFrames: this.u32(v?.fightingFrames),
      damageDealt: this.float(v?.damageDealt),
      damageTaken: this.float(v?.damageTaken),
    };
  }
  mask(max: number, values?: Uint8Array) {
    const start = this.offset;
    this.offset += MACROS;
    const mask = values ?? new Uint8Array(this.bytes.subarray(start, this.offset));
    if (mask.length !== MACROS || mask.some((x) => x > max)) throw Error('Invalid action mask');
    if (values) this.bytes.set(values, start);
    return mask;
  }
  delayMask(values?: Uint16Array) {
    const mask = values ?? new Uint16Array(MACROS);
    for (let i = 0; i < MACROS; i++) {
      if (values) this.u16(values[i]);
      else mask[i] = this.u16();
    }
    return mask;
  }
  decision(layout: FeatureLayout, v?: DecisionPayload): DecisionPayload {
    if (v && (!(v.macroMask instanceof Uint8Array) || v.macroMask.length !== MACROS))
      throw Error('Invalid action mask');
    if (v && (!(v.delayMask instanceof Uint16Array) || v.delayMask.length !== MACROS))
      throw Error('Invalid delay mask');
    return {
      envId: this.u32(v?.envId),
      observation: this.observation(layout, v?.observation),
      macroMask: this.mask(1, v?.macroMask),
      delayMask: this.delayMask(v?.delayMask),
      forced: this.bool(v?.forced),
      roundReset: this.bool(v?.roundReset),
    };
  }
  transition(layout: FeatureLayout, v?: TransitionRecord): TransitionRecord {
    const decision = this.decision(layout, v);
    const reward = this.float(v?.reward),
      durationFrames = this.u32(v?.durationFrames),
      discount = this.float(v?.discount);
    const terminated = this.bool(v?.terminated),
      truncated = this.bool(v?.truncated);
    const present = this.bool(v ? !!v.finalObservation : undefined);
    if (
      !durationFrames ||
      discount < 0 ||
      discount > 1 ||
      (terminated && (truncated || discount !== 0)) ||
      ((terminated || truncated) && !present)
    )
      throw Error('Invalid semi-MDP transition');
    const finalObservation = present
      ? {
          ...this.observation(layout, v?.finalObservation ?? undefined),
          roundReset: this.bool(v?.finalObservation?.roundReset),
        }
      : null;
    // 比赛结束时追加一个字节，普通步保持定长。
    if (v && (terminated || truncated) !== (v.outcome !== undefined))
      throw Error('Missing or unexpected outcome');
    let outcome;
    if (terminated || truncated) {
      if (v) this.bytes.writeUInt8(1 + OUTCOMES.indexOf(v.outcome!), this.offset);
      outcome = OUTCOMES[this.bytes.readUInt8(this.offset++) - 1];
      if (!outcome || (outcome === 'timeout') !== truncated)
        throw Error('Invalid terminal outcome');
    }
    return {
      ...decision,
      ...(outcome ? { outcome } : {}),
      reward,
      durationFrames,
      discount,
      terminated,
      truncated,
      finalObservation,
    };
  }
}
function observationBytes(layout: FeatureLayout) {
  return 4 * (layout.denseDim + layout.tokenDim) + layout.entityCapacity;
}
/** 按布局预计算字节数并写入小端消息，末帧观测按需附加。 */
export function encodePacket(packet: Packet, layout: FeatureLayout = createLayout()) {
  const size = observationBytes(layout);
  const payload =
    packet.type === 'hello'
      ? HELLO_FIXED_BYTES +
        packet.hello.blockIds.reduce((n, id) => n + 2 + Buffer.byteLength(id), 0)
      : packet.type === 'step'
        ? 4 + 8 * packet.actions.length
        : packet.type === 'reset'
          ? 4 +
            packet.episodes.reduce((n, e) => n + 8 + Buffer.byteLength(JSON.stringify(e.spec)), 0)
          : packet.type === 'resetResult'
            ? 4 + packet.decisions.length * (4 + size + FLAGS)
            : 4 +
              TELEMETRY +
              packet.transitions.reduce(
                (n, t) =>
                  n +
                  19 +
                  FLAGS +
                  size +
                  (t.finalObservation ? size + 1 : 0) +
                  Number(t.terminated || t.truncated),
                0,
              );
  const c = new Cursor(Buffer.alloc(HEADER + payload));
  c.u16(protocol.schemaVersion);
  c.u16(protocol.packets[packet.type].id);
  c.u32(packet.workerId);
  c.u32(packet.requestId);
  c.u32(payload);
  switch (packet.type) {
    case 'hello':
      c.hello(packet.hello);
      break;
    case 'step':
      c.u32(packet.actions.length);
      for (const a of packet.actions) {
        c.u32(a.envId);
        c.u16(a.macroId);
        c.u16(a.delayBucket);
      }
      break;
    case 'reset':
      c.u32(packet.episodes.length);
      for (const e of packet.episodes) c.reset(e);
      break;
    case 'resetResult':
      c.u32(packet.decisions.length);
      for (const d of packet.decisions) c.decision(layout, d);
      break;
    case 'stepResult':
      c.u32(packet.transitions.length);
      c.telemetry(packet.telemetry);
      for (const t of packet.transitions) c.transition(layout, t);
  }
  if (c.offset !== c.bytes.length) throw Error('Payload length mismatch');
  return c.bytes;
}
/** 按约定布局还原消息，校验包长、类型和剩余字节。 */
export function decodePacket(bytes: Buffer, layout: FeatureLayout = createLayout()): Packet {
  if (bytes.length !== packetSize(bytes)) throw Error('Payload length mismatch');
  const c = new Cursor(bytes);
  c.u16();
  const type = c.u16(),
    workerId = c.u32(),
    requestId = c.u32();
  c.u32();
  const route = { workerId, requestId };
  let packet: Packet;
  if (type === protocol.packets.hello.id) packet = { ...route, type: 'hello', hello: c.hello() };
  else if (type === protocol.packets.step.id) {
    const count = c.u32();
    if (count * 8 !== bytes.length - c.offset) throw Error('Action count mismatch');
    packet = {
      ...route,
      type: 'step',
      actions: Array.from({ length: count }, () => ({
        envId: c.u32(),
        macroId: c.u16(),
        delayBucket: c.u16(),
      })),
    };
  } else if (type === protocol.packets.reset.id) {
    const count = c.u32();
    if (count * 8 > bytes.length - c.offset) throw Error('Reset count mismatch');
    packet = { ...route, type: 'reset', episodes: Array.from({ length: count }, () => c.reset()) };
  } else if (type === protocol.packets.resetResult.id) {
    const count = c.u32();
    if (count * (4 + FLAGS + observationBytes(layout)) !== bytes.length - c.offset)
      throw Error('Decision count mismatch');
    packet = {
      ...route,
      type: 'resetResult',
      decisions: Array.from({ length: count }, () => c.decision(layout)),
    };
  } else if (type === protocol.packets.stepResult.id) {
    const count = c.u32();
    if (TELEMETRY + count * (19 + FLAGS + observationBytes(layout)) > bytes.length - c.offset)
      throw Error('Transition count mismatch');
    packet = {
      ...route,
      type: 'stepResult',
      telemetry: c.telemetry(),
      transitions: Array.from({ length: count }, () => c.transition(layout)),
    };
  } else throw Error('Unknown packet type');
  if (c.offset !== bytes.length) throw Error('Unexpected trailing payload');
  return packet;
}
