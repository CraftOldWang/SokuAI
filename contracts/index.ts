/**
 * 【contracts/ 契约层】统一动作、观测和采样通信的版本约定。
 * 模型加载和工作进程握手通过规范化 JSON 的指纹检测配置差异。
 */

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

/** 可参与指纹计算的 JSON 值，数值必须有限。 */
export type JsonValue =
  null | boolean | number | string | readonly JsonValue[] | { readonly [key: string]: JsonValue };

/** 规定宏编号顺序、结果编码、持续节奏与延迟桶对应的帧数。 */
export type ActionContract = {
  readonly schemaVersion: 1;
  readonly macroNames: readonly string[];
  readonly outcomeCodes: Readonly<Record<string, number>>;
  readonly defaultHoldCadence: number;
  readonly basicHoldCadence: 1;
  readonly cardOnlyCadence: number;
  readonly delayBuckets: readonly number[];
};

/** 声明连续浮点特征占用的列数。 */
export type DenseBlockSpec = {
  readonly kind: 'dense';
  readonly dtype: 'float32';
  readonly width: number;
  readonly tokens?: readonly string[];
  readonly denseFields?: readonly string[];
  readonly tokenGroups?: readonly {
    readonly name: string;
    readonly count: number;
    readonly rows: number;
    readonly width: number;
  }[];
};

/** 按训练时的排列顺序列出整数类别字段。 */
export type TokenBlockSpec = {
  readonly kind: 'tokens';
  readonly dtype: 'int32';
  readonly tokens: readonly string[];
  readonly encoding?: string;
};

/** 为数量可变的物件预留固定槽位，用有效位区分真实物件和填充。 */
export type EntitySlotSpec = {
  readonly kind: 'entities';
  readonly capacity: number;
  readonly dense: DenseBlockSpec;
  readonly tokens: TokenBlockSpec;
  readonly denseFields: readonly string[];
  readonly validityMask: { readonly dtype: 'uint8'; readonly valid: 1; readonly invalid: 0 };
  readonly layout: string;
};

/** 描述一个观测块应写入哪类缓冲区。 */
export type BlockSpec = DenseBlockSpec | TokenBlockSpec | EntitySlotSpec;

/** 用块名索引观测规格，决定特征写入器和模型如何解释同一布局。 */
export type ObservationContract = {
  readonly schemaVersion: 1;
  readonly layout: string;
  readonly blocks: Readonly<Record<string, BlockSpec>>;
};

/** 开局清空记忆，resetOnRound 控制换回合重置，observeForcedSpan 控制强制帧是否也更新记忆。 */
export type RecurrentSemantics = {
  /** 开启后在回合切换时、处理新回合观测之前清空循环记忆。 */
  readonly resetOnRound: boolean;
  /** 开启后，即使本帧由执行器接管，仍给循环网络送入观测。 */
  readonly observeForcedSpan: boolean;
};

/** 一次决策跨越 dt 帧，终止时折现为零，其余按 gamma^dt 计算，截断时用重置前的 finalObservation 估计后续价值。 */
export type SemiMdpTransition<Observation> = {
  readonly reward: number;
  /** 从提交动作到下一决策或本局结束实际推进的帧数 dt。 */
  readonly durationFrames: number;
  /** 后续价值的乘数，正常推进及截断取 gamma^dt，自然终止为零。 */
  readonly discount: number;
  /** 对局或任务已结束，后续价值按零处理。 */
  readonly terminated: boolean;
  /** 达到采样时限，仍可用末帧估计后续价值。 */
  readonly truncated: boolean;
  /** 本局结束或截断时重置前的观测，普通转移填 null。 */
  readonly finalObservation: Observation | null;
};

/** 协议字段在字节流中的编码方式，含动作批次与可选观测。 */
export type WireEncoding =
  | 'uint16'
  | 'uint32'
  | 'float32'
  | 'bool'
  | 'sha256'
  | 'string-list'
  | '(envId:u32,bytes:u32,EpisodeSpec:utf8-json)[]'
  | '(envId:u32,decisionPayload)[]'
  | '(envId:u32,macroId:u16,delayBucket:u16)[]'
  | 'episode-end:uint8:1=win,2=loss,3=draw,4=double-ko,5=timeout'
  | '(envId:u32,decisionPayload,semiMdpTransition)[]'
  | 'observation'
  | 'bool[55]'
  | 'uint16[55]:bits0-15'
  | 'optional-observation-with-roundReset';

/** 把字段名称与编解码方式和业务含义绑定。 */
export type WireField = {
  readonly name: string;
  readonly encoding: WireEncoding;
};

/** 消息编号决定包类型，字段按声明次序传输。 */
export type PacketSpec = {
  readonly id: number;
  readonly direction: 'bidirectional' | 'collector-to-worker' | 'worker-to-collector';
  readonly fields: readonly WireField[];
};

/** 规定采样端和工作进程之间的字节序、握手、记忆规则与决策记录。 */
export type WorkerProtocolContract = {
  readonly schemaVersion: 8;
  readonly decisionPayload: readonly WireField[];
  readonly byteOrder: 'little-endian';
  readonly header: readonly WireField[];
  readonly packets: Readonly<Record<string, PacketSpec>>;
  readonly recurrentSemantics: RecurrentSemantics;
  readonly semiMdpTransition: readonly WireField[];
};

type Contract = ActionContract | ObservationContract | WorkerProtocolContract;

function readContract<T extends Contract>(filename: string, version = 1): T {
  const document: unknown = JSON.parse(readFileSync(new URL(filename, import.meta.url), 'utf8'));
  if (
    typeof document !== 'object' ||
    document === null ||
    !('schemaVersion' in document) ||
    document.schemaVersion !== version
  ) {
    throw new Error(`${filename} has an unsupported schemaVersion. Expected ${version}.`);
  }
  // Shapes are declared by the bundled contract files and checked by the contract tests.
  return document as T;
}

/** 读取并检查动作表版本，宏下标和延迟桶以此表为准。 */
export function loadActionContract(): ActionContract {
  return readContract<ActionContract>('actions.json');
}

/** 读取观测块规格，供布局计算宽度和槽位。 */
export function loadObservationContract(): ObservationContract {
  return readContract<ObservationContract>('observation.json');
}

/** 读取工作进程协议，提供握手与循环记忆的共同约定。 */
export function loadWorkerProtocolContract(): WorkerProtocolContract {
  return readContract<WorkerProtocolContract>('worker-protocol.json', 8);
}

function isJsonArray(value: JsonValue): value is readonly JsonValue[] {
  return Array.isArray(value);
}

function canonicalJson(value: JsonValue): string {
  if (typeof value === 'number' && !Number.isFinite(value)) {
    throw new TypeError('Contract JSON numbers must be finite');
  }
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (isJsonArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  // Write keys directly so integer-like keys also follow UTF-16 sort order.
  const entries = Object.keys(value)
    .sort()
    .map((key) => {
      return `${JSON.stringify(key)}:${canonicalJson(value[key])}`;
    });
  return `{${entries.join(',')}}`;
}

/** Hash compact UTF-8 JSON with object keys sorted by UTF-16 code unit. */
/** 对象键按 UTF-16 排序后对紧凑 UTF-8 JSON 求 SHA-256，数组保留原顺序。 */
export function computeContractFingerprint(document: JsonValue): string {
  return createHash('sha256').update(canonicalJson(document), 'utf8').digest('hex');
}

/** 依照模型的块顺序计算布局指纹，只纳入实际选中的块规格。 */
export function computeLayoutFingerprint(
  contract: ObservationContract,
  blockIds: readonly string[],
): string {
  return computeContractFingerprint({
    schemaVersion: contract.schemaVersion,
    layout: contract.layout,
    blocks: blockIds.map((id) => ({ id, spec: contract.blocks[id] })),
  });
}

/** Compare two local contracts or a local contract and a peer's hex digest. */
/** 可传入契约内容或十六进制摘要，双方指纹不同时抛错。 */
export function assertContractCompatible(
  expected: Contract | string,
  received: Contract | string,
): void {
  const expectedHash =
    typeof expected === 'string' ? expected : computeContractFingerprint(expected);
  const receivedHash =
    typeof received === 'string' ? received : computeContractFingerprint(received);
  if (expectedHash !== receivedHash) {
    throw new Error(
      `Contract fingerprint mismatch. Expected ${expectedHash}, received ${receivedHash}.`,
    );
  }
}

export type {
  DelayBucket,
  MacroExecutor,
  MacroMasks,
  MacroPlan,
  MacroPlanTable,
  MacroState,
} from '../types/soku.d.ts';

export function actionFingerprint(): string {
  return computeContractFingerprint(loadActionContract());
}

/** 早期模型元数据里的动作和全局观测摘要。 */
export function modelFingerprints() {
  return {
    actionsFingerprint: actionFingerprint(),
    observationFingerprint: computeContractFingerprint(loadObservationContract()),
  };
}
export type ModelFingerprints = ReturnType<typeof modelFingerprints>;

/** 旧版文件保存的是当时整张注册表的摘要，按历史版本重算，仍严格检查原有字段。 */
export function assertLegacyObservationFingerprint(received: string) {
  const contract = loadObservationContract();
  const blocks = { ...contract.blocks };
  for (const additions of [
    ['hit-and-facing'],
    ['combat-state', 'move-timing', 'projectile-threats'],
  ]) {
    for (const id of additions) delete blocks[id];
    if (received === computeContractFingerprint({ ...contract, blocks })) return;
  }
  assertContractCompatible(contract, received);
}
export function contractFingerprints() {
  return {
    actionsFingerprint: actionFingerprint(),
    workerProtocolFingerprint: computeContractFingerprint(loadWorkerProtocolContract()),
  };
}
/** 标识动作和工作进程协议版本的摘要。 */
export type ContractFingerprints = ReturnType<typeof contractFingerprints>;
/** 逐项核对对端指纹，缺项或版本不一致时拒绝继续。 */
export function verifyFingerprints(local: ContractFingerprints, peer: ContractFingerprints) {
  for (const key of ['actionsFingerprint', 'workerProtocolFingerprint'] as const) {
    if (typeof peer?.[key] !== 'string') throw Error('Missing contract fingerprint ' + key);
    assertContractCompatible(local[key], peer[key]);
  }
}
