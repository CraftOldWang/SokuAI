import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

export type JsonValue =
  null | boolean | number | string | readonly JsonValue[] | { readonly [key: string]: JsonValue };

export type ActionContract = {
  readonly schemaVersion: 1;
  readonly macroNames: readonly string[];
  readonly outcomeCodes: Readonly<Record<string, number>>;
  readonly defaultHoldCadence: number;
  readonly cardOnlyCadence: number;
  readonly delayBuckets: readonly number[];
};

export type DenseBlockSpec = {
  readonly kind: 'dense';
  readonly dtype: 'float32';
  readonly width: number;
  readonly tokens?: readonly string[];
};

export type TokenBlockSpec = {
  readonly kind: 'tokens';
  readonly dtype: 'int32';
  readonly tokens: readonly string[];
};

export type EntitySlotSpec = {
  readonly kind: 'entities';
  readonly capacity: number;
  readonly dense: DenseBlockSpec;
  readonly tokens: TokenBlockSpec;
  readonly denseFields: readonly string[];
  readonly validityMask: { readonly dtype: 'uint8'; readonly valid: 1; readonly invalid: 0 };
  readonly layout: string;
};

export type BlockSpec = DenseBlockSpec | TokenBlockSpec | EntitySlotSpec;

export type ObservationContract = {
  readonly schemaVersion: 1;
  readonly layout: string;
  readonly blocks: Readonly<Record<string, BlockSpec>>;
};

export type RecurrentSemantics = {
  readonly resetOnRound: boolean;
  readonly observeForcedSpan: boolean;
};

export type SemiMdpTransition<Observation> = {
  readonly reward: number;
  readonly durationFrames: number;
  readonly discount: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  readonly finalObservation: Observation | null;
};

export type WireEncoding =
  | 'uint16'
  | 'uint32'
  | 'float32'
  | 'bool'
  | 'sha256'
  | 'string-list'
  | 'actions'
  | 'transitions'
  | 'optional-observation';

export type WireField = {
  readonly name: string;
  readonly encoding: WireEncoding;
  readonly description: string;
};

export type PacketSpec = {
  readonly id: number;
  readonly direction: 'bidirectional' | 'collector-to-worker' | 'worker-to-collector';
  readonly fields: readonly WireField[];
};

export type WorkerProtocolContract = {
  readonly schemaVersion: 1;
  readonly byteOrder: 'little-endian';
  readonly framing: string;
  readonly header: readonly WireField[];
  readonly packets: Readonly<Record<string, PacketSpec>>;
  readonly encodings: Readonly<Partial<Record<WireEncoding, string>>>;
  readonly negotiation: string;
  readonly recurrentSemantics: RecurrentSemantics;
  readonly recurrentBehavior: Readonly<Record<keyof RecurrentSemantics, string>>;
  readonly semiMdpTransition: readonly WireField[];
};

type Contract = ActionContract | ObservationContract | WorkerProtocolContract;

function readContract<T extends Contract>(filename: string): T {
  const document: unknown = JSON.parse(readFileSync(new URL(filename, import.meta.url), 'utf8'));
  if (
    typeof document !== 'object' ||
    document === null ||
    !('schemaVersion' in document) ||
    document.schemaVersion !== 1
  ) {
    throw new Error(`${filename} has an unsupported schemaVersion. Expected 1.`);
  }
  // Shapes are declared by the bundled contract files and checked by the contract tests.
  return document as T;
}

export function loadActionContract(): ActionContract {
  return readContract<ActionContract>('actions.json');
}

export function loadObservationContract(): ObservationContract {
  return readContract<ObservationContract>('observation.json');
}

export function loadWorkerProtocolContract(): WorkerProtocolContract {
  return readContract<WorkerProtocolContract>('worker-protocol.json');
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
export function computeContractFingerprint(document: JsonValue): string {
  return createHash('sha256').update(canonicalJson(document), 'utf8').digest('hex');
}

/** Compare two local contracts or a local contract and a peer's hex digest. */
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
  MacroState,
} from '../types/soku.d.ts';

export function contractFingerprints() {
  return {
    actionsFingerprint: computeContractFingerprint(loadActionContract()),
    observationFingerprint: computeContractFingerprint(loadObservationContract()),
    workerProtocolFingerprint: computeContractFingerprint(loadWorkerProtocolContract()),
  };
}
export type ContractFingerprints = ReturnType<typeof contractFingerprints>;
export function verifyFingerprints(peer: ContractFingerprints) {
  const local = contractFingerprints();
  for (const key of Object.keys(local) as (keyof ContractFingerprints)[]) {
    if (typeof peer?.[key] !== 'string') throw Error('Missing contract fingerprint ' + key);
    assertContractCompatible(local[key], peer[key]);
  }
}
