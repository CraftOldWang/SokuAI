import type {
  BattleData, BattleState, CharacterId, MacroIndex, MacroPolicyModel, MacroSchema, PolicyAgent, Side,
} from '../types/soku.d.ts';
import type { AdvanceOptions } from '../battle/advance-frame.mjs';

type Vector = ArrayLike<number>;
type Rng = () => number;
type Vocab = Readonly<Record<number, number>>;
type FilePath = string | URL;
type Weights = Record<string, readonly number[] | readonly (readonly number[])[]>;
type PackedWeights = Record<string, Vector | readonly Vector[]>;

interface ModelNormalization {
  selfMean: Vector;
  selfStd: Vector;
  envMean: Vector;
  envStd: Vector;
  selfVocab: Vocab;
  oppVocab: Vocab;
  delay: number;
  version?: string;
  maskPrevInput?: boolean;
  actionRepeat?: number;
}

type WeightSource = { weights: Weights; packedWeights?: never } |
  { weights?: never; packedWeights: PackedWeights };

interface MlpMetadata extends ModelNormalization {
  arch?: 'mlp';
  historyOffsets: readonly number[];
  selfDim?: number;
  envDim?: number;
}

interface GruMetadata extends ModelNormalization {
  arch: 'gru' | 'gru_macro';
  selfDim: number;
  envDim: number;
  hiddenDim: number;
  featureVersion?: number;
  charId?: CharacterId;
  useActionMask?: boolean;
  oppActLayout?: string;
  macroMode?: 'generic' | 'youmu';
  macroSchema?: MacroSchema;
  schema?: MacroSchema;
  myonDeliveryGate?: boolean;
  cardVocabSize?: number;
  handSlots?: number;
  cardEmbedDim?: number;
  actionableDecisions?: boolean;
  holdCadence?: number;
  skipForcedObservation?: boolean;
}

type MlpSource = MlpMetadata & WeightSource;
type GruSource = GruMetadata & WeightSource;
type FlatGruSource = GruMetadata & { tensors: readonly (readonly [name: string, shape: readonly number[]])[] };

interface TwoCSource {
  arch: 'youmu-2c-jump';
  base: string;
  version: string;
  weights?: Weights;
  [key: string]: unknown;
}

type ModelSource = MlpSource | GruSource | TwoCSource;

interface FrameLogits {
  dirLogits: Float32Array;
  btnLogits: Float32Array;
}

interface FramePolicyBase {
  delay: number;
  maskPrevInput: boolean;
  version: string;
  actionRepeat?: number;
  twoCJump?: Omit<TwoCSource, 'weights'>;
  macroMode?: never;
  macroMaskIndependent?: never;
  macroRuntime?: never;
}

interface MlpPolicy extends FramePolicyBase {
  arch?: undefined;
  charId?: undefined;
  hiddenDim?: undefined;
  featureVersion?: undefined;
  useActionMask?: undefined;
  forward(selfHistory: readonly Vector[], envHistory: readonly Vector[],
    selfActions: Vector, oppActions: Vector): FrameLogits;
}

interface GruPolicy extends FramePolicyBase {
  arch: 'gru';
  charId: CharacterId;
  hiddenDim: number;
  featureVersion: number;
  useActionMask: boolean;
  forward(self: Vector, env: Vector, selfAct: number, oppAct: number, hidden: Vector):
    FrameLogits & { hNext: Float32Array };
}

type Policy = MlpPolicy | GruPolicy | MacroPolicyModel;
type LoadedMacroPolicy = MacroPolicyModel & {
  macroRuntime: NonNullable<MacroPolicyModel['macroRuntime']>;
  actionRepeat: 1;
  actionableDecisions: boolean;
  skipForcedObservation: boolean;
};

interface PolicyWeightPacket extends Uint8Array {
  readUInt32LE(offset: number): number;
  toString(encoding?: string, start?: number, end?: number): string;
}

interface AgentOptions {
  side: Side;
  rng: Rng;
  actionRepeat?: number;
  temp?: number;
  btnTemp?: number;
  delayTemp?: number;
  sampleBtns?: boolean;
  btnThresh?: number;
  data?: BattleData;
  advanceOptions?: AdvanceOptions;
  profiler?: { p2NnMs: number; p2MaskMs: number };
  lazyMask?: boolean;
  onMacro?: (side: Side, state: BattleState, macroId: MacroIndex) => void;
}

/** 返回可用种子复现的随机数函数，输出范围 [0, 1)。 */
export function makeRng(seed: number): Rng;
/** 拆开二进制权重包的 JSON 模型元数据和浮点字节段。 */
export function readPolicyWeights<T extends PolicyWeightPacket>(packet: T): { model: FlatGruSource | null; bytes: ReturnType<T['subarray']> };
export function loadFlatGRUPolicy(model: FlatGruSource & { arch: 'gru_macro' },
  buffer: ArrayBufferLike): MacroPolicyModel;
export function loadFlatGRUPolicy(model: FlatGruSource & { arch: 'gru' }, buffer: ArrayBufferLike): GruPolicy;
export function loadFlatGRUPolicy(model: FlatGruSource, buffer: ArrayBufferLike): GruPolicy | MacroPolicyModel;
export function sampleDir(logits: Vector, temp: number, rng: Rng): number;
export function loadPolicy(modelJson: MlpSource): MlpPolicy;
export function loadGRUPolicy(modelJson: GruSource & { arch: 'gru_macro' }): MacroPolicyModel;
export function loadGRUPolicy(modelJson: GruSource & { arch: 'gru' }): GruPolicy;
export function loadGRUPolicy(modelJson: GruSource): GruPolicy | MacroPolicyModel;

/** 读取模型，并为 worker 准备可共享的权重视图。 */
export function loadSharedModelSource(path: FilePath): Promise<ModelSource>;
/** 加载 JSON 或二进制模型；宏模型同时装配匹配的执行器。 */
export function loadModel(path: string, readSource?: (path: string) => ModelSource | Promise<ModelSource>):
  Promise<MlpPolicy | GruPolicy | LoadedMacroPolicy>;
export function decodeModel(model: GruSource & { arch: 'gru_macro' }): Promise<LoadedMacroPolicy>;
export function decodeModel(model: GruSource & { arch: 'gru' }): Promise<GruPolicy>;
export function decodeModel(model: MlpSource): Promise<MlpPolicy>;
export function decodeModel(model: ModelSource, loadBase?: (base: string) => Policy | Promise<Policy>):
  Promise<MlpPolicy | GruPolicy | LoadedMacroPolicy>;

/** 创建单侧输入代理，内部保存循环模型状态及宏执行历史。 */
export function createAgent(policy: Policy, options: AgentOptions): PolicyAgent;
/** 在 allowed 允许的下标中采样，温度非正时选最高分。 */
export function sampleMasked(logits: Vector, allowed: (index: number) => boolean, temp: number, rng: Rng): number;
/** 获得复用内部缓冲区的宏排序函数。 */
export function createMacroRanking(count: number, temp: number, rng: Rng): (logits: Vector) => MacroIndex[];
export function matchWinner(p1Hp: number, p2Hp: number, opponentType: string):
  'neural_p1' | 'neural_p2' | 'lua_p2' | 'draw';
