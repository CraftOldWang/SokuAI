/**
 * 【agents/neural/ 神经策略层】用 JavaScript 跑宏动作模型的一步推理。
 * 接收特征缓冲区，更新 GRU 记忆并给采样器提供两组分数。
 */

import {
  layerNorm,
  siluInPlace,
  erf,
  gruStep,
  interleaveRows,
  linearInterleaved,
} from './kernels.ts';
import type { FeatureBuffers, FeatureLayout } from '../../features/index.ts';
import type { RecurrentSemantics } from '../../contracts/index.ts';
import { MACRO_COUNT, DELAY_COUNT, BASIC_HOLD_CADENCE } from '../../macro/vocabulary.ts';
import { prepareLinear8 } from './linear-simd.ts';
import type { MacroOptions } from './macro-controller.ts';

/** 宏动作分数和延迟分数，后者可在选定宏编号后按需计算。 */
export interface InferenceResult {
  macroLogits: ArrayLike<number>;
  delayLogits: ArrayLike<number> | ((macroId: number) => ArrayLike<number>);
}
/** 控制器负责决定何时观察，后端负责维护跨帧记忆。 */
export interface InferenceBackend {
  readonly options?: MacroOptions;
  /** 按本局约定初始化记忆，换回合是否调用由控制器决定。 */
  reset(semantics: RecurrentSemantics): void;
  /** 消费一次观测并推进一次记忆，返回尚未采样的分数。 */
  infer(input: FeatureBuffers): InferenceResult;
}
/** 权重可用普通向量、嵌套矩阵或连续浮点数组表示。 */
export type Tensor = number[] | number[][] | Float32Array;
/** 随模型保存的输入顺序、嵌入表、宏模式和记忆规则。 */
export interface MacroRecipe {
  blockIds: readonly string[];
  omitProjectileOwnerEmb?: boolean;
  layoutFingerprint: string;
  macroMode: 'generic' | 'youmu';
  charId?: number;
  holdCadence?: number;
  basicHoldCadence?: number;
  obsDelayFrames?: number;
  recurrentSemantics: RecurrentSemantics;
  /** 按布局中的类别顺序查嵌入表，未映射的编号使用第零行。 */
  embeddings: readonly { table: string; vocab?: Record<number, number> }[];
}
/** 把网络权重与训练时的特征配方绑定，供加载器检查布局。 */
export interface MacroModel {
  schemaVersion?: number;
  obsDelayFrames?: number;
  arch: 'gru_macro';
  recipe: MacroRecipe;
  hiddenDim: number;
  denseMean?: number[];
  denseStd?: number[];
  weights: Record<string, Tensor>;
}
function vector(raw: Tensor, length: number, name: string) {
  if (
    !raw ||
    raw.length !== length ||
    (Array.isArray(raw) && raw.some((v) => typeof v !== 'number'))
  )
    throw Error('Invalid tensor shape ' + name);
  const values = Float32Array.from(raw as ArrayLike<number>);
  if (!values.every(Number.isFinite)) throw Error('Non-finite tensor ' + name);
  return values;
}
function matrix(raw: Tensor, rows: number, name: string, requireMatrix: boolean) {
  if (!Number.isSafeInteger(rows) || rows <= 0 || !raw?.length)
    throw Error('Invalid matrix ' + name);
  if (Array.isArray(raw[0])) {
    const values = raw as number[][];
    if (values.length !== rows || !values[0].length) throw Error('Invalid matrix shape ' + name);
    return values.map((row) => vector(row, values[0].length, name));
  }
  if (requireMatrix) throw Error('Invalid matrix shape ' + name);
  const width = raw.length / rows;
  if (!Number.isInteger(width)) throw Error('Invalid matrix width ' + name);
  const values = vector(raw, raw.length, name);
  return Array.from({ length: rows }, (_, i) => values.subarray(i * width, (i + 1) * width));
}
function embeddingTable(raw: Tensor, name: string) {
  if (!raw?.length) throw Error('Invalid matrix ' + name);
  const count = raw.length;
  const width = Array.isArray(raw[0]) ? raw[0].length : 1;
  if (!width) throw Error('Invalid matrix shape ' + name);
  const values = new Float32Array(count * width);
  if (Array.isArray(raw[0])) {
    for (let row = 0; row < count; row++) {
      const weights = raw[row];
      if (
        !Array.isArray(weights) ||
        weights.length !== width ||
        weights.some((v) => typeof v !== 'number')
      )
        throw Error('Invalid tensor shape ' + name);
      values.set(weights, row * width);
    }
  } else {
    values.set(raw as ArrayLike<number>);
  }
  if (!values.every(Number.isFinite)) throw Error('Non-finite tensor ' + name);
  return { values, count, width };
}
// PyTorch GRU gate order is reset, update, candidate. The next step receives
// the unnormalized hidden state; only the two output heads see layer norm.
/** 为单个玩家保存 GRU 隐状态，并复用各层计算空间。 */
export class JsMacroBackend implements InferenceBackend {
  readonly options: MacroOptions;
  readonly #hidden: Float32Array;
  readonly #forward: (input: FeatureBuffers, hidden: Float32Array) => InferenceResult;
  /** 按布局连接稠密特征和嵌入向量，预先准备各层权重与缓冲区。 */
  constructor(model: MacroModel, layout: FeatureLayout) {
    const { weights: w, recipe, hiddenDim: h } = model;
    this.options = {
      layout,
      semantics: recipe.recurrentSemantics,
      macroMode: recipe.macroMode,
      charId: recipe.charId ?? 5,
      obsDelayFrames: model.obsDelayFrames ?? recipe.obsDelayFrames ?? 0,
      holdCadence: recipe.holdCadence,
      basicHoldCadence: recipe.basicHoldCadence ?? BASIC_HOLD_CADENCE,
    };
    if (!Number.isSafeInteger(h) || h < 1) throw Error('Invalid GRU hidden size');
    const { denseDim: d, entityCapacity: capacity, tokenDim } = layout;
    const tokenIndices = layout.entries.flatMap(({ block, tokens, tokenOffset }) =>
      recipe.omitProjectileOwnerEmb && block.id === 'projectiles'
        ? []
        : Array.from({ length: tokens }, (_, i) => tokenOffset + i),
    );
    if (recipe.embeddings.length !== tokenIndices.length)
      throw Error('Token embedding layout mismatch');
    // Keep one packed array per table, including the 40,961 character/action rows.
    const tables = new Map<string, ReturnType<typeof embeddingTable>>();
    const embeddings = recipe.embeddings.map(({ table, vocab }, i) => {
      if (!tables.has(table)) tables.set(table, embeddingTable(w[table], table));
      const packed = tables.get(table)!;
      if (
        vocab &&
        Object.values(vocab).some((id) => !Number.isInteger(id) || id < 0 || id >= packed.count)
      )
        throw Error('Invalid embedding vocabulary');
      return { ...packed, vocab, token: tokenIndices[i] };
    });
    // 新格式必须显式携带训练分区统计量，实体槽有效位保持原始布尔值。
    const normalized = model.schemaVersion === 2;
    if (normalized && (!model.denseMean || !model.denseStd))
      throw Error('Missing training normalization');
    const mean = model.denseMean ? vector(model.denseMean, d, 'denseMean') : new Float32Array(d);
    const std = model.denseStd
      ? vector(model.denseStd, d, 'denseStd')
      : new Float32Array(d).fill(1);
    if (std.some((v) => (normalized ? v < 0.001 : v <= 0)))
      throw Error('Invalid normalization scale');
    const input = new Float32Array(d + capacity + embeddings.reduce((n, e) => n + e.width, 0));
    /** 装载时交错权重，临时层共用工作区，返回给调用者的分数单独持有。 */
    function linear(weight: string, bias: string, width: number, n: number) {
      const rows = matrix(w[weight], n, weight, normalized);
      if (rows[0].length !== width) throw Error('Invalid input width ' + weight);
      const b = vector(w[bias], n, bias);
      const flat = new Float32Array(n * width);
      for (let i = 0; i < n; i++) flat.set(rows[i], i * width);
      const packed = interleaveRows(flat, n);
      const scratch =
        weight === 'macro_head.weight' || weight === 'delay_head.2.weight'
          ? undefined
          : new Float32Array(n);
      if (scratch && process.env.SOKU_WASM_SIMD === '1') {
        const fast = prepareLinear8(packed, b, width, true);
        if (fast) return fast;
      }
      return (x: Float32Array) => linearInterleaved(x, packed, b, scratch);
    }
    const layer = (name: string, width: number, n = w[name + '.bias']?.length) =>
      linear(name + '.weight', name + '.bias', width, n);
    function norm(name: string, n: number) {
      const scale = vector(w[name + '.weight'], n, name);
      const bias = vector(w[name + '.bias'], n, name);
      return (x: Float32Array) => layerNorm(x, scale, bias);
    }
    const e = normalized ? h : w['enc.0.bias'].length;
    const encode = layer('enc.0', input.length, e);
    const encNorm = norm('enc.1', e),
      outNorm = norm('out_ln', h);
    const ih = linear('gru.weight_ih_l0', 'gru.bias_ih_l0', e, 3 * h);
    const hh = linear('gru.weight_hh_l0', 'gru.bias_hh_l0', h, 3 * h);
    const macros = layer('macro_head', h, MACRO_COUNT);
    const macroEmbedding = matrix(
      w['macro_emb.weight'],
      MACRO_COUNT,
      'macro_emb.weight',
      normalized,
    );
    if (
      normalized &&
      (macroEmbedding[0].length !== 32 || w['delay_head.0.bias']?.length !== (h >= 128 ? 128 : 64))
    )
      throw Error('Invalid conditional delay head');
    const delayInput = new Float32Array(h + macroEmbedding[0].length);
    const delay = layer('delay_head.0', delayInput.length);
    const delayOut = layer('delay_head.2', w['delay_head.0.bias'].length, DELAY_COUNT);
    this.#hidden = new Float32Array(h);
    this.#forward = ({ dense, tokens, validityMask }, hidden) => {
      if (dense.length !== d || tokens.length !== tokenDim || validityMask.length !== capacity)
        throw Error('Inference layout mismatch');
      for (let i = 0; i < d; i++) {
        const z = Math.fround(dense[i] - mean[i]) / std[i];
        input[i] = normalized ? Math.max(-10, Math.min(10, z)) : z;
      }
      input.set(validityMask, d);
      let offset = d + capacity;
      for (const { values, count, width, vocab, token } of embeddings) {
        const id = vocab ? (vocab[tokens[token]] ?? 0) : tokens[token];
        const start = id >= 0 && id < count ? id * width : 0;
        for (let column = 0; column < width; column++) input[offset++] = values[start + column];
      }
      const x = ih(siluInPlace(encNorm(encode(input)))),
        prev = hh(hidden);
      gruStep(x, prev, hidden, hidden);
      const output = outNorm(hidden);
      return {
        macroLogits: macros(output),
        delayLogits: (id: number) => {
          delayInput.set(output);
          delayInput.set(macroEmbedding[id], h);
          const z = delay(delayInput);
          for (let i = 0; i < z.length; i++) z[i] *= 0.5 * (1 + erf(z[i] / Math.SQRT2));
          return delayOut(z);
        },
      };
    };
  }
  /** 更新记忆规则并将隐藏向量清零。 */
  reset(semantics: RecurrentSemantics) {
    this.options.semantics = semantics;
    this.#hidden.fill(0);
  }
  /** 推进 GRU 后先算宏分数，选定宏后应在下次推理前计算延迟。 */
  infer(input: FeatureBuffers) {
    return this.#forward(input, this.#hidden);
  }

  /** 同步推理共享只读权重和临时工作区，每个对手独立保留 GRU 记忆。 */
  fork(): InferenceBackend {
    const hidden = new Float32Array(this.#hidden.length);
    const options = { ...this.options };
    return {
      options,
      reset(semantics) {
        options.semantics = semantics;
        hidden.fill(0);
      },
      infer: (input) => this.#forward(input, hidden),
    };
  }
}
