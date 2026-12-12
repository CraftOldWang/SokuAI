import { layerNorm, siluInPlace, erf, gruStep } from './kernels.ts';
import type { FeatureBuffers, FeatureLayout } from '../../features/index.ts';
import type { RecurrentSemantics } from '../../contracts/index.ts';
import { MACRO_COUNT, DELAY_COUNT } from '../../macro/vocabulary.ts';
import type { MacroOptions } from './macro-controller.ts';

export interface InferenceResult {
  macroLogits: ArrayLike<number>;
  delayLogits: ArrayLike<number> | ((macroId: number) => ArrayLike<number>);
}
export interface InferenceBackend {
  readonly options?: MacroOptions;
  reset(semantics: RecurrentSemantics): void;
  infer(input: FeatureBuffers): InferenceResult;
}
export type Tensor = number[] | number[][] | Float32Array;
export interface MacroRecipe {
  blockIds: readonly string[];
  layoutFingerprint: string;
  macroMode: 'generic' | 'youmu';
  holdCadence?: number;
  recurrentSemantics: RecurrentSemantics;
  /** In layout token order. Unmapped IDs select row zero. */
  embeddings: readonly { table: string; vocab?: Record<number, number> }[];
}
export interface MacroModel {
  arch: 'gru_macro';
  recipe: MacroRecipe;
  hiddenDim: number;
  denseMean?: number[];
  denseStd?: number[];
  weights: Record<string, Tensor>;
}
function vector(raw: Tensor, length: number, name: string) {
  if (!raw || raw.length !== length || Array.isArray(raw[0]))
    throw Error('Invalid tensor shape ' + name);
  const values = Float32Array.from(raw as ArrayLike<number>);
  if (!values.every(Number.isFinite)) throw Error('Non-finite tensor ' + name);
  return values;
}
function matrix(raw: Tensor, rows: number, name: string) {
  if (!Number.isSafeInteger(rows) || rows <= 0 || !raw?.length)
    throw Error('Invalid matrix ' + name);
  if (Array.isArray(raw[0])) {
    const values = raw as number[][];
    if (values.length !== rows || !values[0].length) throw Error('Invalid matrix shape ' + name);
    return values.map((row) => vector(row, values[0].length, name));
  }
  const width = raw.length / rows;
  if (!Number.isInteger(width)) throw Error('Invalid matrix width ' + name);
  const values = vector(raw, raw.length, name);
  return Array.from({ length: rows }, (_, i) => values.subarray(i * width, (i + 1) * width));
}
// PyTorch GRU gate order is reset, update, candidate. The next step receives
// the unnormalized hidden state; only the two output heads see layer norm.
export class JsMacroBackend implements InferenceBackend {
  readonly options: MacroOptions;
  readonly #hidden: Float32Array;
  readonly #forward: (input: FeatureBuffers) => InferenceResult;
  constructor(model: MacroModel, layout: FeatureLayout) {
    const { weights: w, recipe, hiddenDim: h } = model;
    this.options = {
      layout,
      semantics: recipe.recurrentSemantics,
      macroMode: recipe.macroMode,
      holdCadence: recipe.holdCadence,
    };
    if (!Number.isSafeInteger(h) || h < 1) throw Error('Invalid GRU hidden size');
    const { denseDim: d, entityCapacity: capacity, tokenDim } = layout;
    if (recipe.embeddings.length !== tokenDim) throw Error('Token embedding layout mismatch');
    const tables = new Map<string, Float32Array[]>();
    const embeddings = recipe.embeddings.map(({ table, vocab }) => {
      if (!tables.has(table)) tables.set(table, matrix(w[table], w[table]?.length, table));
      const rows = tables.get(table)!;
      if (vocab && Object.values(vocab).some((id) => !Number.isInteger(id) || !rows[id]))
        throw Error('Invalid embedding vocabulary');
      return { rows, vocab };
    });
    const mean = model.denseMean ? vector(model.denseMean, d, 'denseMean') : new Float32Array(d);
    const std = model.denseStd
      ? vector(model.denseStd, d, 'denseStd')
      : new Float32Array(d).fill(1);
    if (std.some((v) => v <= 0)) throw Error('Invalid normalization scale');
    const input = new Float32Array(
      d + capacity + embeddings.reduce((n, e) => n + e.rows[0].length, 0),
    );
    function linear(weight: string, bias: string, width: number, n: number) {
      const rows = matrix(w[weight], n, weight);
      if (rows[0].length !== width) throw Error('Invalid input width ' + weight);
      const b = vector(w[bias], n, bias);
      return (x: Float32Array) => {
        const out = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          let sum = b[i];
          for (let j = 0; j < width; j++) sum += rows[i][j] * x[j];
          out[i] = sum;
        }
        return out;
      };
    }
    const layer = (name: string, width: number, n = w[name + '.bias']?.length) =>
      linear(name + '.weight', name + '.bias', width, n);
    function norm(name: string, n: number) {
      const scale = vector(w[name + '.weight'], n, name);
      const bias = vector(w[name + '.bias'], n, name);
      return (x: Float32Array) => layerNorm(x, scale, bias);
    }
    const encode = layer('enc.0', input.length);
    const e = w['enc.0.bias'].length;
    const encNorm = norm('enc.1', e),
      outNorm = norm('out_ln', h);
    const ih = linear('gru.weight_ih_l0', 'gru.bias_ih_l0', e, 3 * h);
    const hh = linear('gru.weight_hh_l0', 'gru.bias_hh_l0', h, 3 * h);
    const macros = layer('macro_head', h, MACRO_COUNT);
    const macroEmbedding = matrix(w['macro_emb.weight'], MACRO_COUNT, 'macro_emb.weight');
    const delayInput = new Float32Array(h + macroEmbedding[0].length);
    const delay = layer('delay_head.0', delayInput.length);
    const delayOut = layer('delay_head.2', w['delay_head.0.bias'].length, DELAY_COUNT);
    const hidden = (this.#hidden = new Float32Array(h));
    this.#forward = ({ dense, tokens, validityMask }) => {
      if (dense.length !== d || tokens.length !== tokenDim || validityMask.length !== capacity)
        throw Error('Inference layout mismatch');
      for (let i = 0; i < d; i++) input[i] = Math.fround(dense[i] - mean[i]) / std[i];
      input.set(validityMask, d);
      let offset = d + capacity;
      for (let i = 0; i < tokenDim; i++) {
        const { rows, vocab } = embeddings[i];
        const row = rows[vocab ? (vocab[tokens[i]] ?? 0) : tokens[i]] ?? rows[0];
        input.set(row, offset);
        offset += row.length;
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
  reset(semantics: RecurrentSemantics) {
    this.options.semantics = semantics;
    this.#hidden.fill(0);
  }
  infer(input: FeatureBuffers) {
    return this.#forward(input);
  }
}
