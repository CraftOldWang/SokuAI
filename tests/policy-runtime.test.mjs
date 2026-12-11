import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { replayStepper } from '../battle/advance-frame.mjs';
import { copy, loadMatchData } from '../battle/engine.mjs';
import { Ha as fighting, Ma as initialize } from '../battle/game-rules.mjs';
import { parseReplayBinary } from '../ml/export-dataset.mjs';
import {
  ENV_DIM,
  SELF_DIM,
  SELF_DIM_V2,
  extractHandCardTokens,
  macroEnvFeatures,
  writeMacroV4CardFeatures,
  writeSelfFeaturesV2,
} from '../ml/features.mjs';
import {
  decodeModel,
  createAgent,
  createMacroRanking,
  loadGRUPolicy,
  loadModel,
  loadPolicy,
  loadSharedModelSource,
  makeRng,
} from '../ml/policy-runtime.mjs';

const vector = (size, value = 0) => Array(size).fill(value);
const matrix = (rows, cols) =>
  Array.from({ length: rows }, (_, row) =>
    Array.from({ length: cols }, (_, col) => Math.fround((((row * 7 + col * 3) % 11) - 5) / 15)),
  );

function fixture(selfDim, envDim) {
  return {
    selfDim,
    envDim,
    selfMean: vector(selfDim),
    selfStd: vector(selfDim, 1),
    envMean: vector(envDim),
    envStd: vector(envDim, 1),
    selfVocab: { 7: 1 },
    oppVocab: { 11: 1 },
    delay: 0,
  };
}

function addLinear(weights, name, rows, cols) {
  weights[`${name}.weight`] = matrix(rows, cols);
  weights[`${name}.bias`] = vector(rows, 0.1);
}

function addNorm(weights, name, size) {
  weights[`${name}.weight`] = vector(size, 1);
  weights[`${name}.bias`] = vector(size, 0.15);
}

test('V1 MLP preserves dot product order, non-float32 bias, tails and previous outputs', () => {
  const json = { ...fixture(SELF_DIM, ENV_DIM), historyOffsets: [0], weights: {} };
  const w = json.weights;
  w['self_act_emb.weight'] = matrix(2, 16);
  w['opp_act_emb.weight'] = matrix(2, 16);
  addLinear(w, 'fc1', 5, SELF_DIM + ENV_DIM + 32);
  addLinear(w, 'fc2', 7, 5);
  addLinear(w, 'fc3', 9, 7);
  addLinear(w, 'dir_head', 9, 9);
  addLinear(w, 'btn_head', 6, 9);
  addNorm(w, 'ln1', 5);
  addNorm(w, 'ln2', 7);
  const own = new Float32Array(SELF_DIM).fill(0.75);
  const env = new Float32Array(ENV_DIM).fill(-0.25);
  const policy = loadPolicy(json);
  const first = policy.forward([own], [env], [7], [11]);

  function linear(x, name) {
    return Float32Array.from(w[`${name}.weight`], (row, r) =>
      row.reduce((sum, value, c) => sum + value * x[c], w[`${name}.bias`][r]),
    );
  }
  function norm(x, name) {
    const mean = x.reduce((a, b) => a + b, 0) / x.length;
    const variance = x.reduce((a, b) => a + (b - mean) * (b - mean), 0) / x.length;
    const inv = 1 / Math.sqrt(variance + 1e-5);
    return x.map((v, i) => (v - mean) * inv * w[`${name}.weight`][i] + w[`${name}.bias`][i]);
  }
  const silu = (x) => x.map((v) => v / (1 + Math.exp(-v)));
  const input = Float32Array.of(
    ...own,
    ...env,
    ...w['self_act_emb.weight'][1],
    ...w['opp_act_emb.weight'][1],
  );
  const fc1 = silu(norm(linear(input, 'fc1'), 'ln1'));
  const fc2 = silu(norm(linear(fc1, 'fc2'), 'ln2'));
  const fc3 = silu(linear(fc2, 'fc3'));
  const second = policy.forward([own.fill(0.25)], [env], [0], [11]);
  assert.notStrictEqual(first.dirLogits, second.dirLogits);
  assert.notStrictEqual(first.btnLogits, second.btnLogits);
  assert.deepEqual(first.dirLogits, linear(fc3, 'dir_head'));
  assert.deepEqual(first.btnLogits, linear(fc3, 'btn_head'));
});

function genericFixture(cards = false) {
  const json = {
    ...fixture(cards ? 115 : 77, 91),
    arch: 'gru_macro',
    macroMode: 'generic',
    macroSchema: cards ? 'generic-macro-v3' : 'generic-macro-v2',
    featureVersion: cards ? 3 : 2,
    charId: 2,
    hiddenDim: 5,
    oppVocab: Object.fromEntries(Array.from({ length: 1024 }, (_, i) => [i, i + 1])),
    weights: {},
  };
  const w = json.weights;
  w['self_act_emb.weight'] = matrix(2, 24);
  w['opp_act_emb.weight'] = matrix(1025, 24);
  w['macro_emb.weight'] = matrix(55, 32);
  w['gru.weight_ih_l0'] = matrix(15, 7);
  w['gru.weight_hh_l0'] = matrix(15, 5);
  w['gru.bias_ih_l0'] = vector(15, Math.fround(0.1));
  w['gru.bias_hh_l0'] = vector(15, Math.fround(0.2));
  if (cards) {
    Object.assign(json, {
      cardVocabSize: 257,
      cardEmbedDim: 8,
      handSlots: 5,
      actionableDecisions: true,
    });
    for (const side of ['self', 'opp']) {
      w[`${side}_card_emb.weight`] = matrix(257, 8);
      w[`${side}_card_emb.weight`][0].fill(0);
    }
  }
  addLinear(w, 'enc.0', 7, json.selfDim + json.envDim + 48 + (cards ? 80 : 0));
  addLinear(w, 'macro_head', 55, 5);
  addLinear(w, 'delay_head.0', 7, 5 + 32);
  addLinear(w, 'delay_head.2', 6, 7);
  addNorm(w, 'enc.1', 7);
  addNorm(w, 'out_ln', 5);
  return json;
}

test('macro forward state and delay logits survive interleaved calls to one policy', () => {
  const json = genericFixture();
  const policy = loadGRUPolicy(json);
  const own = new Float32Array(77).fill(0.5),
    env = new Float32Array(91);
  const h = new Float32Array(5).fill(0.25);
  const first = policy.forward(own, env, 7, 11, h);
  const original = structuredClone(first);
  const delay = policy.delayLogits(first.output, 3);
  const originalDelay = delay.slice();
  const second = policy.forward(own.fill(0.75), env, 0, 3, first.hNext);
  const nextDelay = policy.delayLogits(second.output, 4);
  assert.deepEqual(h, new Float32Array(5).fill(0.25));
  for (const key of ['hNext', 'output', 'macroLogits'])
    assert.notStrictEqual(first[key], second[key]);
  assert.notStrictEqual(first.hNext, h);
  assert.notStrictEqual(delay, nextDelay);
  assert.deepEqual(first, original);
  assert.deepEqual(delay, originalDelay);
  assert.deepEqual(policy.delayLogits(first.output, 3), originalDelay);
});

test('shared exported model weights preserve exact recurrent state and logits', async () => {
  for (const name of [
    'youmu_ppo_macro_v4_3_final',
    'sakuya_ppo_macro_v2_final',
    'sakuya_bc_high2300_v2',
  ]) {
    const path = fileURLToPath(new URL(`../output/ml-models/${name}.json`, import.meta.url));
    const source = await loadSharedModelSource(path);
    for (const value of Object.values(source.packedWeights)) {
      const tensor = Array.isArray(value) ? value[0] : value;
      assert.ok(tensor.buffer instanceof SharedArrayBuffer);
      assert.ok(tensor instanceof Float32Array);
    }
    const [reference, shared] = await Promise.all([
      loadModel(path),
      loadModel(path, () => structuredClone(source)),
    ]);
    const self = Float32Array.from({ length: source.selfDim }, (_, i) => Math.sin(i));
    const env = Float32Array.from({ length: source.envDim }, (_, i) => Math.cos(i));
    const cards = Uint16Array.of(1, 7, 10, 4, 0);
    let hidden = new Float32Array(reference.hiddenDim);
    for (let i = 0; i < 32; i++) {
      const expected = reference.forward(self, env, i * 11, i * 7, hidden, cards, cards);
      const actual = shared.forward(self, env, i * 11, i * 7, hidden, cards, cards);
      assert.ok(Object.values(expected).every((values) => values.every(Number.isFinite)));
      assert.deepEqual(actual, expected);
      if (reference.delayLogits) {
        assert.deepEqual(
          shared.delayLogits(actual.output, i),
          reference.delayLogits(expected.output, i),
        );
      }
      hidden = expected.hNext;
    }
  }
});

const rivals = [
  [2, 'sakuya_ppo_macro_v2_final'],
  [6, 'remilia_ppo_macro_v2_final'],
  [13, 'iku_ppo_macro_v1_final'],
];

async function rivalReplay(charId, model) {
  const corpus = new URL(
    `../output/external-replays/${charId === 13 ? 'soku-iku-high' : 'soku-top10-high'}/`,
    import.meta.url,
  );
  const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
  const row = manifest.replays.find(
    (row) => row.verified.ok && row.characters.includes(5) && row.characters.includes(charId),
  );
  const replay = parseReplayBinary(await readFile(new URL(row.file, corpus)));
  const data = await loadMatchData(replay.player1.character.id, replay.player2.character.id);
  const side = Number(replay.player2.character.id === charId);
  const policy = await loadModel(
    fileURLToPath(new URL(`../output/ml-models/${model}.json`, import.meta.url)),
  );
  return { replay, data, side, policy };
}

function trackedRival(policy, data, side, lazyMask) {
  const runtime = policy.macroRuntime;
  let boundary, launch, forward;
  const agent = createAgent(
    {
      ...policy,
      macroRuntime: {
        ...runtime,
        createMacroExecutor(options) {
          const executor = runtime.createMacroExecutor(options);
          return {
            ...executor,
            needsDecision(state) {
              return (boundary = executor.needsDecision(state));
            },
            startMacro(state, macro, delay) {
              launch = { macro, delay };
              executor.startMacro(state, macro, delay);
            },
          };
        },
      },
      forward(...args) {
        const result = policy.forward(...args);
        forward = { hidden: args[4].slice(), next: result.hNext.slice() };
        return result;
      },
    },
    { data, side, lazyMask, temp: 0, rng: makeRng(1) },
  );
  return (state) => {
    boundary = false;
    launch = forward = undefined;
    const word = agent.word(state);
    return { word, boundary, forced: boundary && launch === undefined, launch, forward };
  };
}

test('generic V3 feeds exact V4 card observations and matches eager greedy decisions', async () => {
  const { replay, data, side } = await rivalReplay(...rivals[0]);
  const json = genericFixture(true);
  assert.equal(json.weights['enc.0.weight'][0].length, 334);
  assert.throws(() => loadGRUPolicy({ ...json, featureVersion: 2 }), /card embedding layout/);
  assert.throws(
    () => loadGRUPolicy({ ...json, macroSchema: 'generic-macro-v2' }),
    /observation schema/,
  );
  const policy = await decodeModel(json);
  assert.equal(policy.hasCardTokens, true);
  assert.equal(policy.macroMaskIndependent, true);
  const state = initialize(replay, data, {});
  const tick = replayStepper(state, data);
  const inputs = [replay.player1.inputWords, replay.player2.inputWords];
  let observed = 0,
    nonempty = 0,
    launches = 0;
  const observedPolicy = {
    ...policy,
    forward(self, env, selfAct, oppAct, hidden, selfCards, oppCards) {
      const expected = new Float32Array(38);
      writeMacroV4CardFeatures(expected, 0, state, side);
      assert.deepEqual(self.subarray(77), expected);
      assert.deepEqual({ selfCards, oppCards }, extractHandCardTokens(state, side));
      nonempty += Number(selfCards.some(Boolean) || oppCards.some(Boolean));
      observed++;
      return policy.forward(self, env, selfAct, oppAct, hidden, selfCards, oppCards);
    },
  };
  const eager = trackedRival(observedPolicy, data, side, false);
  const lazy = trackedRival(observedPolicy, data, side, true);
  let frames = 0;
  while (frames < 2100 && state.inputIndex < replay.frameCount) {
    const index = state.inputIndex;
    if (state.matchState === fighting) {
      const expected = eager(copy(state));
      const actual = lazy(copy(state));
      assert.deepEqual(
        { ...actual, forward: expected.forward ? actual.forward : undefined },
        expected,
      );
      launches += Number(Boolean(actual.launch));
      frames++;
    }
    tick(inputs[0][index], inputs[1][index]);
  }
  assert.equal(frames, 2100);
  assert.ok(observed && nonempty && launches);
});

for (const [charId, model] of rivals) {
  test(`lazy greedy matches ${model} across 2,100 fighting frames`, async (t) => {
    const { replay, data, side, policy } = await rivalReplay(charId, model);
    const cases = charId === 2 ? [true, false] : [true];
    for (const skipForcedObservation of cases) {
      const options = { ...policy, skipForcedObservation };
      const full = trackedRival(options, data, side, false);
      const lazy = trackedRival(options, data, side, true);
      const state = initialize(replay, data, {});
      const tick = replayStepper(state, data);
      const inputs = [replay.player1.inputWords, replay.player2.inputWords];
      const tape = [],
        lazyTape = [];
      let expectedHidden = new Float32Array(policy.hiddenDim);
      let round,
        forced = 0,
        decisions = 0,
        singleForcedObservations = 0;
      while (tape.length < 2100 && state.inputIndex < replay.frameCount) {
        const index = state.inputIndex;
        if (state.matchState === fighting) {
          if (round !== state.currentRound) expectedHidden.fill(0);
          round = state.currentRound;
          const reference = full(copy(state));
          const actual = lazy(copy(state));
          const info = `${model}/${index}`;
          assert.equal(actual.boundary, reference.boundary, info);
          assert.equal(actual.forced, reference.forced, info);
          assert.deepEqual(actual.launch, reference.launch, info);
          if (actual.forward) assert.deepEqual(actual.forward.hidden, expectedHidden, info);
          if (reference.forward) {
            assert.deepEqual(actual.forward, reference.forward, info);
            expectedHidden = reference.forward.next;
            singleForcedObservations += Number(reference.forced);
          }
          decisions += Number(Boolean(reference.launch));
          forced += Number(reference.forced);
          tape.push(reference.word);
          lazyTape.push(actual.word);
        }
        tick(inputs[0][index], inputs[1][index]);
      }
      assert.equal(tape.length, 2100);
      assert.deepEqual(lazyTape, tape);
      assert.ok(decisions && forced);
      assert.equal(singleForcedObservations > 0, !skipForcedObservation);
      t.diagnostic(
        JSON.stringify({
          skipForcedObservation,
          frames: tape.length,
          decisions,
          forced,
          singleForcedObservations,
        }),
      );
    }
  });
}

test('Gumbel-Max matches masked softmax on real Sakuya states', async (t) => {
  const { replay, data, side, policy } = await rivalReplay(...rivals[0]);
  const runtime = policy.macroRuntime;
  const state = initialize(replay, data, {});
  const tick = replayStepper(state, data);
  const options = { data, charId: policy.charId };
  const inputs = [replay.player1.inputWords, replay.player2.inputWords];
  const cases = new Map([
    ['grounded', null],
    ['airborne', null],
    ['cancel', null],
  ]);
  let hidden = new Float32Array(policy.hiddenDim);
  while ([...cases.values()].some((value) => !value) && state.inputIndex < replay.frameCount) {
    const index = state.inputIndex;
    if (state.matchState === fighting && index % 11 === 0) {
      const frame = copy(state);
      const p = frame.players[side],
        q = frame.players[1 - side];
      const masks = runtime.extractMacroMasks(frame, side, options);
      if (masks.legalMacroCount > 4) {
        const self = new Float32Array(policy.selfDim);
        writeSelfFeaturesV2(frame, side, self.subarray(0, SELF_DIM_V2));
        runtime.extractMacroExtraFeatures(frame, side, options, self.subarray(SELF_DIM_V2));
        const env = macroEnvFeatures(frame, side, policy.envDim, data);
        const result = policy.forward(self, env, p.actionId, q.actionId, hidden);
        hidden = result.hNext;
        const kind = masks.isCancelContext ? 'cancel' : p.positionY > 0 ? 'airborne' : 'grounded';
        if (!cases.get(kind)) cases.set(kind, { frame, masks, logits: result.macroLogits });
      }
    }
    tick(inputs[0][index], inputs[1][index]);
  }
  const samples = 20_000;
  for (const [kind, fixture] of cases) {
    assert.ok(fixture, kind);
    const { frame, masks, logits } = fixture;
    for (const temp of [0.6, 1.0]) {
      const rank = createMacroRanking(logits.length, temp, makeRng(27));
      const counts = new Uint32Array(logits.length);
      const session = runtime.createLazyPlanSession(frame, side, options);
      for (let i = 0; i < samples; i++) {
        const macro = rank(logits).find(session.planSingleMacro);
        assert.equal(masks.macroMask[macro], 1, 'Illegal Gumbel-Max selection');
        counts[macro]++;
      }
      const peak = Math.max(...logits.filter((_, i) => masks.macroMask[i]));
      const weights = Array.from(logits, (logit, i) =>
        masks.macroMask[i] ? Math.exp((logit - peak) / temp) : 0,
      );
      const total = weights.reduce((sum, value) => sum + value, 0);
      const errors = weights.map((value, i) => Math.abs(counts[i] / samples - value / total));
      const maxError = Math.max(...errors),
        tv = errors.reduce((sum, value) => sum + value, 0) / 2;
      assert.ok(maxError < 0.015 && tv < 0.02, JSON.stringify({ kind, temp, maxError, tv }));
      t.diagnostic(JSON.stringify({ kind, frame: frame.frame, temp, samples, maxError, tv }));
    }
  }
});
