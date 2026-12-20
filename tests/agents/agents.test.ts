import { migratedActor } from '../helpers/migrated-actor.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { modelFingerprints, computeContractFingerprint } from '../../contracts/index.ts';
import { createLayout, allocateObservation } from '../../features/index.ts';
import { MACRO_COUNT, DELAY_COUNT } from '../../macro/vocabulary.ts';
import {
  NeuralFrameAgent,
  decodeMacroModel,
  normalDefenseProfiles,
  type ModelSource,
  type FrameView,
  type InferenceBackend,
} from '../../agents/index.ts';
import { runMatch, MacroEnv, buildOpponent, type Decision } from '../../env/index.ts';
import { checkImports } from '../helpers/phase2-imports.ts';
import { recurrentFixture, matrix } from '../helpers/policy-fixtures.mjs';
import { createAgent, decodeModel, loadModel } from '../../agents/neural/policy.ts';
import { JsMacroBackend } from '../../agents/neural/backend.ts';
import { verifyModelContracts } from '../../agents/neural/checkpoint.ts';

const data = await loadMatchData();
const layout = createLayout(['self', 'actions']);
/** 按指定布局构造小型配方模型。 */
function model(features = layout): ModelSource {
  const fixture = recurrentFixture({ charId: 5 });
  const weights: ModelSource['weights'] = fixture.weights;
  weights['enc.0.weight'] = matrix(7, features.denseDim + 48);
  return {
    arch: 'gru_macro',
    weights,
    hiddenDim: fixture.hiddenDim,
    fingerprints: modelFingerprints(),
    recipe: {
      blockIds: features.blockIds,
      layoutFingerprint: features.fingerprint,
      macroMode: 'youmu',
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
      embeddings: [
        { table: 'self_act_emb.weight', vocab: fixture.selfVocab },
        { table: 'opp_act_emb.weight', vocab: fixture.oppVocab },
      ],
    },
  };
}
test('旧版妖梦与通用对手的腾空列恒零，等待每四帧重新决策', async () => {
  for (const name of ['youmu_ppo_macro_v5_3_final', 'sakuya_ppo_macro_v3_4_normal_final']) {
    const policy = await loadModel(migratedActor(`models/${name}.json`));
    const pair = await loadMatchData(policy.charId, 5);
    const state = startMatch(pair, policy.charId, 7, 14, 5);
    const seen: number[][] = [];
    const agent = createAgent(
      {
        ...policy,
        /** 在归一化前记录两列，固定选择等待以测量决策间隔。 */
        forward(self: Float32Array, env: Float32Array) {
          seen.push([self[3], env[4]]);
          const macroLogits = new Float32Array(MACRO_COUNT);
          macroLogits[0] = 1;
          return { macroLogits, hNext: new Float32Array(policy.hiddenDim) };
        },
      },
      { data: pair, side: 0, rng: Math.random, temp: 0 },
    );
    for (const player of state.players) player.positionY = 120;
    for (let i = 0; i <= 4; i++) {
      agent.word(state);
      assert.equal(agent.macroDecisions, i < 4 ? 1 : 2);
      state.frame++;
    }
    assert.deepEqual(seen, [
      [0, 0],
      [0, 0],
    ]);
  }
});

test('配方模型按实际离地状态观察双方，等待每帧重新决策', async (t) => {
  const source = model(createLayout(['self', 'environment', 'actions']));
  const policy = await decodeModel(source);
  const seen: number[][] = [];
  t.mock.method(
    JsMacroBackend.prototype,
    'infer',
    ({ dense }: ReturnType<typeof allocateObservation>) => {
      seen.push([dense[3], dense[29 + 4]]);
      const macroLogits = new Float32Array(MACRO_COUNT);
      macroLogits[0] = 1;
      return { macroLogits, delayLogits: new Float32Array(DELAY_COUNT) };
    },
  );
  const agent = createAgent(policy, { data, side: 0, rng: Math.random, temp: 0 });
  const state = startMatch(data);
  for (const side of [0, 1]) {
    state.players[side].positionY = 120;
    state.players[1 - side].positionY = 0;
    agent.word({ ...state });
    state.frame++;
  }
  assert.equal(agent.macroDecisions, 2);
  assert.deepEqual(seen, [
    [1, 0],
    [0, 1],
  ]);
});
test('交错权重与逐行点积逐位一致，覆盖尾行和重复推理', async () => {
  const { interleaveRows, linearInterleaved } = await import('../../agents/neural/kernels.ts');
  for (const rows of [6, 8, 16, 55, 256]) {
    const x = Float32Array.from({ length: 37 }, (_, j) => Math.sin(j));
    const bias = Float32Array.from({ length: rows }, (_, j) => Math.cos(j));
    const weights = Float32Array.from({ length: rows * x.length }, (_, j) => Math.cos(j / 3));
    const expected = bias.map((b, i) => {
      let sum = b;
      for (let j = 0; j < x.length; j++) sum += weights[i * x.length + j] * x[j];
      return sum;
    });
    const packed = interleaveRows(weights, rows);
    assert.deepEqual(linearInterleaved(x, packed, bias), expected);
    assert.deepEqual(linearInterleaved(x, packed, bias, new Float32Array(rows)), expected);
  }
});

test('pre-schema-2 registry digests survive appended blocks', () => {
  for (const observationFingerprint of [
    '7a938aa2babd9da72de6d7cd2c7bd2452a5b11ee92b6c5f333b47c2072ef8b80',
    'ecce9dcb6bcd7a279d702c5314a35bc3fb995e9169cf9386843fbcad5d98d56f',
  ]) {
    const fingerprints = { ...modelFingerprints(), observationFingerprint };
    verifyModelContracts(fingerprints);
    decodeMacroModel({ ...model(), fingerprints });
  }
});

test('recipe GRU validates contracts, normalization and layout, and resets its hidden state', () => {
  const source = model();
  const backend = decodeMacroModel(source);
  const input = allocateObservation(layout);
  input.dense[0] = 0.5;
  const result = backend.infer(input);
  assert.equal(result.macroLogits.length, MACRO_COUNT);
  assert.ok(typeof result.delayLogits === 'function');
  assert.equal(result.delayLogits(2).length, DELAY_COUNT);
  assert.notDeepEqual(backend.infer(input).macroLogits, result.macroLogits);
  backend.reset(source.recipe.recurrentSemantics);
  assert.deepEqual(backend.infer(input).macroLogits, result.macroLogits);
  assert.throws(() => decodeMacroModel({ ...source, denseStd: [0] }), /shape/);
  assert.throws(
    () =>
      decodeMacroModel({ ...source, recipe: { ...source.recipe, blockIds: ['actions', 'self'] } }),
    /fingerprint/,
  );
  for (const key of Object.keys(source.fingerprints) as (keyof ModelSource['fingerprints'])[]) {
    assert.throws(
      () =>
        decodeMacroModel({
          ...source,
          fingerprints: { ...source.fingerprints, [key]: '0'.repeat(64) },
        }),
      /fingerprint/,
    );
  }
});
test('Lua, recipe GRU and all five scripted profiles play through the shared match loop', async () => {
  const neural = await buildOpponent({ type: 'neural', backend: decodeMacroModel(model()) });
  const lua = await buildOpponent({ type: 'lua', scriptId: 'local-youmu-normal' });
  const opponents = [lua];
  for (const profile of normalDefenseProfiles)
    opponents.push(await buildOpponent({ type: 'scripted', profile }));
  for (const opponent of opponents) {
    const result = await runMatch({
      data,
      seed: 17,
      runtime: new LocalSimulatorRuntime(startMatch(data), data),
      agents: [neural, opponent],
      maxFrames: 12,
    });
    assert.equal(result.rounds[0].frames, 12);
    assert.equal(result.inputPairs.length, 12);
  }
});

test('real KO, intermission and forced macro ticks have identical recurrence and inputs', async () => {
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  initial.players[1].hp = 1;
  const context = { side: 0 as const, data, seed: 1, charId: 5 };
  for (const resetOnRound of [true, false])
    for (const observeForcedSpan of [true, false]) {
      const semantics = { resetOnRound, observeForcedSpan };
      const actor: string[] = [],
        rollout: string[] = [];
      const logits = new Float32Array(MACRO_COUNT);
      logits[28] = 1;
      const backend: InferenceBackend = {
        reset: () => actor.push('reset'),
        infer: (input) => {
          actor.push(input.tokens.join());
          return { macroLogits: logits, delayLogits: new Float32Array(DELAY_COUNT) };
        },
      };
      const agent = new NeuralFrameAgent(backend, { layout, semantics });
      agent.reset(context);
      let finalFrame: FrameView | undefined;
      let frames = 0,
        forced = 0,
        decisions = 0;
      const env = new MacroEnv({
        data,
        layout,
        semantics,
        horizon: 1800,
        gamma: 1,
        opponent: await buildOpponent({ type: 'noop' }),
        recurrent: {
          reset: () => rollout.push('reset'),
          observe: (input, locked) => {
            rollout.push(input.tokens.join());
            if (locked) forced++;
            else decisions++;
          },
        },
        observers: [
          {
            onFrame({ before, after, inputs }) {
              finalFrame = after;
              assert.equal(agent.step(before), inputs[0]);
              frames++;
            },
          },
        ],
      });
      let decision: Decision = env.reset({ kind: 'drill', initial, seed: 1 });
      const round = decision.round;
      for (let i = 0; i < 30 && decision.round === round; i++) {
        const macroId = decision.masks.macroMask[28] ? 28 : decision.masks.macroMask.indexOf(1);
        const t = env.step({ macroId, delayBucket: 0 });
        assert.equal(t.finalObservation, null);
        decision = t.next;
      }
      assert.notEqual(decision.round, round);
      assert.equal(decision.resetRecurrent, resetOnRound);
      assert.equal(rollout.filter((v) => v === 'reset').length, resetOnRound ? 2 : 1);
      assert.equal(forced, observeForcedSpan ? frames + 1 - decisions : 0);
      assert.ok(frames > decisions);
      // Consume the first decision of the next round on both paths.
      assert.ok(finalFrame);
      agent.step(finalFrame);
      assert.deepEqual(actor, rollout);
    }
});
test('agents use only lower layers', () =>
  checkImports('agents', ['battle', 'features', 'macro', 'contracts', 'metrics']));

test('legacy transport fingerprints are ignored and cached opponents have independent GRUs', () => {
  const source = model();
  const fingerprints = { ...source.fingerprints, workerProtocolFingerprint: '0'.repeat(64) };
  const backend = decodeMacroModel({ ...source, fingerprints });
  const modelFingerprint = computeContractFingerprint({
    arch: source.arch,
    hiddenDim: source.hiddenDim,
    macroMode: source.recipe.macroMode,
    layoutFingerprint: source.recipe.layoutFingerprint,
    ...source.fingerprints,
  });
  assert.throws(
    () =>
      decodeMacroModel({
        ...source,
        modelFingerprint,
        recipe: { ...source.recipe, macroMode: 'generic' },
      }),
    /fingerprint/,
  );
  const first = backend.fork(),
    second = backend.fork();
  const obs = allocateObservation(layout);
  const initial = first.infer(obs).macroLogits;
  assert.notDeepEqual(first.infer(obs).macroLogits, initial);
  assert.deepEqual(second.infer(obs).macroLogits, initial);
});

test('opponent factory parses an unchanged actor once and refreshes replaced weights', async (t) => {
  const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const dir = await mkdtemp(join(tmpdir(), 'actor-cache-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const modelPath = join(dir, 'model.json');
  const raw = JSON.stringify(model());
  await writeFile(modelPath, raw);
  const parse = t.mock.method(JSON, 'parse');
  const build = () => buildOpponent({ type: 'neural', modelPath });
  assert.notEqual(await build(), await build());
  assert.equal(parse.mock.calls.filter((c) => c.arguments[0] === raw).length, 1);
  const rival = recurrentFixture({ cards: true, charId: 0 });
  // 固定首选普通攻击，次帧进入硬直，按键必须随原地推进的战局变化。
  const bias = (rival.weights as Record<string, number[]>)['macro_head.bias'];
  bias[28] = 100;
  const legacy = JSON.stringify({ ...rival, skipForcedObservation: true });
  await writeFile(modelPath, legacy);
  const a = await build();
  const b = await build();
  assert.equal(parse.mock.calls.filter((c) => c.arguments[0] === legacy).length, 1);
  const pair = await loadMatchData(5, 0);
  const runtime = new LocalSimulatorRuntime(startMatch(pair, 5, 7, 14, 0), pair);
  const context = { data: pair, side: 1 as const, seed: 7, charId: 0 };
  a.reset(context);
  b.reset(context);
  const frame = () => ({ ...runtime.getView(), state: runtime.borrowFrameState() });
  const word = a.step(frame());
  assert.equal(word, 16);
  assert.equal(a.step(frame()), word);
  assert.equal(b.step(frame()), word);
  runtime.step(0, word);
  assert.notEqual(a.step(frame()), word);
  assert.throws(() => a.reset({ ...context, charId: 5 }), /character mismatch/);
  await writeFile(modelPath, '{}');
  await assert.rejects(build(), /gru_macro/);
});

test('full-match evaluation preserves each GRU and applies resetOnRound at the second round', async (t) => {
  const { simulate, playerMetadata } = await import('../../ml/eval/match.ts');
  const infer = JsMacroBackend.prototype.infer;
  const fresh = decodeMacroModel(model());
  const seen = new Set<InstanceType<typeof JsMacroBackend>>();
  let round = 0;
  const secondRound = new Map<InstanceType<typeof JsMacroBackend>, boolean>();
  t.mock.method(
    JsMacroBackend.prototype,
    'infer',
    function (
      this: InstanceType<typeof JsMacroBackend>,
      obs: ReturnType<typeof allocateObservation>,
    ) {
      const result = infer.call(this, obs);
      seen.add(this);
      if (round === 1 && !secondRound.has(this)) {
        fresh.reset(model().recipe.recurrentSemantics);
        const expected = infer.call(fresh, obs);
        secondRound.set(
          this,
          Array.from(expected.macroLogits).every((v, i) => v === result.macroLogits[i]),
        );
      }
      const macroLogits = new Float32Array(MACRO_COUNT);
      macroLogits[28] = 1;
      return { macroLogits, delayLogits: new Float32Array(DELAY_COUNT) };
    },
  );
  for (const resetOnRound of [false, true]) {
    seen.clear();
    secondRound.clear();
    round = 0;
    const source = model();
    source.recipe.recurrentSemantics = { resetOnRound, observeForcedSpan: false };
    const policy = await decodeModel(source);
    const result = await simulate(
      {
        seed: 7,
        mode: 'full-match',
        maxFrames: 20,
        matchFrameLimit: 1600,
        temp: 0,
        oppTemp: 0,
        onFrame(_, state) {
          round = state.currentRound;
          if (round === 0) {
            state.players[0].positionX = 600;
            state.players[1].positionX = 635;
            state.players[1].hp = 100;
          }
        },
      },
      {
        player1: playerMetadata([], 0),
        player2: playerMetadata([], 1),
        randomSeed: 7,
        postPlayer: 1,
        stageId: 14,
        musicId: 43,
      },
      data,
      policy,
      policy,
    );
    assert.equal(result.rounds.length, 2);
    assert.equal(seen.size, 2);
    assert.deepEqual([...secondRound.values()], [resetOnRound, resetOnRound]);
  }
});

test('macro GRU requires explicit dense delay metadata and a complete delay head', async () => {
  const model = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  await assert.rejects(decodeModel({ ...model, delayBuckets: undefined }), /delay buckets/);
  await assert.rejects(
    decodeModel({ ...model, delayBuckets: [0, 1, 2, 4, 8, 14] }),
    /delay buckets/,
  );
  await assert.rejects(
    decodeModel({ ...model, weights: { ...model.weights, 'delay_head.2.bias': Array(6).fill(0) } }),
    /delay head/,
  );
});
