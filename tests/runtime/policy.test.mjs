import { evaluationDecks } from '../../ml/eval/decks.ts';
// 验证模型推理、动作采样和延迟遮罩的一致性，以及评测对局的牌组选择和统计。
import { inferenceModelPath } from '../../ml/eval/model-paths.ts';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { migratedActor } from '../helpers/migrated-actor.ts';
import { replayStepper } from '../../battle/engine.ts';
import { copy, loadMatchData, advance, startMatch } from '../../battle/engine.ts';
import { fighting, initialize } from '../../battle/queries/replay.ts';
import { parseReplayBinary, selectCharacterReplays } from '../../ml/datasets/replay-io.ts';
import {
  ENV_DIM,
  SELF_DIM,
  SELF_DIM_V2,
  extractHandCardTokens,
  macroEnvFeatures,
  writeMacroV4CardFeatures,
  writeSelfFeaturesV2,
} from '../../features/frame.ts';
import {
  decodeModel,
  createAgent,
  createMacroRanking,
  loadGRUPolicy,
  loadModel,
  loadPolicy,
  loadSharedModelSource,
  makeRng,
} from '../../agents/neural/policy.ts';
import { godDeck } from '../../agents/lua/god-ai-decks.ts';
import {
  DEFAULT_DECKS,
  MAINSTREAM_YOUMU_DECKS,
  trainingDecks,
} from '../../scenarios/decks/index.ts';
import { attackConcentration } from '../../ml/eval/benchmarks/eval-bot.ts';
import { MACRO_NAMES } from '../../features/youmu.ts';
import { getMainstreamOpponentDeck } from '../../scenarios/decks/catalog.ts';
import { auditStep, newAudit } from '../../ml/eval/audits/combat-audit.ts';
import { createMacroExecutor, MACRO_NAMES as GENERIC_NAMES } from '../../features/generic.ts';
import { deckSamples } from '../helpers/deck-samples.mjs';

import {
  vector,
  matrix,
  fixture,
  addLinear,
  addNorm,
  recurrentFixture,
} from '../helpers/policy-fixtures.mjs';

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

test('macro forward state and delay logits survive interleaved calls to one policy', () => {
  const json = recurrentFixture();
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
    'youmu_ppo_macro_v5_1_final',
    'sakuya_ppo_macro_v3_4_normal_final',
    'youmu_ppo_macro_v5_3_final',
  ]) {
    const path = migratedActor(inferenceModelPath(name));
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
  [2, 'sakuya_ppo_macro_v3_4_normal_final'],
  [6, 'remilia_ppo_macro_v3_4_normal_final'],
  [13, 'iku_ppo_macro_v3_4_normal_final'],
];

test('frozen v5.3 and v3.4 actors receive legacy widths, zero airborne inputs and cadence 4', async () => {
  for (const [character, name, selfWidth, envWidth] of [
    [5, 'youmu_ppo_macro_v5_3_final', 142, 215],
    [2, 'sakuya_ppo_macro_v3_4_normal_final', 115, 91],
  ]) {
    const policy = await loadModel(migratedActor(inferenceModelPath(name)));
    const data = await loadMatchData(character, 5);
    const state = startMatch(data, character, 7, 14, 5);
    for (const p of state.players) p.positionY = 90;
    let observed = false;
    const agent = createAgent(
      {
        ...policy,
        macroRuntime: {
          ...policy.macroRuntime,
          createMacroExecutor(options) {
            assert.equal(options.basicHoldCadence, 4);
            return policy.macroRuntime.createMacroExecutor(options);
          },
        },
        forward(self, env, ...rest) {
          assert.deepEqual([self.length, env.length, self[3], env[4]], [selfWidth, envWidth, 0, 0]);
          observed = true;
          return policy.forward(self, env, ...rest);
        },
      },
      { data, side: 0, temp: 0, rng: makeRng(7) },
    );
    agent.word(state);
    assert.ok(observed);
  }
});

async function rivalReplay(charId, model) {
  const corpus = new URL(
    `../../data/web-collect-rep/${charId === 13 ? 'soku-iku-high' : 'soku-top10-high'}/`,
    import.meta.url,
  );
  const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
  const row = manifest.replays.find(
    (row) => row.verified.ok && row.characters.includes(5) && row.characters.includes(charId),
  );
  const replay = parseReplayBinary(await readFile(new URL(row.file, corpus)));
  const data = await loadMatchData(replay.player1.character.id, replay.player2.character.id);
  const side = Number(replay.player2.character.id === charId);
  const policy = await loadModel(migratedActor(inferenceModelPath(model)));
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
  const json = recurrentFixture({ cards: true });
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

test('正温度下攻击硬直跳过网络时仍按原顺序消耗全部宏的随机数', async () => {
  const data = await loadMatchData(7, 5);
  const state = startMatch(data, 7, 7, 14, 5);
  const tick = replayStepper(state, data);
  const policy = await decodeModel(recurrentFixture({ cards: true, charId: 7 }));
  const random = makeRng(23);
  let draws = 0,
    forwards = 0,
    skipped = 0;
  const agent = createAgent(
    {
      ...policy,
      skipForcedObservation: true,
      forward(...args) {
        forwards++;
        return policy.forward(...args);
      },
    },
    {
      data,
      side: 0,
      temp: 0.55,
      lazyMask: true,
      rng() {
        draws++;
        return random();
      },
    },
  );
  for (let frame = 0; frame < 120; frame++) {
    const previous = forwards;
    draws = 0;
    agent.word(state);
    if (draws && forwards === previous) {
      assert.equal(draws, GENERIC_NAMES.length);
      skipped++;
    }
    tick([8, 2, 42][frame - 16] ?? 0, 0);
  }
  assert.ok(skipped > 0 && forwards > 0);
});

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

const data = await loadMatchData(5, 0);
const script = { charId: 0, defaultDeck: 2 };
const v3 = { arch: 'gru_macro', featureVersion: 3, envDim: 102 };
const auto = { deck: 'auto' };

test('Iku evaluation uses mainstream slot zero and audits 4A at close and far range', async () => {
  const data = await loadMatchData(13, 5);
  const policy = { arch: 'gru_macro', envDim: 91, charId: 13 };
  for (const opponent of [null, { charId: 5 }]) {
    assert.deepEqual(evaluationDecks(data, policy, auto, null, opponent), [
      getMainstreamOpponentDeck(13, 0),
      MAINSTREAM_YOUMU_DECKS[0],
    ]);
  }
  const audit = newAudit();
  for (const distance of [50, 340]) {
    const state = startMatch(data, 13, 7, 14, 5);
    const [iku, youmu] = state.players;
    iku.positionX = 300;
    youmu.positionX = 300 + distance;
    const executor = createMacroExecutor({ data, charId: 13, side: 0 });
    executor.startMacro(state, GENERIC_NAMES.indexOf('4A'), 0);
    const next = advance(state, executor.nextWord(state), 0, data, {}).players[0];
    assert.equal(next.actionId, 330);
    auditStep(audit, iku, next);
  }
  assert.equal(audit.normals[330], 2);
});

test('eligible replay sides rank each character’s three most frequent decks', async (t) => {
  const expected = {
    0: [
      [
        101, 102, 103, 103, 104, 104, 104, 104, 201, 201, 204, 206, 207, 208, 208, 208, 210, 210,
        214, 214,
      ],
      [
        12, 12, 13, 101, 101, 101, 104, 104, 104, 104, 201, 208, 208, 208, 209, 209, 209, 209, 210,
        210,
      ],
      [
        12, 12, 13, 13, 101, 101, 101, 104, 104, 104, 104, 110, 208, 209, 209, 210, 210, 210, 214,
        214,
      ],
    ],
    2: [
      [0, 0, 12, 12, 12, 13, 13, 100, 101, 200, 200, 200, 200, 201, 201, 201, 201, 205, 207, 208],
      [0, 0, 0, 0, 200, 200, 200, 200, 201, 201, 201, 201, 205, 205, 205, 205, 208, 208, 208, 208],
      [0, 0, 0, 12, 12, 12, 12, 14, 14, 200, 200, 200, 200, 201, 201, 201, 201, 205, 205, 205],
    ],
    6: [
      [
        0, 0, 101, 101, 101, 102, 102, 102, 107, 201, 201, 201, 203, 204, 204, 204, 205, 205, 206,
        207,
      ],
      [
        12, 12, 12, 15, 15, 15, 102, 102, 102, 105, 105, 105, 105, 203, 204, 204, 204, 204, 205,
        205,
      ],
      [0, 0, 12, 12, 13, 14, 18, 18, 18, 18, 101, 101, 101, 101, 102, 102, 103, 103, 103, 103],
    ],
    7: [
      [0, 0, 12, 12, 13, 102, 108, 108, 108, 108, 201, 201, 202, 202, 203, 205, 205, 205, 206, 208],
      [0, 0, 0, 12, 12, 13, 102, 103, 108, 108, 108, 108, 201, 201, 202, 202, 205, 205, 205, 208],
      [0, 0, 12, 12, 12, 13, 13, 107, 107, 107, 107, 200, 200, 202, 202, 203, 203, 205, 205, 209],
    ],
  };
  const paths = await deckSamples(t, expected);
  for (const char of [0, 2, 6, 7]) {
    const { selected, heldSets } = await selectCharacterReplays({
      targetChar: char,
      minElo: 2300,
      ...paths,
    });
    assert.equal(heldSets.length, 14);
    assert.equal(selected.length, 6);
    const counts = new Map();
    for (const row of selected) {
      assert.ok(row.rating >= 2300 && !heldSets.includes(row.group));
      assert.equal(row.deck.length, 20);
      const key = JSON.stringify([...row.deck].sort((a, b) => a - b));
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const top = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 3);
    assert.deepEqual(
      top.map(([key]) => JSON.parse(key)),
      expected[char],
    );
  }
  const opponent = { charId: 0 };
  assert.deepEqual(
    evaluationDecks(data, v3, auto, null, opponent)[1],
    getMainstreamOpponentDeck(0),
  );
  assert.deepEqual(
    evaluationDecks(data, v3, { ...auto, p2Deck: '2' }, null, opponent)[1],
    godDeck(data, 0, 2),
  );
});

test('V3 eval and export select audited deck 0 and preserve the Lua opponent deck and P1 overrides', () => {
  const counts = [
    { 12: 4, 101: 3, 108: 3, 202: 3, 203: 3, 204: 2, 205: 2 },
    { 12: 1, 101: 2, 108: 4, 201: 2, 202: 4, 203: 1, 204: 2, 205: 4 },
    { 0: 1, 12: 2, 101: 3, 108: 3, 200: 2, 202: 3, 203: 2, 204: 2, 205: 2 },
  ];
  const audited = counts.map((row) =>
    Object.entries(row).flatMap(([card, n]) => Array(n).fill(+card)),
  );
  assert.deepEqual(MAINSTREAM_YOUMU_DECKS, audited);
  assert.deepEqual(evaluationDecks(data, v3, auto, script, false), [
    audited[0],
    godDeck(data, 0, 2),
  ]);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, true), [audited[0], audited[0]]);
  assert.deepEqual(evaluationDecks(data, v3, auto, null, false), [audited[0], DEFAULT_DECKS[1]]);
  for (const [p1Deck, expected] of [
    ['1', godDeck(data, 5, 1)],
    [audited[2].join(','), audited[2]],
  ]) {
    assert.deepEqual(evaluationDecks(data, v3, { ...auto, p1Deck }, script, false), [
      expected,
      godDeck(data, 0, 2),
    ]);
  }
  assert.deepEqual(evaluationDecks(data, v3, { deck: 'empty' }, null, true), [[], []]);
  assert.deepEqual(evaluationDecks(data, v3, { deck: 'default' }, null, true), DEFAULT_DECKS);
  for (const envDim of [71, 91]) {
    const legacy = { arch: 'gru_macro', envDim };
    assert.deepEqual(evaluationDecks(data, legacy, auto, null, true), DEFAULT_DECKS);
    assert.deepEqual(evaluationDecks(data, legacy, auto, script, false), [
      godDeck(data, 5),
      godDeck(data, 0, 2),
    ]);
  }
});

test('V3 neural training draws each side independently, including explicit slot overrides', () => {
  const draws = [0.4, 0.9][Symbol.iterator]();
  assert.deepEqual(
    trainingDecks(data, 'mainstream', { type: 'neural' }, {}, () => draws.next().value),
    MAINSTREAM_YOUMU_DECKS.slice(1),
  );
  assert.deepEqual(
    trainingDecks(data, 'mainstream', { type: 'neural' }, { p1DeckId: 2, p2DeckId: 3 }),
    [godDeck(data, 5, 2), godDeck(data, 5, 3)],
  );
  assert.deepEqual(
    trainingDecks(
      data,
      'mainstream',
      { type: 'lua', char: 0 },
      { p1Deck: DEFAULT_DECKS[0], p2DeckId: 2 },
    ),
    [DEFAULT_DECKS[0], godDeck(data, 0, 2)],
  );
  assert.deepEqual(trainingDecks(data, 'god', { type: 'neural' }, {}), [
    godDeck(data, 5),
    godDeck(data, 5),
  ]);
  assert.deepEqual(trainingDecks(data, 'default', { type: 'neural' }, {}), DEFAULT_DECKS);
});

test('attack concentration measures decision frequencies and excludes defensive and utility choices', () => {
  const excluded = {
    WAIT: 300,
    TECH_FORWARD: 90,
    CYCLE_HAND: 60,
    UPGRADE_TOP_SKILL: 40,
    HOLD_CHARGE: 70,
    ACTIVATE_TOP_CARD: 80,
  };
  const measure = (counts, cards) =>
    attackConcentration({ ...excluded, ...counts }, cards, MACRO_NAMES);
  assert.deepEqual(measure({}, 0), {
    top5AttackShare: 0,
    top5AttackMacros: [],
    effectiveAttackMacros: 0,
  });
  assert.deepEqual(measure({ A: 4 }, 0), {
    top5AttackShare: 1,
    top5AttackMacros: [{ name: 'A', percent: 100 }],
    effectiveAttackMacros: 1,
  });
  const counts = { A: 3, '2A': 1, B: 1, '2C': 1, '623C': 1 };
  const metrics = measure(counts, 3);
  assert.equal(metrics.top5AttackShare, 0.9);
  assert.deepEqual(
    metrics.top5AttackMacros.map((m) => m.percent),
    [30, 30, 10, 10, 10],
  );
  assert.equal(metrics.top5AttackMacros[1].name, 'ACTIVATE_TOP_CARD');
  assert.ok(
    Math.abs(metrics.effectiveAttackMacros - Math.exp(-0.6 * Math.log(0.3) - 0.4 * Math.log(0.1))) <
      1e-10,
  );
});

test('spirit economy counts active frames, flight boundaries and own crushes on either side', async () => {
  const { spiritObserver, spiritSummary } = await import('../../ml/analyzers/spirit-economy.ts');
  const { fighting } = await import('../../battle/queries/replay.ts');
  const obs = spiritObserver([1]);
  const player = { actionId: 0, spirit: 200 };
  const state = { matchState: fighting, players: [{}, player] };
  for (const [phase, actionId, spirit] of [
    [fighting, 214, 180],
    [fighting, 214, 0],
    [fighting, 0, 10],
    [-1, 214, 0],
  ]) {
    state.matchState = phase;
    obs.before(state);
    obs.event({ kind: 'guardCrush', side: 0 });
    obs.event({ kind: 'guardCrush', side: 1 });
    Object.assign(player, { actionId, spirit });
    obs.after(state);
  }
  assert.deepEqual(spiritSummary([obs.counts]), {
    fightingFrames: 3,
    lowSpiritFrames: 3,
    zeroSpiritFrames: 1,
    flightFrames: 2,
    flightSpiritSpent: 200,
    selfGuardCrushes: 3,
    lowSpiritShare: 1,
    zeroSpiritShare: 1 / 3,
    flightFrameShare: 2 / 3,
    flightSpiritSpentPerMatch: 200,
  });
});

test('eval CLI includes spirit totals, per-match values and console summary', async () => {
  const { execFileSync } = await import('node:child_process');
  const { mkdtemp, readFile, rm } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const dir = await mkdtemp(join(tmpdir(), 'eval-spirit-'));
  try {
    const path = join(dir, 'result.json');
    const stdout = execFileSync(
      process.execPath,
      [
        'ml/eval/benchmarks/eval-bot.ts',
        '--model',
        migratedActor(inferenceModelPath('youmu_ppo_macro_v5_3_final')),
        '--matches',
        '2',
        '--max-frames',
        '5',
        '--out',
        path,
      ],
      { encoding: 'utf8' },
    );
    const summary = JSON.parse(await readFile(path, 'utf8'));
    assert.equal(summary.fightingFrames, 10);
    assert.deepEqual(
      summary.matchResults.map((r) => r.fightingFrames),
      [5, 5],
    );
    for (const key of [
      'lowSpiritShare',
      'zeroSpiritShare',
      'flightFrameShare',
      'flightSpiritSpent',
      'selfGuardCrushes',
    ]) {
      assert.ok(Number.isFinite(summary[key]));
      assert.ok(stdout.includes(key + '='));
    }
    assert.equal(
      summary.flightSpiritSpent,
      summary.matchResults.reduce((sum, row) => sum + row.flightSpiritSpent, 0),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
