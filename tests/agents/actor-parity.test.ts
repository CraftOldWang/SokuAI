import { migratedActor } from '../helpers/migrated-actor.ts';
/** 验证 Python 训练模型在原生 Node 推理后端中的数值和采样行为。 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { compareActor } from '../helpers/actor-parity.ts';
import { recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { decodeMacroModel, type ModelSource } from '../../agents/neural/loader.ts';
import { computeContractFingerprint, loadObservationContract } from '../../contracts/index.ts';
import {
  allocateObservation,
  createLayout,
  defaultBlockIds,
  track2CoreBlockIds,
  track2BlockIds,
  route2BlockIds,
} from '../../features/index.ts';
import { buildFrozenOpponent, buildOpponent } from '../../env/opponents.ts';
import { checkHello, decodePacket, encodePacket, makeHello } from '../../env/workers/protocol.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';

async function assertActorParity(folder: string, t: { diagnostic(message: string): void }) {
  const result = await compareActor(folder);
  t.diagnostic(JSON.stringify(result));
  assert.equal(result.rows, 128);
  assert.ok(result.maxMacro < 1e-5 && result.maxDelay < 1e-5);
  assert.equal(result.disagreements, 0);
}

test('Python 与 Node 逐步推理误差小于 1e-5，掩码最优选择完全一致', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'actor-parity-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  execFileSync('python', [
    '-c',
    "import sys; from pathlib import Path; sys.path.insert(0,'tests/helpers'); from actor_parity import fixture; fixture(Path(sys.argv[1]))",
    folder,
  ]);
  await assertActorParity(folder, t);
  const actor = JSON.parse(await readFile(join(folder, 'actor.json'), 'utf8'));
  assert.throws(() => decodeMacroModel({ ...actor, denseMean: undefined }), /normalization/);
  actor.weights['opp_card_emb.weight'][0][0] = 1;
  assert.throws(() => decodeMacroModel(actor), /embedding table/);
  actor.weights['opp_card_emb.weight'][0][0] = 0;
  actor.recipe.embeddings[0].table = 'opp_card_emb.weight';
  assert.throws(() => decodeMacroModel(actor), /embedding order/);
});

function modelIdentity(source: ModelSource): string {
  return computeContractFingerprint({
    arch: source.arch,
    hiddenDim: source.hiddenDim,
    macroMode: source.recipe.macroMode,
    layoutFingerprint: source.recipe.layoutFingerprint,
    ...source.fingerprints,
  });
}

test('7, 9, 10 and 11 block actors have PyTorch and Node parity', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'actor-layout-parity-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layouts = [defaultBlockIds, track2CoreBlockIds, track2BlockIds, route2BlockIds];
  execFileSync('python', [
    '-c',
    [
      "import json, sys, torch; from pathlib import Path; sys.path.insert(0,'tests/helpers')",
      'from actor_parity import fixture; torch.set_num_threads(1)',
      'for ids in json.loads(sys.argv[2]):',
      '    path = Path(sys.argv[1]) / str(len(ids)); path.mkdir(); fixture(path, tuple(ids))',
    ].join('\n'),
    folder,
    JSON.stringify(layouts),
  ]);
  for (const ids of layouts) {
    await t.test(`${ids.length} blocks`, async (t) => {
      const path = join(folder, String(ids.length));
      await assertActorParity(path, t);
      const actor: ModelSource = JSON.parse(await readFile(join(path, 'actor.json'), 'utf8'));
      assert.deepEqual(actor.recipe.blockIds, ids);
      assert.deepEqual(Object.keys(actor.fingerprints), ['actionsFingerprint']);
      const observationFingerprint = computeContractFingerprint(loadObservationContract());
      const historical: ModelSource = {
        ...actor,
        fingerprints: { ...actor.fingerprints, observationFingerprint },
      };
      historical.modelFingerprint = modelIdentity(historical);
      if (ids.length > 7) {
        assert.deepEqual(
          actor.recipe.embeddings.slice(-4).map(({ table }) => table),
          [
            'action_category_emb.weight',
            'action_category_emb.weight',
            'character_action_emb.weight',
            'character_action_emb.weight',
          ],
        );
      }
      const backend = decodeMacroModel(historical);
      const input = allocateObservation(backend.options.layout!);
      assert.deepEqual(
        backend.infer(input).macroLogits,
        decodeMacroModel(actor).infer(input).macroLogits,
      );
      assert.throws(
        () => decodeMacroModel({ ...historical, modelFingerprint: '0'.repeat(64) }),
        /fingerprint/,
      );
      const wrongAction = {
        ...historical,
        fingerprints: { ...historical.fingerprints, actionsFingerprint: '0'.repeat(64) },
      };
      wrongAction.modelFingerprint = modelIdentity(wrongAction);
      assert.throws(() => decodeMacroModel(wrongAction), /fingerprint/);
      for (const key of ['enc.0.weight', 'macro_emb.weight']) {
        const flat = (actor.weights[key] as number[][]).flat();
        assert.throws(
          () => decodeMacroModel({ ...actor, weights: { ...actor.weights, [key]: flat } }),
          /matrix shape/,
        );
      }
      assert.throws(
        () => decodeMacroModel({ ...actor, denseMean: actor.denseMean?.slice(1) }),
        /tensor shape/,
      );
      assert.throws(
        () =>
          decodeMacroModel({
            ...actor,
            weights: {
              ...actor.weights,
              'self_act_emb.weight': (actor.weights['self_act_emb.weight'] as number[][]).slice(1),
            },
          }),
        /embedding table/,
      );
      for (const key of ['dense', 'tokens', 'validityMask'] as const) {
        assert.throws(
          () => backend.infer({ ...input, [key]: input[key].slice(1) }),
          /Inference layout mismatch/,
        );
      }
      const hello = makeHello(createLayout(ids));
      const packet = { type: 'hello', workerId: 0, requestId: 1, hello } as const;
      assert.deepEqual(decodePacket(encodePacket(packet)), packet);
      assert.throws(
        () => checkHello(hello, { ...hello, layoutFingerprint: '0'.repeat(64) }),
        /fingerprint/,
      );
      assert.throws(
        () => checkHello(hello, { ...hello, actionsFingerprint: '0'.repeat(64) }),
        /fingerprint/,
      );
      for (const key of ['denseDim', 'tokenDim', 'entityCapacity'] as const)
        assert.throws(() => checkHello(hello, { ...hello, [key]: hello[key] + 1 }), /width/);

      await writeFile(join(path, 'with-registry-digest.json'), JSON.stringify(historical));
    });
  }

  for (const mutation of ['unused', 'selected']) {
    execFileSync(process.execPath, [
      '--input-type=module',
      '-e',
      `
        import assert from 'node:assert/strict';
        import {join} from 'node:path';
        const [folder, mutation] = process.argv.slice(1);
        const parse = JSON.parse;
        JSON.parse = (source, reviver) => {
          const doc = parse(source, reviver);
          if (doc?.blocks?.self && doc.blocks.actions) {
            if (mutation === 'unused')
              doc.blocks.unused = {kind: 'dense', dtype: 'float32', width: 1};
            else
              doc.blocks.actions.tokens.reverse();
          }
          return doc;
        };
        const {loadMacroModel} = await import('./agents/neural/loader.ts');
        for (const blocks of ['7', '10', '11']) {
          for (const name of ['actor.json', 'with-registry-digest.json']) {
            const load = () => loadMacroModel(join(folder, blocks, name));
            if (mutation === 'unused') await assert.doesNotReject(load);
            else await assert.rejects(load, /fingerprint/);
          }
        }
      `,
      folder,
      mutation,
    ]);
  }
});

const actorArtifacts = [
  ['output/overnight-2026-12-13/runs/r4_bc_gate/actor.json', 7],
  ['output/overnight-2026-12-13/runs/r4_ppo_p2/u100/actor.json', 7],
  ['output/track2/runs/youmu_bc/actor.json', 10],
  ['output/track2/runs/youmu_ppo_t2_p1/u100/actor.json', 10],
] as const;

for (const [file, blocks] of actorArtifacts) {
  test(`loads the real ${blocks}-block actor ${file}`, { skip: !existsSync(file) }, async () => {
    const actor: ModelSource = JSON.parse(await readFile(migratedActor(file), 'utf8'));
    assert.equal(decodeMacroModel(actor).options.layout?.blockIds.length, blocks);
    await buildFrozenOpponent(migratedActor(file));
  });
}

test('frozen opponents accept the Youmu v4 schema and reject unknown schemas', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'frozen-v4-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const model = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const path = join(dir, 'actor.json');
  await writeFile(path, JSON.stringify(model));
  assert.equal((await buildFrozenOpponent(path)).charId, 5);
  await writeFile(path, JSON.stringify({ ...model, macroSchema: 'unknown' }));
  await assert.rejects(buildFrozenOpponent(path), /Unsupported frozen macro schema/);
});

for (const file of [
  'output/route3/runs/ppo_r3_p1/actor.json',
  'models/youmu_ppo_macro_v4_3_final.json',
  'models/youmu_ppo_macro_v5_1_final.json',
  'models/youmu_ppo_macro_v5_3_final.json',
]) {
  test(
    `legacy frozen opponent steps a live match from ${file}`,
    { skip: !existsSync(file) },
    async () => {
      const { opponent, charId } = await buildFrozenOpponent(migratedActor(file));
      assert.equal(charId, 5);
      const data = await loadMatchData();
      const runtime = new LocalSimulatorRuntime(startMatch(data), data);
      opponent.reset({ side: 0, seed: 7, charId, data });
      for (let i = 0; i < 12; i++) {
        const word = opponent.step({ ...runtime.getView(), state: runtime.getFrameState() });
        runtime.step(word, 0);
      }
    },
  );
}

test('loads v5.3 and all five v3.4 frozen opponents', async () => {
  const models = [
    ['youmu_ppo_macro_v5_3_final', 5],
    ['iku_ppo_macro_v3_4_normal_final', 13],
    ['reimu_ppo_macro_v3_4_normal_final', 0],
    ['remilia_ppo_macro_v3_4_normal_final', 6],
    ['sakuya_ppo_macro_v3_4_normal_final', 2],
    ['yuyuko_ppo_macro_v3_4_normal_final', 7],
  ] as const;
  for (const [name, id] of models) {
    const { charId } = await buildFrozenOpponent(migratedActor(`models/${name}.json`));
    assert.equal(charId, id, name);
  }
});

const p7 = fileURLToPath(
  new URL('../../output/overnight-2026-12-13/runs/r4_bc_gate/', import.meta.url),
);
test(
  'historical P7 actor still matches the saved PyTorch reference',
  {
    skip: !existsSync(join(p7, 'actor.json')) || !existsSync(join(p7, 'reference.json')),
  },
  async (t) => {
    const folder = await mkdtemp(join(tmpdir(), 'p7-delay16-'));
    t.after(() => rm(folder, { recursive: true, force: true }));
    const frames = [0, 1, 2, 4, 8, 14];
    const rows = JSON.parse(await readFile(join(p7, 'reference.json'), 'utf8'));
    for (const row of rows) {
      const delay = Array(16).fill(-10000);
      let bits = 0;
      frames.forEach((frame, i) => {
        delay[frame] = row.delay[i];
        if (row.bits & (1 << i)) bits |= 1 << frame;
      });
      Object.assign(row, { delay, bits, bucket: frames[row.bucket] });
    }
    await writeFile(join(folder, 'reference.json'), JSON.stringify(rows));
    await writeFile(
      join(folder, 'actor.json'),
      await readFile(migratedActor(join(p7, 'actor.json'))),
    );
    await assertActorParity(folder, t);
  },
);

test('神经对手按温度抽样，温度零时选择掩码内最高分', async () => {
  const data = await loadMatchData();
  const runtime = new LocalSimulatorRuntime(startMatch(data), data);
  const actions: number[] = [];
  for (const opponentTemperature of [0, 0.55]) {
    const agent = await buildOpponent({
      type: 'neural',
      opponentTemperature,
      backend: {
        reset() {},
        infer() {
          return { macroLogits: new Float32Array(55), delayLogits: new Float32Array(16) };
        },
      },
      options: { rng: () => 0.99, onDecision: (_, a) => actions.push(a.macroId) },
    });
    agent.reset({ side: 0, seed: 7, charId: 5, data });
    agent.step({ ...runtime.getView(), state: runtime.getFrameState() });
  }
  assert.equal(actions[0], 0);
  assert.ok(actions[1] > 0);
});
