/** 验证 Python 训练模型在原生 Node 推理后端中的数值和采样行为。 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { compareActor } from '../helpers/actor-parity.ts';
import { decodeMacroModel, type ModelSource } from '../../agents/neural/loader.ts';
import { computeContractFingerprint } from '../../contracts/index.ts';
import {
  allocateObservation,
  createLayout,
  defaultBlockIds,
  track2CoreBlockIds,
  track2BlockIds,
} from '../../features/index.ts';
import { buildOpponent } from '../../env/opponents.ts';
import { checkHello, makeHello } from '../../env/workers/protocol.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';

const historicalObservation = '7a938aa2babd9da72de6d7cd2c7bd2452a5b11ee92b6c5f333b47c2072ef8b80';
const legacyLayout = 'aff8232eba94fdbdb1e358719cc3d8921651697383aeef3d6c2fd2a279cc454e';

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

test('7, 9 and 10 block actors have PyTorch and Node parity', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'actor-layout-parity-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layouts = [defaultBlockIds, track2CoreBlockIds, track2BlockIds];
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
      const historical: ModelSource = {
        ...actor,
        fingerprints: { ...actor.fingerprints, observationFingerprint: historicalObservation },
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
        assert.throws(() => decodeMacroModel(historical), /fingerprint/);
        const forgedLayout = { ...historical.recipe, layoutFingerprint: legacyLayout };
        assert.throws(
          () => decodeMacroModel({ ...historical, recipe: forgedLayout }),
          /fingerprint/,
        );
        return;
      }

      assert.equal(actor.recipe.layoutFingerprint, legacyLayout);
      const backend = decodeMacroModel(historical);
      const input = allocateObservation(backend.options.layout!);
      assert.deepEqual(
        backend.infer(input).macroLogits,
        decodeMacroModel(actor).infer(input).macroLogits,
      );
      assert.throws(() => decodeMacroModel({ ...historical, schemaVersion: 1 }), /fingerprint/);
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
      const hello = makeHello(createLayout(ids));
      assert.throws(
        () => checkHello(hello, { ...hello, observationFingerprint: historicalObservation }),
        /fingerprint/,
      );
    });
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
    await assertActorParity(p7, t);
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
          return { macroLogits: new Float32Array(55), delayLogits: new Float32Array(6) };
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
