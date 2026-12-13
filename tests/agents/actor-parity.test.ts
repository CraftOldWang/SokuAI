/** 验证 Python 训练模型在原生 Node 推理后端中的数值和采样行为。 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { compareActor } from '../helpers/actor-parity.ts';
import { decodeMacroModel } from '../../agents/neural/loader.ts';
import { buildOpponent } from '../../env/opponents.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';

test('Python 与 Node 逐步推理误差小于 1e-5，掩码最优选择完全一致', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'actor-parity-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  execFileSync('python', [
    '-c',
    "import sys; from pathlib import Path; sys.path.insert(0,'tests/helpers'); from actor_parity import fixture; fixture(Path(sys.argv[1]))",
    folder,
  ]);
  const result = await compareActor(folder);
  t.diagnostic(JSON.stringify(result));
  assert.equal(result.rows, 128);
  assert.ok(result.maxMacro < 1e-5 && result.maxDelay < 1e-5);
  assert.equal(result.disagreements, 0);
  const actor = JSON.parse(await readFile(join(folder, 'actor.json'), 'utf8'));
  assert.throws(() => decodeMacroModel({ ...actor, denseMean: undefined }), /normalization/);
  actor.weights['opp_card_emb.weight'][0][0] = 1;
  assert.throws(() => decodeMacroModel(actor), /embedding table/);
  actor.weights['opp_card_emb.weight'][0][0] = 0;
  actor.recipe.embeddings[0].table = 'opp_card_emb.weight';
  assert.throws(() => decodeMacroModel(actor), /embedding order/);
});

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
