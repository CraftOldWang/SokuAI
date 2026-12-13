import assert from 'node:assert/strict';
import test from 'node:test';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { isFighting } from '../../battle/queries/index.ts';
import { createLayout } from '../../features/index.ts';
import {
  MacroEnv,
  Episode,
  buildOpponent,
  createTrainingSampler,
  resetBattle,
  WorkerRuntime,
  makeHello,
  encodePacket,
  decodePacket,
  type FrameStep,
} from '../../env/index.ts';
import { rewardFromRecipe } from '../../ml/train/rewards/index.ts';
import { evaluationDecks } from '../../ml/eval/decks.ts';
import type { BattleView } from '../../battle/view.ts';

const data = await loadMatchData();
const seed = 17;
const layout = createLayout([
  'self',
  'environment',
  'actions',
  'cards',
  'projectiles',
  'myon',
  'macro-context',
]);
function closeStart(hp: number) {
  const initial = startMatch(data);
  initial.players[0].positionX = 600;
  initial.players[1].positionX = 635;
  initial.players[1].hp = hp;
  return { kind: 'drill' as const, seed, initial };
}

test('training sampler matches both 20-card evaluation decks for Lua and neural opponents', () => {
  const sample = createTrainingSampler('mainstream');
  for (const opponent of [null, { charId: 5 }]) {
    const spec = sample(seed, null, !!opponent).reset;
    const expected = evaluationDecks(
      data,
      { arch: 'gru_macro', source: {} },
      { deck: 'auto' },
      null,
      opponent,
    );
    const decks = resetBattle(data, spec).state.players.map((p) => p.deck);
    assert.deepEqual(
      decks.map((d) => d.length),
      [20, 20],
    );
    assert.deepEqual(
      decks.map((d) => [...d].sort()),
      expected.map((d) => [...d].sort()),
    );
  }
});

test('owned Episode.step advances without cloning the world', async (t) => {
  const env = new Episode({
    data,
    horizon: 80,
    opponent: await buildOpponent({ type: 'noop' }),
    retainFrames: false,
    autoReset: false,
  });
  const initial = env.reset(closeStart(10000));
  const clone = t.mock.method(globalThis, 'structuredClone');
  for (let i = 0; i < 80; i++) env.step(i === 0 ? 16 : 0);
  assert.equal(clone.mock.callCount(), 0);
  assert.equal(initial.state, env.view.state);
  assert.equal(initial.players[1].hp, 10000);
  assert.ok(env.view.players[1].hp < 10000);
});

test('100 HP lethal hit credits damage and marks the cutoff round on the wire', async () => {
  const env = new MacroEnv({
    data,
    layout,
    gamma: 1,
    horizon: 7,
    retainFrames: false,
    opponent: await buildOpponent({ type: 'noop' }),
    rewards: [rewardFromRecipe({ rewardTerms: ['damage'] })],
  });
  const d = env.reset(closeStart(100));
  const worker = new WorkerRuntime(1, new Map([[0, env]]), layout);
  const route = { workerId: 1, requestId: 1 };
  await worker.request(encodePacket({ ...route, type: 'hello', hello: makeHello(layout) }, layout));
  let total = 0,
    damage = 0,
    fightingFrames = 0;
  let masks = d.masks.macroMask;
  for (let step = 0; step < 7; step++) {
    const actions = [{ envId: 0, macroId: step === 0 ? 28 : masks.indexOf(1), delayBucket: 0 }];
    const packet = decodePacket(
      await worker.request(
        encodePacket(
          {
            ...route,
            requestId: step + 2,
            type: 'step',
            actions,
          },
          layout,
        ),
      ),
      layout,
    );
    assert.ok(packet.type === 'stepResult');
    const t = packet.transitions[0];
    total += t.reward;
    damage += packet.telemetry.damageDealt;
    fightingFrames += packet.telemetry.fightingFrames;
    assert.equal(packet.telemetry.damageTaken, 0);
    masks = t.macroMask;
    if (t.truncated) {
      assert.ok(Math.abs(total - 0.1) < 1e-7);
      assert.equal(packet.telemetry.meanDamageDealt, 100);
      assert.equal(damage, 100);
      assert.equal(fightingFrames, 7);
      assert.equal(packet.telemetry.meanDamageTaken, 0);
      assert.equal(t.finalObservation?.roundReset, true);
      return;
    }
  }
  assert.fail('missing knockout cutoff');
});

for (const macroMode of ['youmu', 'generic'] as const) {
  test('owned and retained frames agree for 600 ticks with ' + macroMode, async () => {
    async function trace(retainFrames: boolean) {
      let observed = 0,
        reported = 0;
      const frames: unknown[] = [],
        decisions: unknown[] = [];
      const reward = rewardFromRecipe({
        rewardTerms: ['winLoss', 'damage', 'combat', 'spiritGuard'],
      });
      const common = {
        data,
        layout,
        gamma: 0.997,
        macroMode,
        horizon: 600,
        opponent: await buildOpponent({ type: 'scripted', profile: 'masher' }),
        observers: [
          {
            onFrame({ before, after, inputs, events }: FrameStep<BattleView>) {
              if (isFighting(before)) observed++;
              frames.push([
                before.frame,
                after.frame,
                after.currentRound,
                inputs,
                events,
                before.players.map((p) => [p.actionId, p.hp]),
                after.players.map((p) => [p.actionId, p.hp]),
              ]);
            },
          },
        ],
        rewards: [reward],
      };
      const env = new MacroEnv(
        retainFrames ? { ...common, retainFrames: true } : { ...common, retainFrames: false },
      );
      let d = env.reset(closeStart(100));
      for (let i = 0; i < 600; i++) {
        const choices = [28, 1, 11, 30, 34, 32, 2, 6, 0];
        const preferred = choices[i % choices.length];
        const macroId = d.masks.macroMask[preferred] ? preferred : d.masks.macroMask.indexOf(1);
        const bits = d.masks.delayMask[macroId];
        const action = { macroId, delayBucket: 31 - Math.clz32(bits & -bits) };
        const t = env.step(action);
        assert.ok(t.combat);
        reported += t.combat.fightingFrames;
        decisions.push([
          d,
          action,
          t.reward,
          t.durationFrames,
          t.discount,
          t.summary,
          t.finalObservation,
        ]);
        if (t.truncated || t.terminated) break;
        d = t.next;
      }
      assert.equal(frames.length, 600);
      assert.equal(reported, observed);
      assert.ok(decisions.length > 5);
      return { frames, decisions };
    }
    const retained = await trace(true);
    assert.deepEqual(await trace(false), retained);
  });
}

test('collector-owned reset waits for a new curriculum spec at the cutoff', async (t) => {
  const opponent = await buildOpponent({ type: 'noop' });
  const reset = t.mock.method(opponent, 'reset');
  const env = new MacroEnv({ data, layout, gamma: 1, horizon: 1, autoReset: false, opponent });
  env.reset(closeStart(100));
  const row = env.step({ macroId: 28, delayBucket: 0 });
  assert.ok(row.truncated && row.finalObservation && row.next.forced);
  assert.equal(reset.mock.callCount(), 1);
  env.reset(closeStart(500));
  assert.equal(reset.mock.callCount(), 2);
});
