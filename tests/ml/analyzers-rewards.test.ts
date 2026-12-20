import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { BattleEvent } from '../../battle/events.ts';
import {
  CombatAudit,
  PressurePunish,
  BehaviorCounters,
  SpiritEconomy,
  ObserverHub,
} from '../../ml/analyzers/index.ts';
import {
  CompositeReward,
  DamageDelta,
  WinLoss,
  rewardFromRecipe,
} from '../../ml/train/rewards/index.ts';
import { assertRewardAccounting } from '../../ml/reporting/accounting.ts';
import { encodeMacroStep } from '../../ml/datasets/index.ts';
import { startMatch, loadMatchData } from '../../battle/engine.ts';
import { MacroEnv, buildOpponent } from '../../env/index.ts';

const action = (side: 0 | 1, nextActionId: number, prevActionId = 0): BattleEvent => ({
  kind: 'action_changed',
  side,
  nextActionId,
  prevActionId,
  prevSequenceId: 0,
  nextSequenceId: 0,
});
const guard = (defender: 0 | 1): BattleEvent => ({
  kind: 'guard_occurred',
  defender,
  isWrongBlock: true,
  spiritCost: 100,
});
const hit: BattleEvent = { kind: 'hit_landed', attacker: 0, damage: 250, isCounter: true };
test('hub fans out combat, pressure, behavior and spirit without consuming events', () => {
  const audit = new CombatAudit(),
    pressure = new PressurePunish(),
    behavior = new BehaviorCounters(),
    spirit = new SpiritEconomy(1);
  const hub = new ObserverHub([audit, pressure, behavior, spirit]);
  hub.observe([
    action(0, 304),
    { kind: 'sequence_changed', side: 0, actionId: 304, prevSequenceId: 0, nextSequenceId: 1 },
    guard(1),
    { kind: 'guard_crushed', defender: 1 },
  ]);
  hub.observe([action(1, 208)]);
  hub.observe([hit, action(0, 604)]);
  hub.observe([action(1, 521), guard(0), guard(0)]);
  hub.observe([action(1, 51, 521), hit]);
  assert.equal(audit.summary().charged[304], 1);
  assert.equal(audit.summary().spellStarts[604], 1);
  assert.equal(behavior.summary().damage, 500);
  assert.equal(spirit.summary().selfGuardCrushes, 1);
  assert.equal(spirit.summary().blockedCost, 100);
  assert.deepEqual(pressure.summary(), {
    blocks: 1,
    escapes: 1,
    escapeCatches: 1,
    unsafe623C: 1,
    punished623C: 1,
  });
  hub.reset();
  assert.equal(pressure.summary().blocks, 0);
  assert.equal(hub.summary().length, 4);
});
test('frame-aware audit and HP accounting use real state deltas including chip', async () => {
  const data = await loadMatchData(),
    before = startMatch(data),
    after = startMatch(data);
  after.players[0].actionId = 307;
  after.players[0].positionY = 25;
  after.players[0].speedY = 3;
  after.players[1].hp -= 125;
  const frame = { before: { state: before }, after: { state: after }, events: [hit] };
  const audit = new CombatAudit();
  new ObserverHub([audit]).onFrame(frame);
  assert.equal(audit.summary().lowRisingJ6A, 1);
  const reward = new CompositeReward([new DamageDelta(0), new WinLoss(0)]);
  assert.equal(reward.reward(frame), 0.125);
  const env = new MacroEnv({
    data,
    opponent: await buildOpponent({ type: 'noop' }),
    horizon: 1,
    gamma: 0.9,
    rewards: [reward],
    observers: [new ObserverHub([audit])],
  });
  env.reset({ kind: 'match', seed: 17 });
  assert.equal(env.step({ macroId: 1, delayBucket: 0 }).reward, 0);
});
test('recipe can disable all shaping, and accounting always checks the inclusive bound', () => {
  const pure = rewardFromRecipe({ rewardTerms: ['winLoss', 'damage'] });
  const shaped = rewardFromRecipe({ rewardTerms: ['winLoss', 'damage', 'spiritGuard', 'combat'] });
  for (const r of [pure, shaped]) {
    r.observe([guard(1)]);
    r.observe([action(1, 208)]);
    r.observe([hit, { kind: 'round_ended', outcome: 'p1_win', p1Rounds: 2, p2Rounds: 0 }]);
  }
  assert.equal(pure.summary().total, 10.25);
  assert.ok(Math.abs(shaped.summary().total - 10.375) < 1e-9);
  assertRewardAccounting({ x: 1e-9 }, 0);
  assert.throws(() => assertRewardAccounting({ x: 1.001e-9 }, 0), /mismatch/);
  assert.throws(() => assertRewardAccounting({ x: NaN }, 0), /mismatch/);
  assert.throws(() => rewardFromRecipe({ rewardTerms: ['unknown'] }));
});
test('decision coordinates survive encoding including forced spans and frame zero', () => {
  const masks = { delayMask: Uint16Array.of(1), isCancelContext: false };
  for (const reason of [null, 'forced-wait']) {
    const label = { macro: 0, bucket: 0, dt: 3, reason, roundIndex: 2, frameIndex: 0 };
    const row = encodeMacroStep(label, masks);
    assert.deepEqual([row.roundIndex, row.frameIndex], [2, 0]);
    assert.throws(() => encodeMacroStep({ ...label, frameIndex: 1.5 }, masks));
  }
});
test('phase 4 modules respect the import boundaries', () => {
  const root = resolve(import.meta.dirname, '../../ml');
  for (const dir of ['analyzers', 'datasets', 'reporting', 'train/rewards']) {
    for (const file of readdirSync(resolve(root, dir)).filter((n) => n.endsWith('.ts'))) {
      const source = readFileSync(resolve(root, dir, file), 'utf8');
      assert.doesNotMatch(source, /\/analysis\/|battle\/(core\/)?game-rules/);
      if (dir === 'analyzers')
        for (const [, spec] of source.matchAll(/(?:from\s*|import\s*\(?\s*)['"]([^'"]+)['"]/g)) {
          assert.match(spec, /^(?:\.\/|\.\.\/\.\.\/(battle|macro|contracts|metrics)\/).*\.ts$/);
        }
    }
  }
});

test('damage weight scales only HP taken and applies to event fallback', async () => {
  const data = await loadMatchData(5, 5);
  const before = startMatch(data),
    after = startMatch(data);
  after.players[0].hp -= 125;
  after.players[1].hp -= 250;
  for (const weight of [undefined, 1, 1.2]) {
    const reward = rewardFromRecipe({
      rewardTerms: ['winLoss', 'damage'],
      damageTakenWeight: weight,
    });
    const expected = (250 - (weight ?? 1) * 125) / 1000;
    assert.equal(
      reward.reward({ before: { state: before }, after: { state: after }, events: [] }),
      expected,
    );
    assert.deepEqual(reward.summary().terms, { winLoss: 0, damage: expected });
    reward.reset();
    reward.observe([{ kind: 'hit_landed', attacker: 1, damage: 125, isCounter: false }]);
    assert.equal(reward.summary().total, (-(weight ?? 1) * 125) / 1000);
  }
});
