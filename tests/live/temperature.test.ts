import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { LiveRunner, neutralTick } from '../../agents/neural/live.ts';
import { decodeModel } from '../../agents/neural/policy.ts';
import { loadMatchData } from '../../battle/engine.ts';
import { modelFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/index.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';

test('live recipe defaults to greedy and samples with a fixed seed at positive temperature', async () => {
  const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const layout = createLayout(['self']);
  const policy = await decodeModel({
    arch: 'gru_macro',
    weights: { ...fixture.weights, 'enc.0.weight': matrix(7, layout.denseDim) },
    hiddenDim: fixture.hiddenDim,
    fingerprints: modelFingerprints(),
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      embeddings: [],
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
    },
  });
  const data = await loadMatchData([5]);
  const greedy = new LiveRunner(policy, data, 0).step(neutralTick()).action;
  assert.ok(greedy);
  assert.deepEqual(new LiveRunner(policy, data, 0, 0).step(neutralTick()).action, greedy);
  const sampled = new LiveRunner(policy, data, 0, 0.7).step(neutralTick()).action;
  assert.ok(sampled);
  assert.notDeepEqual(sampled, greedy);
});

test('live v4 samples only at positive temperature', async (t) => {
  const policy = await decodeModel(recurrentFixture({ kind: 'youmu', cards: true, charId: 5 }));
  const data = await loadMatchData([5]);
  const random = t.mock.method(Math, 'random', () => 0.5);
  const greedy = new LiveRunner(policy, data, 0).step(neutralTick()).action;
  assert.ok(greedy);
  assert.deepEqual(new LiveRunner(policy, data, 0, 0).step(neutralTick()).action, greedy);
  assert.equal(random.mock.callCount(), 0);
  assert.ok(new LiveRunner(policy, data, 0, 0.7).step(neutralTick()).action);
  assert.ok(random.mock.callCount() > 0);
});

function cli(arg: string) {
  const result = spawnSync(process.execPath, ['tools/play-live-soku.ts', arg], {
    encoding: 'utf8',
    timeout: 10000,
  });
  assert.ifError(result.error);
  return result;
}

test('live CLI help documents sampling and input delay', () => {
  const { status, stdout, stderr } = cli('--help');
  assert.equal(status, 0, stderr);
  assert.match(stdout, /--temp\b/);
  assert.match(stdout, /--delay-frames\b/);
});

for (const value of ['-1', 'NaN', 'Infinity', '']) {
  test(`live CLI rejects --temp=${value}`, () => {
    const { status, stderr } = cli(`--temp=${value}`);
    assert.equal(status, 1);
    assert.match(stderr, /--temp must be a finite non-negative number/);
  });
}
