import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { contractFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/index.ts';
import type { ModelSource } from '../../agents/neural/loader.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';
import { loadMatchData } from '../../battle/engine.ts';
import { loadModel } from '../../agents/neural/policy.ts';
import {
  simulate,
  playerMetadata,
  matchAudits,
  combo,
  pressure,
  tech,
  neutral,
} from '../../ml/eval/index.ts';

test('recipe actor plays both seats, exports a verified replay and reproduces it in evaluation', async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'recipe-replay-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const layout = createLayout(['self', 'actions']);
  const fixture = recurrentFixture({ charId: 5 });
  const source: ModelSource = {
    arch: 'gru_macro',
    weights: { ...fixture.weights, 'enc.0.weight': matrix(7, layout.denseDim + 48) },
    hiddenDim: fixture.hiddenDim,
    fingerprints: contractFingerprints(),
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      recurrentSemantics: { resetOnRound: true, observeForcedSpan: false },
      embeddings: [
        { table: 'self_act_emb.weight', vocab: fixture.selfVocab },
        { table: 'opp_act_emb.weight', vocab: fixture.oppVocab },
      ],
    },
  };
  const file = join(folder, 'model.json'),
    out = join(folder, 'test.rep');
  await writeFile(file, JSON.stringify(source));
  const args = [
    '--model',
    file,
    '--p2-model',
    file,
    '--matches',
    '1',
    '--max-frames',
    '12',
    '--deck',
    'empty',
    '--temp',
    '0',
    '--opp-temp',
    '0',
  ];
  const cli = (entry: string, opts: string[]) =>
    execFileSync(process.execPath, [entry, ...opts], {
      encoding: 'utf8',
      windowsHide: true,
      timeout: 30000,
    });
  const exported = JSON.parse(
    cli('tools/export-replay.ts', [
      ...args.slice(0, 4),
      ...args.slice(6),
      '--verify',
      '--no-copy-to-game',
      '--out',
      out,
    ]),
  );
  const replay = parseReplayBinary(await readFile(out));
  assert.equal(replay.frameCount, exported.inputPairs);
  const policy = await loadModel(file);
  const result = await simulate(
    { seed: 1, maxFrames: 12, verify: true, combatStats: true, audit: true, temp: 0, oppTemp: 0 },
    { ...replay, player1: playerMetadata([], 0), player2: playerMetadata([], 1) },
    await loadMatchData(5, 5),
    policy,
    policy,
  );
  assert.equal(result.hashes?.at(-1), exported.finalFingerprint);
  assert.deepEqual(
    result.inputPairs.map((p) => p[0]),
    Array.from(replay.player1.inputWords),
  );
  assert.equal(result.forensics?.[0].fightingFrames, 12);
  const report = join(folder, 'eval.json');
  cli('ml/eval/benchmarks/eval-bot.ts', [...args, '--out', report]);
  const evaluation = JSON.parse(await readFile(report, 'utf8'));
  assert.equal(evaluation.totalFrames, 12);
  assert.ok(evaluation.macroDecisions > 0);
  for (const scorer of [combo, pressure, tech, neutral])
    assert.equal(typeof scorer.run, 'function');
});
test('audit observers isolate both sides and clear their own summaries', () => {
  const { hub, forensic, combat } = matchAudits();
  hub.observe([
    { kind: 'hit_landed', attacker: 0, damage: 23, isCounter: true },
    { kind: 'guard_occurred', defender: 1, spiritCost: 10, isWrongBlock: false },
    {
      kind: 'action_changed',
      side: 0,
      prevActionId: 0,
      nextActionId: 307,
      prevSequenceId: 0,
      nextSequenceId: 0,
    },
  ]);
  assert.equal(combat.summary().j6A, 1);
  const copy = forensic.summary();
  assert.equal(copy[0].damage, 23);
  assert.equal(copy[1].blocks, 1);
  assert.equal(copy[1].damage, 0);
  hub.reset();
  assert.equal(forensic.summary()[0].damage, 0);
  assert.equal(copy[0].damage, 23);
  assert.equal(combat.summary().j6A, 0);
});
