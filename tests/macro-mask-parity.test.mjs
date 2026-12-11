import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { copy, loadMatchData } from '../battle/engine.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import { Ha as fighting, Ma as initialize } from '../battle/game-rules.mjs';
import { parseReplayBinary } from '../ml/export-dataset.mjs';
import {
  createMacroExecutor,
  extractMacroMasks as youmuMasks,
  DELAY_BUCKETS,
  MACRO_COUNT,
} from '../ml/macros.mjs';
import {
  createLazyPlanSession,
  extractMacroMasks as genericMasks,
  plansFor as genericPlans,
  hasMacroDecision,
  isKnownForcedTick,
} from '../ml/generic-macros.mjs';
import {
  extractMacroMasks as genericOracle,
  plansFor as oraclePlans,
} from '../ml/test-helpers/generic-macros-oracle.mjs';
import { persistentMyon } from '../ml/myon.mjs';

const root = new URL('../output/external-replays/', import.meta.url);
// The Youmu planner uses the original immutable engine probe with this option.
// The generic oracle independently walks every counterfactual with advance().
const immutableProbe = { cloneFrame: structuredClone };
const replayCount = 3;
const samplesPerReplay = 180;

async function replayRows(charId) {
  const corpus = new URL(charId === 13 ? 'soku-iku-high/' : 'soku-top10-high/', root);
  const manifest = JSON.parse(await readFile(new URL('manifest.json', corpus)));
  const fence = await (
    await import('../analysis/pressure/grpo-snapshot-pool.mjs')
  ).protectedReplayIndex();
  const rows = manifest.replays
    .filter(
      (row) => fence.eligible(row) && row.characters.includes(5) && row.characters.includes(charId),
    )
    .sort(
      (a, b) =>
        b.ratings[b.characters.indexOf(charId)] - a.ratings[a.characters.indexOf(charId)] ||
        a.file.localeCompare(b.file),
    );
  const uniqueSets = Map.groupBy(rows, (row) => row.set);
  return [...uniqueSets.values()].slice(0, replayCount).map(([row]) => new URL(row.file, corpus));
}

test('Youmu V4 and five generic rivals match immutable probes on real replay frames', async (t) => {
  let comparisons = 0;
  let genericPlanCount = 0,
    youmuLaunches = 0;
  const coverage = {};
  function record(label, condition) {
    if (condition) coverage[label] = (coverage[label] ?? 0) + 1;
  }
  for (const charId of [2, 7, 0, 6, 13]) {
    const files = await replayRows(charId);
    assert.equal(files.length, replayCount);
    const data = await loadMatchData(5, charId);
    for (const file of files) {
      const replay = parseReplayBinary(await readFile(file));
      const side = Number(replay.player2.character.id === charId);
      const state = initialize(replay, data, {});
      const tick = replayStepper(state, data);
      const options = { data, charId };
      const v4 = { data, v4: true };
      let sampled = 0;
      while (
        sampled < samplesPerReplay &&
        state.inputIndex < replay.frameCount &&
        state.matchState !== 5
      ) {
        if (
          state.matchState === fighting &&
          state.inputIndex >=
            Math.floor(((sampled + 1) * replay.frameCount) / (samplesPerReplay + 22))
        ) {
          const frame = copy(state);
          const info = `${charId}/${file.pathname.split('/').at(-1)}/${state.frame}`;
          const youmu = youmuMasks(frame, 1 - side, v4);
          assert.deepEqual(
            youmu,
            youmuMasks(frame, 1 - side, { ...v4, advanceOptions: immutableProbe }),
            'Youmu ' + info,
          );
          const masks = genericMasks(frame, side, options);
          assert.deepEqual(masks, genericOracle(frame, side, options), 'Generic ' + info);
          if (isKnownForcedTick(frame, side, charId, data)) {
            assert.equal(hasMacroDecision(frame, side, masks), false, 'Forced ' + info);
            record('known forced', true);
          }
          const plans = genericPlans(frame, side, options);
          const lazy = createLazyPlanSession(frame, side, options);
          assert.equal(
            lazy.hasDecision(),
            hasMacroDecision(frame, side, masks),
            'Lazy forced ' + info,
          );
          const expected = oraclePlans(frame, side, options);
          // Use a different recipe order at each frame to exercise checkpoint
          // reuse when the preceding probe was a different command.
          for (let i = 0; i < MACRO_COUNT; i++) {
            const macro = (state.frame + i * 17) % MACRO_COUNT;
            assert.equal(
              lazy.planSingleMacro(macro),
              Boolean(masks.macroMask[macro]),
              `Lazy macro ${info}/${macro}`,
            );
            if (!masks.macroMask[macro]) continue;
            const { bits, row } = lazy.completeMacro(macro);
            assert.equal(bits, masks.delayMask[macro], `Lazy delay mask ${info}/${macro}`);
            assert.deepEqual(row, plans.rows[macro], `Lazy plan ${info}/${macro}`);
            assert.equal(
              lazy.hasDecision(macro),
              hasMacroDecision(frame, side, masks),
              `Lazy decision ${info}/${macro}`,
            );
          }
          for (const [macro, row] of expected.entries()) {
            for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
              const plan = plans.rows[macro]?.[bucket];
              const oracle = row.get(delay);
              assert.deepEqual(
                plan && { ids: undefined, ...plan },
                oracle && { ids: undefined, ...oracle },
                `Generic plan ${info}/${macro}/${delay}`,
              );
              if (plan) genericPlanCount++;
            }
          }
          for (let macro = 0; macro < MACRO_COUNT; macro++) {
            for (const [bucket, delay] of DELAY_BUCKETS.entries()) {
              if (!(youmu.delayMask[macro] & (1 << bucket))) continue;
              const executor = createMacroExecutor({ ...v4, side: 1 - side });
              const oracle = createMacroExecutor({
                ...v4,
                side: 1 - side,
                advanceOptions: immutableProbe,
              });
              executor.startMacro(frame, macro, delay);
              oracle.startMacro(frame, macro, delay);
              assert.equal(
                executor.nextWord(frame),
                oracle.nextWord(frame),
                'Youmu executor word ' + info,
              );
              assert.deepEqual(executor.status(), oracle.status(), 'Youmu executor status ' + info);
              youmuLaunches++;
            }
          }
          assert.deepEqual(frame, state, 'Probe mutated observation ' + info);
          comparisons += 2;
          sampled++;
          const myon = persistentMyon(frame, 1 - side);
          record('active Myon', myon?.sequenceId > 0);
          if (myon?.sequenceId > 0) {
            const ungated = youmuMasks(frame, 1 - side, { ...v4, myonDeliveryGate: false });
            record(
              'Myon gate rejected a delay bit',
              ungated.delayMask.some((bits, i) => bits & ~youmu.delayMask[i]),
            );
          }
          for (const p of frame.players) {
            const id = p.actionId,
              card = p.hand.cards[0]?.id;
            record(
              'recovery boundary',
              id > 3 && p.poseId + 1 >= p.sequenceLength && p.poseFrame + 1 >= p.poseDuration,
            );
            record('landing', p.positionY > 0 && p.positionY + p.speedY <= 0);
            record('flight release', id === 214 && p.sequenceId >= 5);
            record('guard', id >= 150 && id <= 166);
            record('hitstun', id >= 50 && id < 150);
            record('cancel window', id >= 300 && id < 600 && p.poseCancellable);
            record('skill cards', card >= 100 && card < 200);
            record('spell cards', card >= 200);
            record('system cards', card < 100);
            record('card cycling', p.hand.cards.length > 1);
            record('buffered buttons', Object.values(p.inputData.bufferedKeyInput).some(Boolean));
          }
        }
        const i = state.inputIndex;
        tick(replay.player1.inputWords[i], replay.player2.inputWords[i]);
      }
      assert.equal(sampled, samplesPerReplay, file.pathname);
    }
  }
  assert.equal(comparisons, 2 * 5 * replayCount * samplesPerReplay);
  for (const key of [
    'known forced',
    'active Myon',
    'Myon gate rejected a delay bit',
    'recovery boundary',
    'landing',
    'flight release',
    'guard',
    'hitstun',
    'cancel window',
    'skill cards',
    'spell cards',
    'system cards',
    'card cycling',
    'buffered buttons',
  ])
    assert.ok(coverage[key] > 0, 'Missing replay coverage: ' + key);
  t.diagnostic(
    JSON.stringify({
      comparisons,
      genericPlanCount,
      youmuLaunches,
      macroBits: comparisons * MACRO_COUNT,
      delayBits: comparisons * MACRO_COUNT * DELAY_BUCKETS.length,
      coverage,
    }),
  );
});
