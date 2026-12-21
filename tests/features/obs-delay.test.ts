import { mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { extractHumanDemos } from '../../ml/datasets/combo/extract-human-demos.ts';
import { INPUT_BITS } from '../../battle/constants/common.ts';
import { sha256 } from '../../scenarios/snapshots/provenance.ts';
import { main as exportDataset } from '../../ml/datasets/export-macro-dataset.ts';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';
import { encodeReplay, playerMetadata } from '../../tools/export-replay.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { replayTick } from '../live/replay.ts';
import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { cloneForecastFrame } from '../../battle/forecast/index.ts';
import { advance, initializeReplay, loadMatchData, startMatch } from '../../battle/engine.ts';
import { hitHistory } from '../../battle/queries/index.ts';
import { createBattleView } from '../../battle/view.ts';
import { createLayout, FeatureWriter, route2BlockIds } from '../../features/index.ts';
import { observationBuffer } from '../../features/obs-delay.ts';
import { MacroEnv } from '../../env/macro-env.ts';
import { MacroController } from '../../agents/neural/macro-controller.ts';
import { JsMacroBackend } from '../../agents/neural/backend.ts';
import { LiveRunner } from '../../agents/neural/live.ts';
import { decodeModel } from '../../agents/neural/policy.ts';
import { loadActionContract, modelFingerprints } from '../../contracts/index.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';

const data = await loadMatchData(5, 5);
const layout = createLayout(route2BlockIds);
const active = createLayout(route2BlockIds.filter((id) => id !== 'projectiles'));
const context = { data, side: 0 as const, charId: 5, seed: 1 };
const options = { layout, youmuPlannerMode: 'static' as const };
const writer = new FeatureWriter(layout);

test('0f bypasses history, 12f isolates every block on both seats including outgoing confirmations', () => {
  assert.equal(observationBuffer(0), undefined);
  for (const delay of [-1, 31, 1.5]) assert.throws(() => observationBuffer(delay));
  for (const side of [0, 1] as const) {
    const state = startMatch(data);
    const self = state.players[side];
    const opp = state.players[1 - side];
    const manager = state.objectManagers[1 - side];
    const seed = manager.slots.find((o) => o !== null)!;
    manager.order = [65536];
    manager.slots = [
      {
        ...seed,
        handle: 65536,
        actionId: 801,
        sequenceId: 0,
        poseId: 0,
        ownerFrame: null,
        customRect: { left: 0, right: 1, top: 0, bottom: 1, w10: 0, w12: 0, w14: 0 },
        collisionLimit: 1,
        collisionType: 0,
        lifetime: 1,
        positionX: 400,
      },
    ];
    state.objectManagers[side] = structuredClone(manager);
    self.hand.cards = [{ id: 101, cost: 1 }];
    const history = observationBuffer(12)!;
    const hits = hitHistory(state);
    const initial = structuredClone(state);
    const macro = {
      active: true,
      committed: false,
      elapsedFrames: 0,
      interrupted: false,
      interruptReason: '',
    };
    const firstMacro = { ...macro };
    history.push(state, hits, 0, macro);
    const zero = new MacroController({ ...context, side }, { ...options, obsDelayFrames: 0 });
    assert.deepEqual(
      zero.observation({ ...createBattleView(state), state, hitHistory: hits }),
      writer.write({ ...options, state, side, data, hitHistory: hits }),
    );
    let changed;
    for (let i = 1; i <= 13; i++) {
      state.frame++;
      self.positionX += 2;
      self.positionY += 3;
      Object.assign(self.hand.cards[0], { id: 201, cost: 2 });
      self.airDashCount = 1;
      state.objectManagers[side].order = [];
      Object.assign(macro, {
        active: false,
        committed: true,
        elapsedFrames: i,
        interrupted: true,
        interruptReason: i === 1 ? 'hitstun' : 'guardstun',
      });
      self.hp -= 10;
      self.spirit--;
      self.hitstop = 3;
      self.actionId = 50;
      self.collisionType = 2;
      self.comboCount = 2;
      self.comboDamage = 500;
      self.mem[0x194] = 8;
      opp.actionId = 71;
      opp.positionX += 20;
      opp.hp -= 20;
      opp.hitstop = 6;
      opp.comboCount = 3;
      opp.hand.cards = [];
      manager.order = [];
      manager.slots = [];
      const confirmed = { ...hits[side], lastHitWasCounter: true, comboStartedOnCounter: true };
      const updatedHits = side ? ([hits[0], confirmed] as const) : ([confirmed, hits[1]] as const);
      if (i === 1)
        changed = new FeatureWriter(layout).write({
          ...options,
          side,
          data,
          state,
          hitHistory: updatedHits,
          cancelContactAge: i,
        });
      history.push(state, updatedHits, i, macro);
      confirmed.lastHitWasCounter = false;
      history.push(state, hits);
      const sample = history.view();
      const actual = new FeatureWriter(layout).write({ ...options, side, data, ...sample });
      if (i <= 12) {
        assert.deepEqual(sample.macroState, firstMacro);
        assert.deepEqual(sample.state, initial);
        assert.deepEqual(
          actual,
          writer.write({ ...options, state: initial, data, side, hitHistory: hits }),
        );
        assert.deepEqual(
          new FeatureWriter(active).write({ ...options, side, data, ...sample }),
          new FeatureWriter(active).write({
            ...options,
            state: initial,
            data,
            side,
            hitHistory: hits,
          }),
        );
        assert.equal(actual.validityMask[12], 1);
        assert.equal(actual.validityMask[0], 1);
        const threats = layout.entries.find((e) => e.block.id === 'projectile-threats')!;
        assert.ok(actual.dense[threats.denseOffset]);
      } else {
        assert.equal(
          sample.state.players[1 - side].positionX,
          initial.players[1 - side].positionX + 20,
        );
        assert.equal(sample.hitHistory![side].lastHitWasCounter, true);
        assert.equal(sample.cancelContactAge, 1);
        assert.deepEqual(sample.macroState, {
          ...macro,
          elapsedFrames: 1,
          interruptReason: 'hitstun',
        });
        assert.equal(sample.state.players[side].positionX, initial.players[side].positionX + 2);
        assert.equal(actual.validityMask[12], 0);
        assert.deepEqual(actual, changed);
        assert.notDeepEqual(actual, writer.buffers);
        assert.equal(actual.validityMask[0], 0);
      }
    }
    for (const reset of ['round', 'snapshot']) {
      if (reset === 'round') state.currentRound++;
      else history.reset();
      const start = structuredClone(state);
      for (let tick = 0; tick < 12; tick++) {
        history.push(state);
        assert.deepEqual(history.view().state, start);
        state.frame++;
        self.hp--;
        opp.positionX++;
      }
    }
  }
});

for (const variant of [active, layout])
  test(`${variant.blockIds.length} blocks: live, rollout, export and demos match across forced frames`, (t) =>
    checkParity(t, variant));

async function checkParity(t: TestContext, layout: typeof active) {
  const inputWidth = layout.denseDim + layout.entityCapacity + 2 * 24 + (layout.tokenDim - 2) * 8;
  if (layout === active) assert.equal(inputWidth, 567);
  const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const model = {
    arch: 'gru_macro',
    hiddenDim: fixture.hiddenDim,
    fingerprints: modelFingerprints(),
    weights: {
      ...fixture.weights,
      action: matrix(1, 24),
      other: matrix(1, 8),
      'enc.0.weight': matrix(7, inputWidth),
    },
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      embeddings: Array.from({ length: layout.tokenDim }, (_, i) => ({
        table: i < 2 ? 'action' : 'other',
        vocab: {},
      })),
      recurrentSemantics: { resetOnRound: false, observeForcedSpan: true },
    },
  };
  assert.equal((await decodeModel(model)).obsDelayFrames, 0);
  const runner = new LiveRunner(await decodeModel({ ...model, obsDelayFrames: 12 }), data, 0);
  const infer = t.mock.method(JsMacroBackend.prototype, 'infer');
  const rollout = new MacroController(context, { ...options, layout, obsDelayFrames: 12 });
  const folder = await mkdtemp(join(tmpdir(), 'delay-export-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const path = join(folder, 'test.rep');
  const manifest = join(folder, 'manifest.json');
  const deck = Array.from({ length: 20 }, (_, i) => Math.floor(i / 4) + 10);
  const bytes = encodeReplay(
    {
      stageId: 14,
      musicId: 0,
      randomSeed: 7,
      postPlayer: 0,
      player1: playerMetadata(deck, 0, 5),
      player2: playerMetadata(deck, 1, 5),
    },
    Array.from({ length: 600 }, (_, i) => [INPUT_BITS.RIGHT | (i % 30 < 10 ? INPUT_BITS.A : 0), 0]),
    600,
  );
  await writeFile(path, bytes);
  await writeFile(
    manifest,
    JSON.stringify([{ path, side: 0, oppCharId: 5, group: 'a', replayId: 'test' }]),
  );
  await exportDataset([
    '--worker',
    manifest,
    folder,
    'v5',
    'true',
    layout.blockIds.join(','),
    '1',
    '4',
    JSON.stringify({ planner: 'static', denseDtype: 'f32', legacyV5: false, obsDelayFrames: 12 }),
  ]);
  const column = async (name: string) => Uint8Array.from(await readFile(join(folder, name))).buffer;
  const frames = new Uint32Array(await column('frame_index.u32'));
  const dense = new Float32Array(await column('dense.f32'));
  const tokens = new Int32Array(await column('tokens.i32'));
  const { episodes } = JSON.parse(await readFile(join(folder, 'summary.json'), 'utf8'));
  const actions = loadActionContract();
  await writeFile(
    join(folder, 'meta.json'),
    JSON.stringify({
      episodes,
      totalMacroSteps: frames.length,
      split: { trainSets: ['a'], valSets: [] },
      macroMode: 'youmu',
      planner: 'static',
      basicHoldCadence: 1,
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      actionsFingerprint: modelFingerprints().actionsFingerprint,
      delayBuckets: actions.delayBuckets,
      macroCount: actions.macroNames.length,
    }),
  );
  await writeFile(
    manifest,
    JSON.stringify({
      replays: [{ id: 'test', file: 'test.rep', set: 'a', sha256: sha256(bytes) }],
    }),
  );
  // Poison the source features to detect accidental copying, keeping true masks/targets.
  await writeFile(join(folder, 'dense.f32'), Buffer.alloc(dense.byteLength));
  await writeFile(join(folder, 'tokens.i32'), Buffer.alloc(tokens.byteLength));
  const outDir = join(folder, 'demos');
  const meta = await extractHumanDemos({ dataset: folder, manifest, outDir, obsDelayFrames: 12 });
  assert.equal(meta.obsDelayFrames, 12);
  const flags = new Uint8Array(await column('flags.u8'));
  const windows = JSON.parse(await readFile(join(outDir, 'windows.json'), 'utf8'));
  const selected: number[] = [];
  for (const { firstFrame, length } of windows) {
    const start = frames.indexOf(firstFrame);
    assert.ok(start >= 0);
    const indices = Array.from(frames.keys()).filter((i) => i >= start && (flags[i] & 9) === 1);
    selected.push(...indices.slice(0, length));
  }
  assert.equal(meta.rows, selected.length);
  assert.ok(meta.rows > 12);
  for (const [file, values, width] of [
    ['dense.f32', dense, layout.denseDim + layout.entityCapacity],
    ['tokens.i32', tokens, layout.tokenDim],
  ] as const) {
    const expected = Buffer.concat(
      selected.map((i) => Buffer.from(values.buffer, i * width * 4, width * 4)),
    );
    assert.deepEqual(await readFile(join(outDir, file)), expected);
  }
  const replay = parseReplayBinary(bytes);
  const state = initializeReplay(replay, data, {});
  const sim = new LocalSimulatorRuntime(state, data);
  const instant = new MacroController(context, { ...options, layout });
  const expectedFrames = [];
  let row = 0;
  let hits = hitHistory(state);
  while (state.inputIndex < replay.frameCount && row < frames.length) {
    if (state.matchState === 2) {
      const { view } = runner.step(replayTick(state, data, state.frame));
      assert.ok(view);
      const input = { ...createBattleView(state), state, hitHistory: hits };
      expectedFrames.push(instant.observation(input));
      const online = rollout.observation(input);
      assert.deepEqual(online, expectedFrames[Math.max(0, expectedFrames.length - 13)]);
      assert.deepEqual(infer.mock.calls.at(-1)!.arguments[0], online);
      if (frames[row] === state.frame) {
        const width = layout.denseDim + layout.entityCapacity;
        assert.deepEqual(
          dense.slice(row * width, (row + 1) * width),
          Float32Array.from([...online.dense, ...online.validityMask]),
        );
        assert.deepEqual(
          tokens.slice(row * layout.tokenDim, (row + 1) * layout.tokenDim),
          online.tokens,
        );
        row++;
      }
    }
    const { events } = sim.step(
      replay.player1.inputWords[state.inputIndex],
      replay.player2.inputWords[state.inputIndex],
    );
    hits = hitHistory(state, hits, events);
  }
  assert.ok(row > 12 && row < infer.mock.callCount());
  assert.equal(row, frames.length);
}

test('full replay forks match structuredClone through motion, attacks and presentation updates', () => {
  let state = startMatch(data);
  for (let i = 0; i < 90; i++) {
    const word = i < 30 ? 8 : i % 15 === 0 ? 32 : 0;
    const original = structuredClone(state);
    const expected = advance(state, word, 4, data, { cloneFrame: structuredClone });
    const fork = advance(state, word, 4, data, { cloneFrame: cloneForecastFrame });
    assert.deepEqual(state, original);
    assert.deepEqual(fork, expected);
    state = fork;
  }
});

test('MacroEnv delays perception only, preserves all masks and clears history on restore', () => {
  const initial = startMatch(data);
  const makeEnv = (obsDelayFrames: number) =>
    new MacroEnv({
      ...options,
      data,
      obsDelayFrames,
      gamma: 1,
      horizon: 120,
      retainFrames: false,
      opponent: { id: 'walk', reset() {}, step: () => 4 },
    });
  const instant = makeEnv(0),
    delayed = makeEnv(12);
  const spec = { kind: 'drill' as const, initial, seed: 7 };
  let a = instant.reset(spec),
    b = delayed.reset(spec);
  const x = layout.entries.find((e) => e.block.id === 'environment')!.denseOffset;
  const start = a.observation.dense[x];
  let changed = false;
  for (let i = 0; i < 16; i++) {
    assert.deepEqual(a.masks.macroMask, b.masks.macroMask);
    assert.deepEqual(a.masks.delayMask, b.masks.delayMask);
    assert.equal(a.frame, b.frame);
    if (i <= 12) assert.equal(b.observation.dense[x], start);
    changed ||= a.observation.dense[x] !== b.observation.dense[x];
    const wait = { macroId: 0, delayBucket: 0 };
    a = instant.step(wait).next;
    b = delayed.step(wait).next;
  }
  assert.ok(changed);
  initial.players[1].positionX += 90;
  assert.deepEqual(delayed.reset(spec).observation, instant.reset(spec).observation);
});
