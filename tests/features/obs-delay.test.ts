import { mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { main as exportDataset } from '../../ml/datasets/export-macro-dataset.ts';
import { parseReplayBinary } from '../../ml/datasets/replay-io.ts';
import { encodeReplay, playerMetadata } from '../../tools/export-replay.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { replayTick } from '../live/replay.ts';
import test from 'node:test';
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
import { modelFingerprints } from '../../contracts/index.ts';
import { matrix, recurrentFixture } from '../helpers/policy-fixtures.mjs';

const data = await loadMatchData(5, 5);
const layout = createLayout(route2BlockIds);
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
    const history = observationBuffer(12)!;
    const hits = hitHistory(state);
    const initial = structuredClone(state);
    history.push(state, hits);
    const zero = new MacroController({ ...context, side }, { ...options, obsDelayFrames: 0 });
    assert.deepEqual(
      zero.observation({ ...createBattleView(state), state, hitHistory: hits }),
      writer.write({ ...options, state, side, data, hitHistory: hits }),
    );
    for (let i = 1; i <= 13; i++) {
      state.frame++;
      self.positionX += 2;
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
      history.push(state, side ? [hits[0], confirmed] : [confirmed, hits[1]], i);
      history.push(state, hits);
      const sample = history.view(state, side);
      const actual = new FeatureWriter(layout).write({ ...options, side, data, ...sample });
      if (i <= 12) {
        const expected = structuredClone(initial);
        Object.assign(expected.players[side], {
          positionX: self.positionX,
          hp: self.hp,
          spirit: self.spirit,
          hitstop: 3,
          actionId: 50,
        });
        assert.deepEqual(
          actual,
          writer.write({ ...options, state: expected, data, side, hitHistory: hits }),
        );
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
        assert.equal(actual.validityMask[0], 0);
      }
    }
    state.currentRound++;
    opp.positionX = 812;
    history.push(state);
    assert.equal(history.view(state, side).state.players[1 - side].positionX, 812);
    history.reset();
    opp.positionX = 555;
    history.push(state);
    assert.equal(history.view(state, side).state.players[1 - side].positionX, 555);
  }
});

test('real live actor and rollout controller match replay features across forced frames', async (t) => {
  const fixture = recurrentFixture({ kind: 'youmu', cards: true, charId: 5 });
  const model = {
    arch: 'gru_macro',
    hiddenDim: fixture.hiddenDim,
    fingerprints: modelFingerprints(),
    weights: {
      ...fixture.weights,
      test: [[0]],
      'enc.0.weight': matrix(7, layout.denseDim + layout.entityCapacity + layout.tokenDim),
    },
    recipe: {
      blockIds: layout.blockIds,
      layoutFingerprint: layout.fingerprint,
      macroMode: 'youmu',
      embeddings: Array.from({ length: layout.tokenDim }, () => ({ table: 'test', vocab: {} })),
      recurrentSemantics: { resetOnRound: false, observeForcedSpan: true },
    },
  };
  assert.equal((await decodeModel(model)).obsDelayFrames, 0);
  const runner = new LiveRunner(await decodeModel({ ...model, obsDelayFrames: 12 }), data, 0);
  const infer = t.mock.method(JsMacroBackend.prototype, 'infer');
  const rollout = new MacroController(context, { ...options, obsDelayFrames: 12 });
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
    Array.from({ length: 210 }, (_, i) => [i % 20 === 0 ? 16 : 0, 4]),
    210,
  );
  await writeFile(path, bytes);
  await writeFile(manifest, JSON.stringify([{ path, side: 0, oppCharId: 5 }]));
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
  const replay = parseReplayBinary(bytes);
  const state = initializeReplay(replay, data, {});
  const sim = new LocalSimulatorRuntime(state, data);
  let row = 0;
  let hits = hitHistory(state);
  while (state.inputIndex < replay.frameCount && row < frames.length) {
    if (state.matchState === 2) {
      const { view } = runner.step(replayTick(state, data, state.frame));
      assert.ok(view);
      const online = rollout.observation({ ...createBattleView(state), state, hitHistory: hits });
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
});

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
