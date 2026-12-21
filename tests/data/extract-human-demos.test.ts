import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { type TestContext } from 'node:test';
import { loadActionContract, modelFingerprints } from '../../contracts/index.ts';
import { createLayout } from '../../features/layout.ts';
import { extractHumanDemos } from '../../ml/datasets/combo/extract-human-demos.ts';
import { loadHumanBC } from '../../ml/datasets/combo/human-bc.ts';
import { DEMO_POOLS } from '../../ml/datasets/combo/human-opportunities.ts';
import { sha256 } from '../../scenarios/snapshots/provenance.ts';

function fixture(t: TestContext, packed = true, compact = false) {
  const dataset = mkdtempSync(join(tmpdir(), 'combo-demos-'));
  t.after(() => rmSync(dataset, { recursive: true, force: true }));
  const options = {
    dataset,
    manifest: join(dataset, 'manifest.json'),
    outDir: join(dataset, 'demos'),
  };
  const put = (file: string, data: NodeJS.ArrayBufferView | string) =>
    writeFileSync(join(dataset, file), data);
  const layout = createLayout(['self', 'actions', 'projectiles']);
  const macroCount = loadActionContract().macroNames.length;
  const meta = {
    ...(compact ? { denseDtype: 'f16', denseFile: 'dense.f16' } : {}),
    blockIds: layout.blockIds,
    layoutFingerprint: layout.fingerprint,
    macroMode: 'youmu',
    actionsFingerprint: modelFingerprints().actionsFingerprint,
    macroCount,
    delayBuckets: loadActionContract().delayBuckets,
    totalMacroSteps: 10,
    episodes: [
      { replayId: 'train', group: 'a', side: 1, round: 0, start: 0, length: 2 },
      { replayId: 'val', group: 'b', side: 1, round: 1, start: 2, length: 1 },
      { replayId: 'train', group: 'a', side: 1, round: 1, start: 3, length: 7 },
    ],
  };
  put('meta.json', JSON.stringify(meta));
  put('verification.json', JSON.stringify({ split: { trainSets: ['a'], valSets: ['b'] } }));
  const replays = [
    { id: 'train', set: 'a', sha256: sha256('train'), file: 'train.rep' },
    { id: 'val', set: 'b', sha256: sha256('val'), file: 'never-created.rep' },
  ];
  put('manifest.json', JSON.stringify({ replays }));
  put('train.rep', 'train');
  put('round_index.u32', new Uint32Array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]));
  put('frame_index.u32', new Uint32Array([100, 101, 101, 100, 101, 102, 103, 104, 105, 106]));
  const dense = new Float32Array(10 * (layout.denseDim + (packed ? layout.entityCapacity : 0)));
  const tokens = new Int32Array(10 * layout.tokenDim);
  const validity = new Uint8Array(10 * layout.entityCapacity);
  const macros = new Uint8Array(10 * macroCount),
    delays = new Uint16Array(10 * macroCount);
  for (let i = 0; i < 10; i++) {
    dense[(i * dense.length) / 10] = i + 0.25;
    if (packed) dense[(i * dense.length) / 10 + layout.denseDim] = 1;
    validity[i * layout.entityCapacity] = 1;
    tokens[i * layout.tokenDim] = i;
    macros.set([1, 1], i * macroCount);
    delays.set([1, 3], i * macroCount);
  }
  macros[7 * macroCount + 1] = 0;
  delays[8 * macroCount + 1] = 1;
  if (compact) put('dense.f16', Float16Array.from(dense));
  else put('dense.f32', dense);
  put('tokens.i32', tokens);
  if (packed) {
    put('macro_masks.u8', macros);
    put('delay_masks.u16', delays);
    put('targets.u16', new Uint16Array(10).fill(257));
    put('flags.u8', new Uint8Array([3, 3, 3, 3, 8, 3, 3, 3, 3, 3]));
  } else {
    put('validity.u8', validity);
    put('macro_mask.u8', macros);
    put('delay_masks.u16', delays);
    for (const name of ['macro', 'delay', 'is_cancel'])
      put(name + '.u8', new Uint8Array(10).fill(1));
  }
  return { options, meta, replays, put, layout };
}

for (const [packed, compact] of [
  [true, true],
  [true, false],
  [false, false],
])
  test('BC train windows ' + (compact ? 'f16' : packed ? 'packed' : 'split'), async (t) => {
    const { options, layout, meta, put } = fixture(t, packed, compact);
    const basicHoldCadence = packed ? 4 : 1;
    if (packed) {
      put('meta.json', JSON.stringify({ ...meta, basicHoldCadence }));
      await assert.rejects(extractHumanDemos(options), /basicHoldCadence/);
    }
    let calls = 0;
    const result = await extractHumanDemos(
      { ...options, basicHoldCadence },
      async (bytes, sides) => {
        calls++;
        assert.equal(bytes.toString(), 'train');
        assert.deepEqual(sides, [1]);
        return new Map([
          [
            1,
            [
              { roundIndex: 1, startFrame: 103, endFrame: 106, pools: [...DEMO_POOLS] },
              { roundIndex: 1, startFrame: 200, endFrame: 201, pools: ['limit100'] },
            ],
          ],
        ]);
      },
    );
    assert.equal(calls, 1);
    const read = (name: string) => readFileSync(join(options.outDir, name));
    assert.deepEqual(JSON.parse(read('meta.json').toString()), result);
    assert.equal(result.basicHoldCadence, basicHoldCadence);
    assert.equal(result.obsDelayFrames, 0);
    assert.equal(result.actionFingerprint, meta.actionsFingerprint);
    assert.equal(result.layoutFingerprint, layout.fingerprint);
    assert.equal(result.validationReplaysExcluded, 1);
    assert.equal(result.filtered.illegalTargets, 2);
    assert.equal(result.filtered.emptyWindows, 1);
    const indices = packed ? [3, 5, 6, 9] : [3, 4, 5, 6, 9];
    const [w] = JSON.parse(read('windows.json').toString());
    assert.deepEqual(
      [w.start, w.length, w.side, w.roundIndex, w.replayId, w.warmup],
      [0, indices.length, 1, 1, 'train', indices.length - 2],
    );
    assert.deepEqual(w.pools, DEMO_POOLS);
    for (const name of DEMO_POOLS)
      assert.deepEqual(result.pools[name], { windows: 1, rows: indices.length, supervised: 2 });
    assert.deepEqual(
      [...read('supervise_mask.u8')],
      indices.map((i) => Number(i >= 6)),
    );
    for (const name of ['macro', 'delay', 'is_cancel'])
      assert.deepEqual(
        [...read(name + '.u8')],
        indices.map(() => 1),
      );
    const dense = read('dense.f32'),
      tokens = read('tokens.i32');
    indices.forEach((i, j) => {
      const pos = j * (layout.denseDim + layout.entityCapacity) * 4;
      assert.equal(dense.readFloatLE(pos), i + 0.25);
      assert.equal(dense.readFloatLE(pos + layout.denseDim * 4), 1);
      assert.equal(tokens.readInt32LE(j * layout.tokenDim * 4), i);
      assert.equal(read('macro_masks.u8')[j * meta.macroCount + 1], 1);
      assert.equal(read('delay_masks.u16').readUInt16LE(2 * (j * meta.macroCount + 1)), 3);
    });
  });

test('BC validation IDs, group mismatches, aliases and changed train bytes are rejected', (t) => {
  const { options, meta, replays, put } = fixture(t);
  const load = () => loadHumanBC(options.dataset, options.manifest);
  assert.throws(() => load().readReplay('val'), /Not a BC training replay/);
  put('alternate.json', JSON.stringify({ trainSets: ['a', 'b'], valSets: [] }));
  assert.throws(
    () => loadHumanBC(options.dataset, options.manifest, join(options.dataset, 'alternate.json')),
    /split/,
  );
  put('train.rep', 'val');
  assert.throws(() => load().readReplay('train'), /SHA-256/);
  put(
    'manifest.json',
    JSON.stringify({ replays: [replays[0], { ...replays[1], sha256: replays[0].sha256 }] }),
  );
  assert.throws(load, /Excluded/);
  put('manifest.json', JSON.stringify({ replays: [replays[0], { ...replays[1], id: 'train' }] }));
  assert.throws(load, /Duplicate replayId/);
  put('manifest.json', JSON.stringify({ replays }));
  meta.episodes[0].replayId = 'val';
  put('meta.json', JSON.stringify(meta));
  assert.throws(load, /episode or split/);
  put('meta.json', JSON.stringify({ ...meta, layoutFingerprint: 'wrong' }));
  assert.throws(load, /fingerprint/);
  put('meta.json', JSON.stringify({ ...meta, actionsFingerprint: 'wrong' }));
  assert.throws(load, /fingerprint/);
});

test('demo delay rejects invalid frame counts before extraction', async (t) => {
  const { options } = fixture(t);
  for (const obsDelayFrames of [-1, 1.5, 31, NaN])
    await assert.rejects(extractHumanDemos({ ...options, obsDelayFrames }), /obsDelayFrames/);
});
