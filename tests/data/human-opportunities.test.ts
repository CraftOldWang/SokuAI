import assert from 'node:assert/strict';
import test from 'node:test';
import { CHARACTER_ID, INPUT_BITS } from '../../battle/constants/common.ts';
import type { ComboOpportunity } from '../../battle/queries/combo-opportunities.ts';
import {
  CrossupRecovery,
  DEMO_POOLS,
  humanDemoPools,
  simulateHumanReplay,
} from '../../ml/datasets/combo/human-opportunities.ts';

test('human combo tags use native counter starters, limit, damage and verified knockdown', () => {
  const combo: ComboOpportunity = {
    bucket: 'light|midscreen|ground|ch',
    starterActionId: 330,
    defenderY: 0,
    startFrame: 100,
    hits: 2,
    damage: 2000,
    maxLimit: 100,
    observedKnockdown: true,
    legalAirTechFrames: 0,
    ko: false,
    censored: false,
  };
  assert.deepEqual(humanDemoPools(combo, true), DEMO_POOLS);
  assert.deepEqual(
    humanDemoPools({ ...combo, maxLimit: 99, damage: 1999, legalAirTechFrames: 1 }, false),
    ['ch_conversion'],
  );
  assert.deepEqual(humanDemoPools({ ...combo, hits: 1, maxLimit: 0, damage: 500 }, false), [
    'forced_kd',
    'ch_conversion',
  ]);
  assert.deepEqual(
    humanDemoPools({ ...combo, hits: 1, maxLimit: 0, damage: 500, censored: true }, false),
    [],
  );
  assert.deepEqual(
    humanDemoPools({ ...combo, hits: 1, maxLimit: 0, damage: 500, legalAirTechFrames: 1 }, false),
    [],
  );
  assert.deepEqual(
    humanDemoPools(
      { ...combo, bucket: 'light|midscreen|ground|normal', observedKnockdown: false },
      false,
    ),
    ['limit100', 'high_damage'],
  );
});

test('airborne crossup recovery requires turning, then landing a fresh hit', () => {
  const before = {
    frame: 50,
    airborne: true,
    crossedDuringAirMove: false,
    behind: false,
    facing: 1,
    opponentSide: 1,
  };
  const crossed = {
    ...before,
    frame: 51,
    crossedDuringAirMove: true,
    behind: true,
    opponentSide: -1,
  };
  const turned = { ...crossed, frame: 54, airborne: false, behind: false, facing: -1 };
  const crossup = new CrossupRecovery();
  crossup.frame(before);
  crossup.frame(crossed);
  assert.equal(crossup.landedHit(), undefined);
  crossup.frame(turned);
  assert.equal(crossup.landedHit(49), undefined, 'a shot from before the turn keeps its origin');
  assert.equal(crossup.landedHit(), 51);
  assert.equal(crossup.landedHit(), undefined);

  crossup.reset();
  crossup.frame(before);
  crossup.frame({ ...crossed, airborne: false });
  crossup.frame(turned);
  assert.equal(crossup.landedHit(), undefined, 'grounded crossings belong to other windows');

  crossup.reset();
  crossup.frame(before);
  crossup.frame(crossed);
  crossup.frame({ ...turned, frame: 100 });
  assert.equal(crossup.landedHit(), undefined, 'an unrelated later hit does not inherit a crossup');
});

function syntheticReplay(frameCount: number): Buffer {
  const headerBytes = 43;
  const replay = Buffer.alloc(headerBytes + frameCount * 4);
  replay.writeUInt32LE(210);
  replay.set([0, 1, 3, 0], 10);
  replay[14] = CHARACTER_ID.YOUMU;
  replay[23] = CHARACTER_ID.YOUMU;
  replay.writeUInt32LE(996, 35);
  replay.writeUInt32LE(2 * frameCount, 39);
  // One Youmu walks forward and taps 6A while the other stays idle.
  for (let i = 0; i < frameCount; i++) {
    const word = INPUT_BITS.RIGHT | (i % 30 < 10 ? INPUT_BITS.A : 0);
    replay.writeUInt16LE(word, headerBytes + 4 * i);
  }
  return replay;
}

test('engine replay tags single-hit forced knockdown at BC decision coordinates', async () => {
  const windows = await simulateHumanReplay(syntheticReplay(600), [0, 1]);
  assert.deepEqual(windows.get(1), []);
  const opening = windows.get(0)?.[0];
  assert.deepEqual([opening?.roundIndex, opening?.startFrame, opening?.endFrame], [0, 182, 197]);
  assert.deepEqual(opening?.pools, ['forced_kd']);
  assert.equal(opening?.stats?.starterActionId, 302);
  assert.equal(opening?.stats?.observedKnockdown, true);
  assert.equal(opening?.stats?.legalAirTechFrames, 0);
});
