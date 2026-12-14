import assert from 'node:assert/strict';
import test from 'node:test';
import * as layout from '../../battle/live/layout.ts';
import {
  decodeTick,
  emptyExt2Obj,
  emptyExtObj,
  emptyTick,
  encodeControl,
  encodeDualInput,
  encodeHello,
  encodeInput,
  encodeTick,
  type Hello,
  type WireTick,
  WireDecoder,
} from '../../battle/live/wire.ts';

// Independent wire.hpp WIRE_AT offsets. Flip a byte in a zeroed C++ record and
// assert which field changed. This also covers the starts of embedded arrays.
function offsets(codec: layout.Layout<Record<string, unknown>>, expected: Record<string, number>) {
  const b = new DataView(new ArrayBuffer(codec.size));
  const zero = codec.read(b, 0);
  assert.deepEqual(Object.keys(zero).sort(), Object.keys(expected).sort());
  for (const [name, at] of Object.entries(expected)) {
    for (const index of [at, at - 1]) {
      if (index < 0) continue;
      b.setUint8(index, 1);
      const actual = codec.read(b, 0)[name];
      if (index === at) assert.notDeepEqual(actual, zero[name], name + ' offset ' + at);
      else assert.deepEqual(actual, zero[name], name + ' must start at ' + at);
      b.setUint8(index, 0);
    }
  }
}

test('packed wire.hpp field offsets including unaligned floats, history, and tails', () => {
  offsets(layout.header, { tag: 0, ver: 4, kind: 6, length: 8, seq: 12 });
  offsets(layout.hello, { control: 0, side: 1, cap: 2 });
  offsets(layout.input, { x: 0, y: 1, buttons: 2 });
  offsets(layout.control, { opcode: 0 });
  offsets(layout.frame, {
    weather: 0,
    count: 2,
    displayedWeather: 4,
    weatherCounter: 6,
    sceneId: 8,
    subMode: 10,
    matchState: 12,
    round: 16,
    p1Wins: 17,
    p2Wins: 18,
    players: 19,
  });
  offsets(layout.player, {
    x: 0,
    y: 4,
    vx: 8,
    vy: 12,
    face: 16,
    character: 17,
    action: 18,
    sequence: 20,
    pose: 22,
    sub: 24,
    hp: 26,
    spirit: 28,
    untech: 30,
    limit: 32,
    air: 34,
    flight: 36,
    cards: 38,
    hits: 48,
    damage: 50,
    keys: 52,
    grazeTimer: 55,
    grazeFrame: 57,
    maxSpirit: 58,
    spiritRegenDelay: 60,
    timeWithBrokenOrb: 62,
    groundDashCount: 64,
  });
  offsets(layout.obj, {
    x: 0,
    y: 4,
    vx: 8,
    vy: 12,
    w: 16,
    h: 20,
    owner: 24,
    alive: 25,
    graze: 26,
    collision: 27,
    grazeCount: 28,
  });
  offsets(layout.ext, {
    time: 0,
    stage: 4,
    stage2: 5,
    bgm: 6,
    flags: 7,
    total: 8,
    sent: 12,
    players: 16,
  });
  offsets(layout.box, { left: 0, top: 4, right: 8, bottom: 12 });
  offsets(layout.extPlayer, {
    frame: 0,
    image: 4,
    fflags: 8,
    aflags: 12,
    hitstop: 16,
    nAttack: 18,
    nHurt: 19,
    hurtRot: 20,
    attackRot: 21,
    hurt: 22,
    attack: 102,
    attackRotBox: 182,
    timeStop: 262,
    correction: 264,
    cardCount: 265,
    comboRate: 266,
    comboLimit: 270,
    cardGauge: 272,
    speedPower: 274,
    attackPower: 278,
    defensePower: 282,
    cardCost: 286,
    skills: 296,
    sorTimer: 312,
    healTimer: 314,
    grimoires: 316,
    fans: 318,
    dolls: 320,
    rod: 324,
    dragonStar: 328,
    drops: 330,
    dropTimer: 332,
    keyValid: 334,
    tailLen: 335,
    keys: 336,
    tail: 368,
  });
  offsets(layout.extObj, {
    id: 0,
    x: 4,
    y: 8,
    vx: 12,
    vy: 16,
    frame: 20,
    image: 24,
    fflags: 28,
    aflags: 32,
    action: 36,
    hp: 38,
    hitstop: 40,
    dir: 42,
    nAttack: 43,
    nHurt: 44,
    hurtRot: 45,
    attackRot: 46,
    active: 47,
  });
  offsets(layout.ext2, { sent: 0, practiceCounter: 4, players: 8 });
  offsets(layout.ext2Player, {
    collisionType: 0,
    gravityY: 4,
    counterHitDmgMultiplier: 8,
    playerWeather: 12,
    skillCancelCount: 16,
    forcedCounterHits: 20,
    techChoice: 22,
    attackLock: 24,
    skillLock: 26,
    collisionLimit: 28,
    weatherCounterHit: 29,
    chargeLatch: 30,
    damageLimited: 31,
    usedSkill: 32,
    borderEscapeLock: 37,
    cardLock: 38,
    pennyLatch: 39,
    vaporShuffled: 40,
    bufferTimer: 41,
    movementCombination: 42,
    historyStatus: 43,
    commandCombination: 44,
    historySize: 48,
    effectiveSkillLevel: 52,
    learnedSkills: 68,
    keyInput: 84,
    bufferedKeyInput: 116,
    keyUp: 148,
    keyHistory: 172,
  });
  offsets(layout.ext2Obj, {
    id: 0,
    collisionType: 4,
    counterHitDmgMultiplier: 8,
    sequence: 12,
    pose: 14,
    sub: 16,
    forcedCounterHits: 18,
    grazeCounter: 20,
    collisionLimit: 22,
    customDataCount: 23,
    customData: 24,
  });
});

test('outbound Input, DualInput, Control and v4 Hello match packed bytes', () => {
  const p = { x: -1, y: 1, buttons: 63 };
  assert.equal(
    encodeInput(0x12345678, p).toString('hex'),
    '534f4b55040003000300000078563412ff013f',
  );
  assert.equal(
    encodeDualInput(9, p, { x: 0, y: -1, buttons: 16 }).toString('hex'),
    '534f4b55040005000600000009000000ff013f00ff10',
  );
  assert.equal(encodeControl(7).toString('hex'), '534f4b5504000400010000000700000002');
  assert.equal(
    encodeHello({ control: 0x81, side: 1, cap: 128 }).toString('hex'),
    '534f4b5504000100040000000000000081018000',
  );
  for (const value of [{ x: 2 }, { y: -2 }, { buttons: 64 }, { buttons: -1 }, { x: 0.5 }])
    assert.throws(() => encodeInput(0, { ...p, ...value }), /input/);
});

// Build native bytes independently of the encoder. P1 has a null slot,
// P2 has an active object with sparse rotation pointers and a clamped hurt count.
const fSize = 16 + 149 + 30;
const eSize = 16 + 1072 + 48 * 2 + 16 * (5 + 3 + 2);
const e2At = fSize + eSize;
function fixture() {
  const b = Buffer.alloc(3 + e2At + 16 + 712 + 40 * 2).subarray(3);
  for (const [at, kind, size] of [
    [0, 2, fSize],
    [fSize, 6, eSize],
    [e2At, 7, b.length - e2At],
  ]) {
    b.write('SOKU', at);
    b.writeUInt16LE(4, at + 4);
    b.writeUInt16LE(kind, at + 6);
    b.writeUInt32LE(size - 16, at + 8);
    b.writeUInt32LE(0xffffffff, at + 12);
  }
  b.writeUInt16LE(1, 16 + 2);
  b.writeInt16LE(-5, 16 + 19 + 65 + 36);
  b.writeFloatLE(-2.5, 16 + 149 + 8);
  b[16 + 149 + 24] = 1;
  b[16 + 149 + 25] = 1;
  for (const at of [fSize + 16 + 8, fSize + 16 + 12, e2At + 16]) b.writeUInt32LE(0x00010001, at);
  b.writeFloatLE(0.75, fSize + 32 + 528 + 266);
  const obj = fSize + 16 + 1072 + 48;
  b.writeUInt32LE(0xf1234567, obj);
  b[obj + 43] = 3;
  b[obj + 44] = 7;
  b[obj + 46] = 5;
  b[obj + 47] = 1;
  b.writeInt32LE(-23, obj + 48 + 9 * 16 + 12);
  b.writeUInt32LE(0xffffffff, e2At + 20);
  b.writeInt32LE(-123456, e2At + 24);
  b.writeInt8(-4, e2At + 24 + 28);
  b[e2At + 376 + 43] = 2;
  b.writeUInt32LE(123, e2At + 376 + 48);
  b.writeUInt16LE(0xfabc, e2At + 376 + 350);
  b.writeUInt32LE(0xf1234567, e2At + 728 + 40);
  b[e2At + 728 + 40 + 23] = 4;
  b.writeFloatLE(8, e2At + 728 + 40 + 36);
  return b;
}

test('independent unaligned v4 fixture round trips with null and variable object slots', () => {
  const bytes = fixture();
  const tick = decodeTick(bytes);
  assert.equal(tick.frame.players[1].flight, -5);
  assert.equal(tick.frame.objects[0].vx, -2.5);
  assert.equal(tick.ext.players[1].comboRate, 0.75);
  assert.equal(tick.ext.objects[1].attackRotBox[1].bottom, -23);
  assert.equal(tick.ext2.players[0].collisionType, -123456);
  assert.equal(tick.ext2.players[0].collisionLimit, -4);
  assert.equal(tick.ext2.players[1].keyHistory[89], 0xfabc);
  assert.equal(tick.ext2.objects[1].customData[3], 8);
  assert.deepEqual(encodeTick(tick), bytes);
});

test('bytewise fragmentation and coalesced triples at sequence wrap', () => {
  const hello = { control: 0x83, side: 0, cap: 128 };
  const bytes = Buffer.concat([encodeHello(hello), fixture(), encodeTick(emptyTick())]);
  const expected = [hello, decodeTick(fixture()), emptyTick()];
  const decoder = new WireDecoder();
  assert.deepEqual(
    Array.from(bytes).flatMap((x) => decoder.push(Uint8Array.of(x))),
    expected,
  );
  assert.equal(decoder.incomplete, false);
  assert.deepEqual(new WireDecoder().push(bytes), expected);
});

test('a repeated Hello is allowed only between ticks', () => {
  const hello = encodeHello({ control: 0x81, side: 1, cap: 128 });
  const tick = fixture();
  assert.equal(new WireDecoder().push(Buffer.concat([hello, tick, hello, tick])).length, 4);
  assert.throws(() => new WireDecoder().push(Buffer.concat([tick.subarray(0, fSize), hello])), /order/);
});

test('callback delivers valid messages before parsing a later malformed header', () => {
  const decoder = new WireDecoder();
  const events: number[] = [];
  const hello = encodeHello({ control: 0x81, side: 0, cap: 128 });
  const bytes = Buffer.concat([hello, fixture(), encodeTick(emptyTick()), Buffer.alloc(16)]);
  const collect = (item: Hello | WireTick) => {
    events.push('seq' in item ? item.seq : item.control);
  };
  decoder.push(bytes.subarray(0, 23), collect);
  assert.deepEqual(events, [0x81]);
  assert.throws(() => decoder.push(bytes.subarray(23), collect), /tag/);
  assert.deepEqual(events, [0x81, 0xffffffff, 0]);
});

test('bad headers, order, counts, seq, IDs, short and trailing bytes fail closed', () => {
  for (const at of [
    0,
    4,
    6,
    8,
    18,
    fSize + 12,
    fSize + 16 + 12,
    e2At + 12,
    e2At + 16,
    e2At + 728 + 40,
  ]) {
    const raw = fixture();
    raw[at] ^= 1;
    assert.throws(() => decodeTick(raw), 'byte ' + at);
  }
  const incomplete = fixture().subarray(0, -1);
  const decoder = new WireDecoder();
  assert.deepEqual(decoder.push(incomplete), []);
  assert.equal(decoder.incomplete, true);
  assert.throws(() => decodeTick(incomplete));
  assert.throws(() => decodeTick(Buffer.concat([fixture(), Buffer.of(1)])));
  assert.throws(() => decodeTick(fixture().subarray(fSize)), /order/);
  const huge = fixture().subarray(0, 16);
  huge.writeUInt32LE(0xffffffff, 8);
  assert.throws(() => new WireDecoder().push(huge), /length/);
});

test('maximum object prefix, clamped counts and box payload lengths', () => {
  const t = emptyTick();
  t.ext.total = [65535, 256];
  t.ext.sent = [256, 256];
  t.ext2.sent = [256, 256];
  const boxes = Array(5).fill({ left: 1, top: 2, right: 3, bottom: 4 });
  const full = {
    ...emptyExtObj(),
    nAttack: 5,
    nHurt: 5,
    attackRot: 31,
    hurt: boxes,
    attack: boxes,
    attackRotBox: boxes,
  };
  t.ext.objects = Array(512).fill(full);
  t.ext2.objects = Array(512).fill(emptyExt2Obj());
  const raw = encodeTick(t);
  assert.equal(raw.length, 16 + 149 + 16 + 148528 + 21208);
  assert.equal(decodeTick(raw).ext.objects[511].attackRotBox[4].bottom, 4);
});
