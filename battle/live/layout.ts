// Packed little-endian records in soku_bridge/wire.hpp order. One layout drives
// both directions. Raw float words are exposed as binary32 values.
export interface Layout<T> {
  size: number;
  read(view: DataView, at: number): T;
  write(view: DataView, at: number, value: T): void;
}
export type Value<L extends Layout<unknown>> = ReturnType<L['read']>;

function scalar(
  size: number,
  read: Layout<number>['read'],
  write: Layout<number>['write'],
): Layout<number> {
  return { size, read, write };
}
const u8 = scalar(
  1,
  (b, i) => b.getUint8(i),
  (b, i, v) => b.setUint8(i, v),
);
const i8 = scalar(
  1,
  (b, i) => b.getInt8(i),
  (b, i, v) => b.setInt8(i, v),
);
const u16 = scalar(
  2,
  (b, i) => b.getUint16(i, true),
  (b, i, v) => b.setUint16(i, v, true),
);
const i16 = scalar(
  2,
  (b, i) => b.getInt16(i, true),
  (b, i, v) => b.setInt16(i, v, true),
);
const u32 = scalar(
  4,
  (b, i) => b.getUint32(i, true),
  (b, i, v) => b.setUint32(i, v, true),
);
const i32 = scalar(
  4,
  (b, i) => b.getInt32(i, true),
  (b, i, v) => b.setInt32(i, v, true),
);
const f32 = scalar(
  4,
  (b, i) => b.getFloat32(i, true),
  (b, i, v) => b.setFloat32(i, v, true),
);

export function array<T>(item: Layout<T>, count: number): Layout<T[]> {
  return {
    size: item.size * count,
    read(b, at) {
      const result = new Array<T>(count);
      for (let i = 0; i < count; i++) result[i] = item.read(b, at + i * item.size);
      return result;
    },
    write(b, at, items) {
      if (items.length !== count) throw new Error('Wire v4 array length, expected ' + count);
      for (let i = 0; i < count; i++) item.write(b, at + i * item.size, items[i]);
    },
  };
}

function pair<T>(item: Layout<T>): Layout<[T, T]> {
  return {
    size: item.size * 2,
    read: (b, at) => [item.read(b, at), item.read(b, at + item.size)],
    write(b, at, [a, c]) {
      item.write(b, at, a);
      item.write(b, at + item.size, c);
    },
  };
}

function packed<F extends Record<string, Layout<unknown>>>(
  size: number,
  fields: F,
): Layout<{ [K in keyof F]: Value<F[K]> }> {
  let next = 0;
  const entries = Object.entries(fields).map(([name, layout]) => {
    const offset = next;
    next += layout.size;
    return { name, layout, offset };
  });
  if (next !== size) throw new Error('Wire v4 layout size mismatch, expected ' + size);
  return {
    size,
    read(b, at) {
      const result: Record<string, unknown> = {};
      for (const { name, layout, offset } of entries) result[name] = layout.read(b, at + offset);
      return result as { [K in keyof F]: Value<F[K]> };
    },
    write(b, at, result) {
      for (const { name, layout, offset } of entries) layout.write(b, at + offset, result[name]);
    },
  };
}

export const header = packed(16, { tag: u32, ver: u16, kind: u16, length: u32, seq: u32 });
export const hello = packed(4, { control: u8, side: u8, cap: u16 });
export const input = packed(3, { x: i8, y: i8, buttons: u8 });
export const dualInput = pair(input);
export const control = packed(1, { opcode: u8 });
const motion = { x: f32, y: f32, vx: f32, vy: f32 };
export const player = packed(65, {
  ...motion,
  face: i8,
  character: u8,
  action: u16,
  sequence: u16,
  pose: u16,
  sub: u16,
  hp: i16,
  spirit: u16,
  untech: u16,
  limit: u16,
  air: u16,
  flight: i16,
  cards: array(u16, 5),
  hits: u16,
  damage: u16,
  keys: input,
  grazeTimer: i16,
  grazeFrame: u8,
  maxSpirit: u16,
  spiritRegenDelay: u16,
  timeWithBrokenOrb: u16,
  groundDashCount: u8,
});
export const obj = packed(30, {
  ...motion,
  w: f32,
  h: f32,
  owner: u8,
  alive: u8,
  graze: u8,
  collision: u8,
  grazeCount: i16,
});
export const frame = packed(149, {
  weather: u16,
  count: u16,
  displayedWeather: u16,
  weatherCounter: u16,
  sceneId: u16,
  subMode: u16,
  matchState: i32,
  round: u8,
  p1Wins: u8,
  p2Wins: u8,
  players: pair(player),
});
export const box = packed(16, { left: i32, top: i32, right: i32, bottom: i32 });
const boxCounts = { nAttack: u8, nHurt: u8, hurtRot: u8, attackRot: u8 };
const flags = { frame: u32, image: u32, fflags: u32, aflags: u32 };
export const extPlayer = packed(528, {
  ...flags,
  hitstop: i16,
  ...boxCounts,
  hurt: array(box, 5),
  attack: array(box, 5),
  attackRotBox: array(box, 5),
  timeStop: i16,
  correction: u8,
  cardCount: u8,
  comboRate: f32,
  comboLimit: u16,
  cardGauge: u16,
  speedPower: f32,
  attackPower: f32,
  defensePower: f32,
  cardCost: array(u16, 5),
  skills: array(u8, 16),
  sorTimer: i16,
  healTimer: i16,
  grimoires: u16,
  fans: u16,
  dolls: f32,
  rod: f32,
  dragonStar: u16,
  drops: u16,
  dropTimer: u16,
  keyValid: u8,
  tailLen: u8,
  keys: array(i32, 8),
  tail: array(u8, 160),
});
export const ext = packed(1072, {
  time: u32,
  stage: u8,
  stage2: u8,
  bgm: u8,
  flags: u8,
  total: array(u16, 2),
  sent: array(u16, 2),
  players: pair(extPlayer),
});
export const extObj = packed(48, {
  id: u32,
  ...motion,
  ...flags,
  action: u16,
  hp: i16,
  hitstop: i16,
  dir: i8,
  ...boxCounts,
  active: u8,
});
export const ext2Player = packed(352, {
  collisionType: i32,
  gravityY: f32,
  counterHitDmgMultiplier: f32,
  playerWeather: i32,
  skillCancelCount: i32,
  forcedCounterHits: i16,
  techChoice: i16,
  attackLock: i16,
  skillLock: i16,
  collisionLimit: i8,
  weatherCounterHit: u8,
  chargeLatch: u8,
  damageLimited: u8,
  usedSkill: array(u8, 5),
  borderEscapeLock: u8,
  cardLock: u8,
  pennyLatch: u8,
  vaporShuffled: u8,
  bufferTimer: u8,
  movementCombination: u8,
  historyStatus: u8,
  commandCombination: u32,
  historySize: u32,
  effectiveSkillLevel: array(u8, 16),
  learnedSkills: array(u8, 16),
  keyInput: array(i32, 8),
  bufferedKeyInput: array(i32, 8),
  keyUp: array(i32, 6),
  keyHistory: array(u16, 90),
});
export const ext2 = packed(712, {
  sent: array(u16, 2),
  practiceCounter: u32,
  players: pair(ext2Player),
});
export const ext2Obj = packed(40, {
  id: u32,
  collisionType: i32,
  counterHitDmgMultiplier: f32,
  sequence: u16,
  pose: u16,
  sub: u16,
  forcedCounterHits: i16,
  grazeCounter: i16,
  collisionLimit: i8,
  customDataCount: u8,
  customData: array(f32, 4),
});
