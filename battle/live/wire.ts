import * as L from './layout.ts';
import type { Layout, Value } from './layout.ts';

export type Hello = Value<typeof L.hello>;
export type WireInput = Value<typeof L.input>;
export type Player = Value<typeof L.player>;
export type Obj = Value<typeof L.obj>;
export type ExtBox = Value<typeof L.box>;
export type ExtPlayer = Value<typeof L.extPlayer>;
export type ExtObj = Value<typeof L.extObj> & {
  hurt: ExtBox[];
  attack: ExtBox[];
  attackRotBox: ExtBox[];
};
export type Ext2Player = Value<typeof L.ext2Player>;
export type Ext2Obj = Value<typeof L.ext2Obj>;
export type Frame = Value<typeof L.frame> & { objects: Obj[] };
export type Ext = Value<typeof L.ext> & { objects: ExtObj[] };
export type Ext2 = Value<typeof L.ext2> & { objects: Ext2Obj[] };
export interface WireTick {
  seq: number;
  frame: Frame;
  ext: Ext;
  ext2: Ext2;
}

const magic = 0x554b4f53;
const version = 4;
const prefix = L.header.size;
const zero = new DataView(new ArrayBuffer(L.ext.size));

/** Zeroed packed fields for synthetic fixtures. All arrays are independent. */
export function emptyTick(seq = 0): WireTick {
  return {
    seq,
    frame: { ...L.frame.read(zero, 0), objects: [] },
    ext: { ...L.ext.read(zero, 0), objects: [] },
    ext2: { ...L.ext2.read(zero, 0), objects: [] },
  };
}
export function emptyExtObj(): ExtObj {
  return { ...L.extObj.read(zero, 0), hurt: [], attack: [], attackRotBox: [] };
}
export function emptyExt2Obj(): Ext2Obj {
  return L.ext2Obj.read(zero, 0);
}

function check(valid: boolean, field: string) {
  if (!valid) throw new Error('Invalid soku_bridge v4 ' + field);
}
function view(bytes: Uint8Array) {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}
function packet<T>(kind: number, seq: number, layout: Layout<T>, value: T, extra = 0) {
  check(seq === seq >>> 0, 'seq');
  const length = layout.size + extra;
  const bytes = Buffer.alloc(prefix + length);
  const b = view(bytes);
  L.header.write(b, 0, { tag: magic, ver: version, kind, length, seq });
  layout.write(b, prefix, value);
  return bytes;
}
function validInput({ x, y, buttons }: WireInput) {
  check(
    [-1, 0, 1].includes(x) &&
      [-1, 0, 1].includes(y) &&
      Number.isInteger(buttons) &&
      buttons >= 0 &&
      buttons <= 63,
    'input',
  );
}
function validHello({ control, side, cap }: Hello) {
  check(
    [0x80, 0x81, 0x83, 0x84].includes(control) && (side === 0 || side === 1) && cap === 128,
    'Hello',
  );
}
export function encodeHello(hello: Hello, seq = 0) {
  validHello(hello);
  return packet(1, seq, L.hello, hello);
}
export function encodeInput(seq: number, input: WireInput) {
  validInput(input);
  return packet(3, seq, L.input, input);
}
export function encodeControl(seq: number) {
  return packet(4, seq, L.control, { opcode: 2 });
}
export function encodeDualInput(seq: number, p1: WireInput, p2: WireInput) {
  validInput(p1);
  validInput(p2);
  return packet(5, seq, L.dualInput, [p1, p2]);
}

// Only object boxes are compact, in hurt, attack, then low-bit-first rotation order.
function objectBoxes({ nHurt, nAttack, attackRot }: Value<typeof L.extObj>) {
  const attacks = Math.min(nAttack, 5);
  let rotated = 0;
  for (let i = 0; i < attacks; i++) rotated += (attackRot >>> i) & 1;
  return [
    L.array(L.box, Math.min(nHurt, 5)),
    L.array(L.box, attacks),
    L.array(L.box, rotated),
  ] as const;
}
function extCount(ext: Value<typeof L.ext>) {
  for (const side of [0, 1]) {
    check(ext.sent[side] === Math.min(ext.total[side], 256), 'Ext count');
  }
  return ext.sent[0] + ext.sent[1];
}
function validate({ frame, ext, ext2 }: WireTick) {
  check(frame.count === frame.objects.length && frame.count <= 128, 'Frame count');
  check(extCount(ext) === ext.objects.length, 'Ext size');
  check(
    ext.sent[0] === ext2.sent[0] &&
      ext.sent[1] === ext2.sent[1] &&
      ext.objects.length === ext2.objects.length,
    'Ext2 count',
  );
  for (const p of ext.players) check(p.tailLen <= 160 && p.keyValid <= 2, 'Ext player');
  for (const p of ext2.players) {
    check(
      p.historyStatus === 0 || p.historyStatus === (p.historySize > 90 ? 2 : 1),
      'history status',
    );
  }
  for (const [i, o] of ext2.objects.entries()) {
    check(ext.objects[i].id === o.id, 'Ext2 object ID');
    check([0, 3, 4].includes(o.customDataCount), 'customDataCount');
  }
}

/** Test/loopback encoder. Counts are part of the sample and must agree. */
export function encodeTick(tick: WireTick): Buffer {
  validate(tick);
  const { seq, frame, ext, ext2 } = tick;
  const objects = L.array(L.obj, frame.count);
  const f = packet(2, seq, L.frame, frame, objects.size);
  objects.write(view(f), prefix + L.frame.size, frame.objects);
  const extra = ext.objects.reduce(
    (size, o) =>
      size + L.extObj.size + L.box.size * (o.hurt.length + o.attack.length + o.attackRotBox.length),
    0,
  );
  const e = packet(6, seq, L.ext, ext, extra);
  const b = view(e);
  let at = prefix + L.ext.size;
  for (const o of ext.objects) {
    L.extObj.write(b, at, o);
    at += L.extObj.size;
    const [hurt, attack, rot] = objectBoxes(o);
    hurt.write(b, at, o.hurt);
    attack.write(b, at + hurt.size, o.attack);
    rot.write(b, at + hurt.size + attack.size, o.attackRotBox);
    at += hurt.size + attack.size + rot.size;
  }
  const objects2 = L.array(L.ext2Obj, ext2.objects.length);
  const e2 = packet(7, seq, L.ext2, ext2, objects2.size);
  objects2.write(view(e2), prefix + L.ext2.size, ext2.objects);
  return Buffer.concat([f, e, e2]);
}

function readFrame(b: DataView): Frame {
  const frame = L.frame.read(b, prefix);
  const objects = L.array(L.obj, frame.count);
  check(b.byteLength === prefix + L.frame.size + objects.size, 'Frame length');
  return { ...frame, objects: objects.read(b, prefix + L.frame.size) };
}
function readExt(b: DataView): Ext {
  const ext = L.ext.read(b, prefix);
  const count = extCount(ext);
  const objects: ExtObj[] = [];
  let at = prefix + L.ext.size;
  for (let i = 0; i < count; i++) {
    const o = L.extObj.read(b, at);
    at += L.extObj.size;
    const [hurt, attack, rot] = objectBoxes(o);
    objects.push({
      ...o,
      hurt: hurt.read(b, at),
      attack: attack.read(b, at + hurt.size),
      attackRotBox: rot.read(b, at + hurt.size + attack.size),
    });
    at += hurt.size + attack.size + rot.size;
  }
  check(at === b.byteLength, 'Ext length');
  return { ...ext, objects };
}
function readExt2(b: DataView): Ext2 {
  const ext = L.ext2.read(b, prefix);
  const objects = L.array(L.ext2Obj, ext.sent[0] + ext.sent[1]);
  check(b.byteLength === prefix + L.ext2.size + objects.size, 'Ext2 length');
  return { ...ext, objects: objects.read(b, prefix + L.ext2.size) };
}

function readHeader(bytes: Uint8Array) {
  const h = L.header.read(view(bytes), 0);
  check(h.tag === magic, 'tag');
  check(h.ver === version, 'version');
  const n = h.length;
  switch (h.kind) {
    case 1:
      check(n === 4, 'Hello length');
      break;
    case 2:
      check(n >= 149 && n <= 149 + 30 * 128 && (n - 149) % 30 === 0, 'Frame length');
      break;
    case 6:
      check(n >= 1072 && n <= 148528 && (n - 1072) % 16 === 0, 'Ext length');
      break;
    case 7:
      check(n >= 712 && n <= 712 + 40 * 512 && (n - 712) % 40 === 0, 'Ext2 length');
      break;
    default:
      throw new Error('Unexpected soku_bridge packet kind ' + h.kind);
  }
  return h;
}

/** One decoder per TCP connection. Discard on error or disconnect. */
export class WireDecoder {
  private pending?: { seq: number; frame: Frame; ext?: Ext };
  private partial = new Uint8Array(prefix);
  private used = 0;

  private accept(bytes: Uint8Array, emit: (item: Hello | WireTick) => void) {
    const b = view(bytes);
    const { kind, seq } = L.header.read(b, 0);
    const previous = this.pending;
    // A new match may reannounce the controlled seat between complete ticks.
    if (kind === 1 && !previous) {
      const hello = L.hello.read(b, prefix);
      validHello(hello);
      emit(hello);
    } else if (kind === 2 && !previous) {
      this.pending = { seq, frame: readFrame(b) };
    } else if (kind === 6 && previous && !previous.ext) {
      check(seq === previous.seq, 'Ext seq');
      previous.ext = readExt(b);
    } else if (kind === 7 && previous?.ext) {
      check(seq === previous.seq, 'Ext2 seq');
      const tick = { seq, frame: previous.frame, ext: previous.ext, ext2: readExt2(b) };
      validate(tick);
      this.pending = undefined;
      emit(tick);
    } else throw new Error('Invalid soku_bridge v4 packet order');
  }

  push(chunk: Uint8Array): (Hello | WireTick)[];
  /** Handle each complete message synchronously before reading the next header. */
  push(chunk: Uint8Array, onItem: (item: Hello | WireTick) => void): void;
  push(chunk: Uint8Array, onItem?: (item: Hello | WireTick) => void) {
    const out: (Hello | WireTick)[] = [];
    const emit = onItem ?? ((item: Hello | WireTick) => out.push(item));
    while (chunk.length) {
      // Common case: parse directly from a complete packet, including pooled Buffer slices.
      if (!this.used && chunk.length >= prefix) {
        const size = prefix + readHeader(chunk).length;
        if (chunk.length >= size) {
          this.accept(chunk.subarray(0, size), emit);
          chunk = chunk.subarray(size);
          continue;
        }
      }
      // Fragmentation: copy a bounded header first, allocate only after checking the length.
      const n = Math.min(chunk.length, this.partial.length - this.used);
      this.partial.set(chunk.subarray(0, n), this.used);
      this.used += n;
      chunk = chunk.subarray(n);
      if (this.used !== this.partial.length) continue;
      if (this.used === prefix) {
        const packet = new Uint8Array(prefix + readHeader(this.partial).length);
        packet.set(this.partial);
        this.partial = packet;
      } else {
        this.accept(this.partial, emit);
        this.partial = new Uint8Array(prefix);
        this.used = 0;
      }
    }
    if (!onItem) return out;
  }
  get incomplete() {
    return this.used !== 0 || !!this.pending;
  }
}

/** Exactly one Frame + Ext + Ext2, without a Hello or trailing bytes. */
export function decodeTick(bytes: Uint8Array): WireTick {
  const decoder = new WireDecoder();
  const items = decoder.push(bytes);
  if (items.length !== 1 || !('frame' in items[0]) || decoder.incomplete)
    throw new Error('Expected one complete soku_bridge v4 tick');
  return items[0];
}
