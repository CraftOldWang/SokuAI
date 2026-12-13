/**
 * 【battle/ 仿真防腐层】让宏规划器从同一帧试走多组候选输入。
 * 预测树复用相同的按键前缀，向规划器返回完整分支或末帧出招结果。
 */

import type {
  BattleData,
  BattleObject,
  BattleState,
  InputWord,
  KeyInput,
  ObjectManager,
  PlayerHand,
  PlayerInputData,
  PlayerState,
  Side,
} from '../../types/soku.d.ts';
import {
  ACTION_ID,
  ACTION_RANGE,
  CHARACTER_ID,
  MATCH_PHASE,
  WEATHER_ID,
} from '../constants/common.ts';
import { YOUMU_OBJECT_ID, YOUMU_SPELL } from '../constants/characters/youmu.ts';
import { advanceFrame as advance } from '../core/advance-frame.mjs';
import type { AdvanceOptions } from '../core/advance-frame.mjs';
import {
  applyForecastInput as applyInput,
  GV as dispatchInput,
  sa as setAction,
  Ca as grounded,
  W as timeStop,
  eK as frameContext,
  rK as getPhase,
  hA as updateObjects,
  wCi as combatSuppressed,
  sZ as resolveBodyOverlap,
  SJ as moveFighter,
  IJ as updateFighterState,
  xJ as updateFighterTimersAndCards,
  yV as updateWeather,
  cW as updateEffects,
  kW as updateSpellBackground,
  TCi as updateWeatherEffects,
  ZK as flushFrameSoundEvents,
  qW as updateCamera,
  RCi as checkRoundEnd,
  NCi as updateMatchPhase,
  LCi as updateAfterimages,
  Ip as getAnimation,
  eB as collisionLimit,
} from '../core/game-rules.mjs';
import type { BattleContext } from '../core/game-rules.mjs';
import { resolveHits } from '../core/resolve-hits.mjs';

// Forecasts operate on the engine's fighting-frame schema. History samples,
// actor references and cards are immutable records. Their containers are not.
type Memory = Uint8Array | Uint32Array | Float32Array;
type FighterLists = {
  history: PlayerState['history'];
  deck: PlayerState['deck'];
  childrenA: PlayerState['childrenA'];
  afterimages: PlayerState['afterimages'];
  destroyedCards: PlayerState['destroyedCards'];
};
type ManagerLists = Pick<ObjectManager, 'slots' | 'order' | 'unusedIndexes'>;
interface ReceiptArena {
  fighters: Uint8Array[];
  fighterLists: [FighterLists, FighterLists];
  managers: [ManagerLists, ManagerLists];
  objects: [Uint8Array[], Uint8Array[]];
  rng: Uint32Array[];
  ground: Float32Array[];
  effects: BattleState['effectManager']['list'];
  trace: InputRecorder;
}

const terminalArenas: ReceiptArena[] = [];
const newFighterLists = (): FighterLists => ({
  history: [],
  deck: [],
  childrenA: [],
  afterimages: [],
  destroyedCards: [],
});
const newManagerLists = (): ManagerLists => ({ slots: [], order: [], unusedIndexes: [] });
function leaseArena(): ReceiptArena {
  return (
    terminalArenas.pop() ?? {
      fighters: [],
      fighterLists: [newFighterLists(), newFighterLists()],
      managers: [newManagerLists(), newManagerLists()],
      objects: [[], []],
      rng: [],
      ground: [],
      effects: [],
      trace: new InputRecorder(),
    }
  );
}
function returnArena(arena: ReceiptArena) {
  for (const lists of arena.fighterLists) {
    lists.history.length = 0;
    lists.deck.length = 0;
    lists.childrenA.length = 0;
    lists.afterimages.length = 0;
    lists.destroyedCards.length = 0;
  }
  for (const lists of arena.managers) {
    lists.slots.length = 0;
    lists.order.length = 0;
    lists.unusedIndexes.length = 0;
  }
  arena.effects.length = 0;
  // Nesting is possible, but only retain a small worker-local free list.
  if (terminalArenas.length < 8) terminalArenas.push(arena);
}
const abandonedArenas = new FinalizationRegistry(returnArena);

function copyList<T>(source: T[], scratch?: T[]): T[] {
  if (!scratch) return source.slice();
  scratch.length = source.length;
  for (let i = 0; i < source.length; i++) {
    if (i in source) scratch[i] = source[i];
    else delete scratch[i];
  }
  return scratch;
}
function copyMemory<T extends Memory>(source: T, arena?: T[], key = 0): T {
  if (!arena) return source.slice() as T;
  const buffer = arena[key];
  if (!buffer || buffer.length !== source.length) return (arena[key] = source.slice() as T);
  buffer.set(source);
  return buffer;
}
function cloneFighter(p: PlayerState, side: Side, arena?: ReceiptArena): PlayerState {
  const next = { ...p };
  const lists = arena?.fighterLists[side];
  next.mem = copyMemory(p.mem, arena?.fighters, side);
  next.history = copyList(p.history, lists?.history);
  next.deck = copyList(p.deck, lists?.deck);
  next.inputManager = { ...p.inputManager };
  next.inputData = cloneInputData(p.inputData);
  next.hand = { ...p.hand, cards: p.hand.cards.slice(), used: p.hand.used.slice() };
  next.childrenA = copyList(p.childrenA, lists?.childrenA);
  next.sprite = p.sprite && { ...(p.sprite as object) };
  next.afterimages = copyList(p.afterimages, lists?.afterimages);
  next.destroyedCards = copyList(p.destroyedCards, lists?.destroyedCards);
  return next;
}
function cloneInputData(input: PlayerInputData): PlayerInputData {
  const next = { ...input };
  next.keyInput = { ...input.keyInput };
  next.bufferedKeyInput = { ...input.bufferedKeyInput };
  next.commandInputBuffer = input.commandInputBuffer.slice();
  return next;
}
function cloneObject(
  o: BattleObject,
  memory: Uint8Array[] | undefined,
  index: number,
): BattleObject {
  const next = { ...o };
  next.mem = copyMemory(o.mem, memory, index);
  next.children = o.children.slice();
  next.childrenA = o.childrenA.slice();
  next.customData = o.customData.slice();
  next.customRect = o.customRect && { ...o.customRect };
  next.sprite = o.sprite && { ...(o.sprite as object) };
  next.spriteRect = o.spriteRect && { ...(o.spriteRect as object) };
  next.spriteScroll = o.spriteScroll && { ...(o.spriteScroll as object) };
  const tail = o.tail as { points: unknown[] } | null;
  next.tail = tail && { ...tail, points: tail.points.slice() };
  return next;
}
function cloneManager(
  m: ObjectManager,
  memory?: Uint8Array[],
  lists?: ManagerLists,
): ObjectManager {
  const slots = copyList(m.slots, lists?.slots);
  for (const handle of m.order) {
    const index = handle & 65535;
    slots[index] = cloneObject(slots[index]!, memory, index);
  }
  return {
    ...m,
    slots,
    order: copyList(m.order, lists?.order),
    unusedIndexes: copyList(m.unusedIndexes, lists?.unusedIndexes),
  };
}
function copyRecords<T>(records: T[]): T[] {
  return records.map((record) => ({ ...record }));
}
function forkForecastFrame(
  s: BattleState,
  receiptOnly: boolean,
  arena?: ReceiptArena,
  compact = false,
): BattleState {
  // Legacy snapshots can carry a second object/effect list with shared refs.
  if (
    s.objects.length ||
    s.effects.length ||
    s.players.some((p) => !p.history || !p.afterimages || !p.destroyedCards)
  )
    return structuredClone(s);
  const w = s.weather;
  // The omitted end phases are the only writers of existing effects and
  // weather presentation records. Spawns can still append effects.
  const weather: BattleState['weather'] = receiptOnly
    ? { ...w }
    : {
        ...w,
        hailStones: copyRecords(w.hailStones),
        particles: copyRecords(w.particles),
        sky: { ...w.sky, entries: copyRecords(w.sky.entries) },
        tint: { ...w.tint, target: [...w.tint.target], value: [...w.tint.value] },
      };
  return {
    ...s,
    players: [
      cloneFighter(s.players[0], 0, compact ? arena : undefined),
      cloneFighter(s.players[1], 1, compact ? arena : undefined),
    ],
    rng: { ...s.rng, mt: copyMemory(s.rng.mt, arena?.rng) },
    objects: [],
    effects: [],
    objectManagers: [
      cloneManager(s.objectManagers[0], arena?.objects[0], arena?.managers[0]),
      cloneManager(s.objectManagers[1], arena?.objects[1], arena?.managers[1]),
    ],
    effectManager: {
      ...s.effectManager,
      list: receiptOnly
        ? copyList(s.effectManager.list, arena?.effects)
        : copyRecords(s.effectManager.list),
    },
    groundHeight: copyMemory(s.groundHeight, arena?.ground),
    wallPin: [...s.wallPin],
    camera: { ...s.camera },
    spellBackground: { ...s.spellBackground, slots: [...s.spellBackground.slots] },
    weather,
  };
}
/** 复制预测会改写的容器，共享只读历史记录以降低分支开销。 */
export function cloneForecastFrame(s: BattleState): BattleState {
  return forkForecastFrame(s, false);
}
function cloneReceiptFrame(s: BattleState): BattleState {
  return forkForecastFrame(s, true);
}
export const genericAdvanceOptions = {
  cloneFrame: cloneForecastFrame,
  applyInput,
} satisfies AdvanceOptions;

type InputOwner = Pick<PlayerState, 'inputData' | 'inputManager'>;
type InputParts = [PlayerInputData, KeyInput, KeyInput, KeyInput];
type InputTraceEntry = [part: number, key: PropertyKey, value: unknown];
type RawInput = InputOwner & Pick<PlayerState, 'actionId' | 'simultaneousButtonsOff' | 'direction'>;
type InputCandidate = { raw: RawInput; parts: InputParts };
const INPUT = 0,
  KEY = 1,
  BUFFER = 2,
  MANAGER = 3;
function partsOf(p: InputOwner): InputParts {
  return [p.inputData, p.inputData.keyInput, p.inputData.bufferedKeyInput, p.inputManager];
}

function fieldBits(fields: readonly string[]): Record<PropertyKey, number | undefined> {
  const bits = Object.create(null);
  for (let i = 0; i < fields.length; i++) bits[fields[i]] = 1 << i;
  return bits;
}
const inputFields = fieldBits([
  'keyInput',
  'bufferedKeyInput',
  'keyUpA',
  'keyUpB',
  'keyUpC',
  'keyUpD',
  'keyUpE',
  'keyUpF',
  'bufferTimer',
  'commandInputBuffer',
  'movementCombination',
  'commandCombination',
]);
const keyFields = fieldBits([
  'horizontalAxis',
  'verticalAxis',
  'a',
  'b',
  'c',
  'd',
  'changeCard',
  'spellcard',
]);
type InputRecord = Record<PropertyKey, unknown>;

// Two words share a world transition if the first reads of its input fields
// agree. The ordered writes still have to be replayed on the new input history.
class InputRecorder {
  readonly reads: InputTraceEntry[] = [];
  readonly writes: InputTraceEntry[] = [];
  readonly #flags = new Uint16Array(4);
  readonly #extra = new Map<PropertyKey, number>();
  readonly #proxies: InputParts;
  #player?: PlayerState;
  raw?: InputParts;

  constructor() {
    this.#proxies = [
      this.#proxy(INPUT, inputFields),
      this.#proxy(KEY, keyFields),
      this.#proxy(BUFFER, keyFields),
      this.#proxy(MANAGER, keyFields),
    ] as unknown as InputParts;
  }

  #proxy(part: number, fields: Record<PropertyKey, number | undefined>) {
    const current = () => this.raw![part] as unknown as InputRecord;
    const partBit = 1 << part;
    return new Proxy<InputRecord>(
      {},
      {
        get: (_, key) => {
          const target = current();
          if (part === INPUT && key === 'keyInput' && target[key] === this.raw![KEY])
            return this.#proxies[KEY];
          if (part === INPUT && key === 'bufferedKeyInput' && target[key] === this.raw![BUFFER])
            return this.#proxies[BUFFER];
          const bit = fields[key];
          if (bit !== undefined) {
            if (!(this.#flags[part] & bit)) {
              this.#flags[part] |= bit;
              this.reads.push([part, key, target[key]]);
            }
          } else {
            const touched = this.#extra.get(key) ?? 0;
            if (!(touched & partBit)) {
              this.#extra.set(key, touched | partBit);
              this.reads.push([part, key, target[key]]);
            }
          }
          return target[key];
        },
        set: (_, key, value) => {
          const bit = fields[key];
          if (bit !== undefined) this.#flags[part] |= bit;
          else this.#extra.set(key, (this.#extra.get(key) ?? 0) | partBit);
          this.writes.push([part, key, value]);
          current()[key] = value;
          return true;
        },
        has: (_, key) => key in current(),
        ownKeys: () => Reflect.ownKeys(current()),
        getOwnPropertyDescriptor: (_, key) => Reflect.getOwnPropertyDescriptor(current(), key),
        getPrototypeOf: () => Reflect.getPrototypeOf(current()),
        deleteProperty: (_, key) => Reflect.deleteProperty(current(), key),
      },
    );
  }

  start(player: PlayerState) {
    this.#player = player;
    this.raw = partsOf(player);
    this.resume();
    return this;
  }
  resume() {
    this.#player!.inputData = this.#proxies[INPUT];
    this.#player!.inputManager = this.#proxies[MANAGER];
  }
  detach() {
    this.#player!.inputData = this.raw![INPUT];
    this.#player!.inputManager = this.raw![MANAGER];
  }
  clear() {
    if (this.#player) this.detach();
    this.#player = undefined;
    this.raw = undefined;
    this.#flags.fill(0);
    this.#extra.clear();
    this.reads.length = 0;
    this.writes.length = 0;
  }
}

function installInput(p: PlayerState, raw: InputOwner) {
  p.inputManager = raw.inputManager;
  p.inputData = raw.inputData;
}

// This starts at the selected input dispatch in a fighting frame. Keep the remaining
// engine phases in advanceFrame order, including collisions and world timers.
function finishDispatchFrame(
  state: BattleState,
  previous: BattleState,
  side: Side,
  word: InputWord,
  data: BattleData,
  dispatch: typeof dispatchInput,
  receiptOnly: boolean,
  quietReceipt: boolean,
) {
  const [p1, p2] = state.players;
  const context = frameContext(state, data);
  dispatch(context, side === 0 ? p1 : p2);
  if (side === 0) dispatchInput(context, p2);
  p1.prevWord = side === 0 ? word : 0;
  p2.prevWord = side === 1 ? word : 0;
  if (quietReceipt && finishQuietReceipt(context)) return state;
  updateObjects(context, 0);
  updateObjects(context, 1);
  if (!combatSuppressed(state)) resolveHits(context);
  resolveBodyOverlap(context);
  for (const p of state.players) moveFighter(context, p);
  for (const p of state.players) updateFighterState(context, p);
  for (const p of state.players) updateFighterTimersAndCards(context, p);
  if (receiptOnly) return state;
  updateWeather(state);
  updateEffects(state, data);
  updateSpellBackground(state.spellBackground, state.players);
  updateWeatherEffects(frameContext(state, data));
  const phase = getPhase(previous);
  flushFrameSoundEvents(state, phase.handler, phase.frameCount);
  updateCamera(state);
  checkRoundEnd(state);
  updateMatchPhase(state, data);
  updateAfterimages(state.players, previous.players);
  state.frame++;
  return state;
}

function inputFor(p: PlayerState, word: InputWord, data: BattleData): RawInput {
  const inputData = {
    ...p.inputData,
    bufferedKeyInput: { ...p.inputData.bufferedKeyInput },
    commandInputBuffer: p.inputData.commandInputBuffer.slice(),
  };
  const next = {
    inputData,
    inputManager: p.inputManager,
    actionId: p.actionId,
    simultaneousButtonsOff: p.simultaneousButtonsOff,
    direction: p.direction,
  };
  applyInput(next as PlayerState, word, 'none', data, {} as BattleContext);
  return next;
}

function agrees(reads: InputTraceEntry[], input: InputParts) {
  for (const [part, key, value] of reads)
    if ((input[part] as unknown as Record<PropertyKey, unknown>)[key] !== value) return false;
  return true;
}

// At this point physics, opponent updates and animation have already run.
// Use the pose that dispatch actually reads, even on a recovery/charge tick.
// Each bit denotes a possible way out of the current action. A conservative
// upper bound is enough: a matching input takes the exact engine branch.
const CLOSED = 1,
  STORY = 2,
  UP = 4,
  MOTION = 8,
  SPECIAL = 16,
  CARD = 32;
const NORMAL_A = 64,
  NORMAL_B = 128,
  NORMAL_C = 256;
const dispatchLockCharacters: readonly number[] = [
  CHARACTER_ID.REIMU,
  CHARACTER_ID.SAKUYA,
  CHARACTER_ID.REMILIA,
  CHARACTER_ID.YUYUKO,
  CHARACTER_ID.IKU,
];

/** 资源不可变，缓存 560 可转入的普通攻击与移动的 moveLock 上界。 */
const recoveryMoveLocks = new WeakMap<BattleData, Map<number, number>>();
function recoveryMoveLock(data: BattleData, characterId: number) {
  let locks = recoveryMoveLocks.get(data);
  if (!locks) recoveryMoveLocks.set(data, (locks = new Map()));
  let limit = locks.get(characterId);
  if (limit !== undefined) return limit;
  limit = -Infinity;
  for (const [first, last] of [
    [ACTION_ID.DASH_FORWARD, ACTION_ID.HARD_LAND],
    [ACTION_RANGE.MELEE[0], ACTION_RANGE.SHOT[1]],
  ] as const) {
    for (let id = first; id <= last; id++) {
      const group = data.actionSequences(characterId, id);
      if (group.kind !== 'ok') continue;
      for (const sequence of group.sequences) limit = Math.max(limit, sequence.moveLock);
    }
  }
  locks.set(characterId, limit);
  return limit;
}

/** 在输入分派时按实际姿势、接触和角色规则求出必须完整试走的输入类别。 */
function lockedDispatch(ctx: BattleContext, p: PlayerState, metadata: ForecastMetadata) {
  const id = p.actionId;
  if (
    id < ACTION_RANGE.MELEE[0] ||
    id > ACTION_RANGE.SKILL[1] ||
    !dispatchLockCharacters.includes(p.characterId)
  )
    return 0;
  const group = ctx.data.actionSequences(p.characterId, id);
  if (group.kind !== 'ok') return 0;
  const ring = group.sequences;
  const seq = ring[p.sequenceId % ring.length];
  const pose = seq.poses[p.framePoseId ?? p.poseId];
  if (!pose.cancellable && !pose.highJumpCancellable) return CLOSED;
  const whiff = p.collisionType === 0 || p.collisionType === 3;
  if (p.characterId === CHARACTER_ID.REIMU) {
    // 灵梦攻击未接触时，普通攻击、技能和冲刺都不能取消。
    // 仍逐项检查换牌、用卡、高跳和剧情指令；接触后交回完整分派。
    return whiff ? STORY | CARD | UP : 0;
  }
  if (
    id === 560 &&
    (p.characterId === CHARACTER_ID.REMILIA || p.characterId === CHARACTER_ID.YUYUKO) &&
    seq.actionLock > recoveryMoveLock(ctx.data, p.characterId)
  ) {
    // 这两个招式的普攻、冲刺和飞行都要通过动作锁比较。高跳取消、
    // 剧情输入、技能和牌仍需按实际缓冲和接触状态分派。
    let gates = STORY;
    if (pose.highJumpCancellable) gates |= UP | MOTION;
    if (pose.cancellable && !short(p, 2124) && !short(p, 1316)) {
      gates |= SPECIAL | CARD;
    }
    return gates;
  }
  if (whiff && (p.characterId === CHARACTER_ID.IKU || p.characterId === CHARACTER_ID.YUYUKO)) {
    // 衣玖和幽幽子的普通攻击、冲刺和飞行取消要求接触。
    // 挥空时仍可能大跳，幽幽子的两段 A 连按也能接续。
    let gates = STORY;
    if (pose.highJumpCancellable) gates |= UP;
    if (pose.cancellable && !short(p, 2124)) {
      if (!short(p, 1316)) {
        gates |= SPECIAL;
        if (!p.mem[2102] && p.hand.cards.length) gates |= CARD;
      }
      if (p.characterId === CHARACTER_ID.YUYUKO && (id === 300 || id === 320)) gates |= NORMAL_A;
    }
    return gates;
  }
  if (p.characterId !== CHARACTER_ID.SAKUYA) return 0;
  const ground = grounded(ctx, p);
  const lock = seq.actionLock;
  let gates = STORY;
  if (ground && pose.highJumpCancellable && lock >= 10) gates |= UP;
  if (whiff) return gates;
  if (ground || p.airDashCount < (short(p, 1324) === WEATHER_ID.TEMPEST ? 3 : 2)) {
    gates |= MOTION;
    if (ground && lock >= 40) gates |= UP;
  }
  if (!pose.cancellable || short(p, 2124)) return gates;
  // Neutral timeline ticks can install a skill card. The established normal
  // receipts and their move locks are independent of the learned skills.
  const limits = metadata.normalLocks[ground ? 'ground' : 'air'];
  if (lock <= limits[0] || (ground && [300, 320, 321, 330].includes(id))) gates |= NORMAL_A;
  if (p.spirit >= 200) {
    if (lock <= limits[1]) gates |= NORMAL_B;
    if (lock <= limits[2]) gates |= NORMAL_C;
    if (!short(p, 1316)) gates |= SPECIAL;
  }
  if (!short(p, 1316) && !p.mem[2102] && p.hand.cards.length) gates |= CARD;
  return gates;
}

function staysLocked(gates: number, input: InputParts) {
  if (!gates) return true;
  const [state, key, buffer] = input;
  if (key.changeCard === 1) return false;
  if (gates === CLOSED) return true;
  const cmd = state.commandCombination;
  if (
    (cmd >= 700 && cmd < 800) ||
    (gates & UP && key.verticalAxis < 0) ||
    (gates & MOTION && (key.d || state.movementCombination)) ||
    (gates & SPECIAL && cmd) ||
    (gates & CARD && (key.spellcard || buffer.spellcard))
  )
    return false;
  return !(
    (gates & NORMAL_A && (key.a === 2 || buffer.a || state.keyUpA === 1 || state.keyUpA === 2)) ||
    (gates & NORMAL_B && (key.b === 2 || buffer.b || state.keyUpB === 1 || state.keyUpB === 2)) ||
    (gates & NORMAL_C && (key.c === 2 || buffer.c || state.keyUpC === 1 || state.keyUpC === 2))
  );
}

function overlay(
  state: BattleState,
  side: Side,
  word: InputWord,
  raw: RawInput,
  writes: InputTraceEntry[],
): BattleState {
  const input = partsOf(raw);
  for (const [part, key, value] of writes)
    (input[part] as unknown as Record<PropertyKey, unknown>)[key] = value;
  const players: BattleState['players'] = [...state.players];
  players[side] = {
    ...players[side],
    prevWord: word,
    inputData: raw.inputData,
    inputManager: raw.inputManager,
  };
  return { ...state, players };
}

const short = (p: PlayerState, k: number) => ((p.mem[k] | (p.mem[k + 1] << 8)) << 16) >> 16;
const buttons = ['a', 'b', 'c', 'd', 'changeCard', 'spellcard'] as const;

function quietOpponent(q: PlayerState, alreadyPolled: boolean) {
  if (q.actionId > ACTION_ID.WALK_BACKWARD || q.hp <= 0 || q.roundLost) return false;
  if (alreadyPolled) return true;
  // A neutral P2 word can still dispatch a buffered attack on this tick.
  return (
    q.characterId === CHARACTER_ID.YOUMU &&
    !q.inputData.commandCombination &&
    !q.inputData.movementCombination &&
    buttons.every((k) => !q.inputData.keyInput[k] && !q.inputData.bufferedKeyInput[k]) &&
    (['keyUpA', 'keyUpB', 'keyUpC', 'keyUpD', 'keyUpE', 'keyUpF'] as const).every(
      (k) => !q.inputData[k],
    )
  );
}

function hasInteractiveObjects(state: BattleState) {
  return state.objectManagers.some((manager, side) =>
    manager.order.some((handle) => {
      const obj = manager.slots[handle & 65535];
      const owner = state.players[side];
      // Dormant Youmu Myon and its visual trails have no collision. An
      // outstanding mailbox message can make the follower attack on this tick.
      return (
        obj &&
        !(
          owner.characterId === CHARACTER_ID.YOUMU &&
          obj.actionId === YOUMU_OBJECT_ID.MYON &&
          obj.collisionLimit === 0 &&
          (obj.customData[2] === 1 ||
            (obj.customData[2] === 0 && obj.sequenceId === 0 && !owner.mem[2258]))
        )
      );
    }),
  );
}

// A terminal generic recipe reads entry, card and input receipts. Once actual
// dispatch is done, fighter movement and timers cannot change those fields.
// A live object program or a fighter attack can still replace the entry.
function finishQuietReceipt(ctx: BattleContext) {
  const { state } = ctx;
  if (state.objects.length || state.effects.length) return false;
  for (const manager of state.objectManagers) {
    for (const handle of manager.order) {
      const obj = manager.slots[handle & 65535]!,
        owner = state.players[obj.owner];
      if (
        owner.characterId !== CHARACTER_ID.YOUMU ||
        obj.actionId !== YOUMU_OBJECT_ID.MYON ||
        obj.collisionLimit !== 0 ||
        (obj.sequenceId !== 1 && (obj.sequenceId !== 0 || short(owner, 2258)))
      )
        return false;
    }
  }
  for (const p of state.players) {
    if (
      p.characterId === CHARACTER_ID.YOUMU &&
      (p.actionId === YOUMU_SPELL.SHORT_CLONE.actionId ||
        p.actionId === YOUMU_SPELL.LONG_CLONE.actionId)
    )
      return false;
    if (
      p.collisionType === 0 &&
      collisionLimit(p) > 0 &&
      getAnimation(ctx, p)?.frame.attackBoxes.length
    )
      return false;
  }
  return true;
}

function projectReceipt(p: PlayerState): FighterReceipt {
  return {
    actionId: p.actionId,
    sequenceId: p.sequenceId,
    currentFrame: p.currentFrame,
    poseFrame: p.poseFrame,
    hand: p.hand,
    pennyActive: p.mem[2108],
  };
}

// A grounded Sakuya normal or high jump has no damaging hitbox or object on
// entry. In an empty arena with a passive opponent, nothing after dispatch can
// replace its receipt. Other situations use the exact shared world transition.
function groundDispatch(ctx: BattleContext, p: PlayerState, side: Side) {
  const q = ctx.state.players[1 - side];
  if (
    p.characterId !== CHARACTER_ID.SAKUYA ||
    (p.actionId > ACTION_ID.WALK_BACKWARD &&
      (p.actionId < ACTION_RANGE.MELEE[0] || p.actionId > ACTION_RANGE.SKILL[1])) ||
    p.hitstop ||
    short(q, timeStop) ||
    p.hp <= 0 ||
    p.roundLost ||
    !grounded(ctx, p) ||
    !quietOpponent(q, side === 1) ||
    hasInteractiveObjects(ctx.state)
  )
    return;
  const range = Math.fround(q.positionX - p.positionX);
  if (p.direction * range <= 0) return;
  const group = ctx.data.actionSequences(CHARACTER_ID.SAKUYA, p.actionId);
  if (group.kind !== 'ok') return;
  const ring = group.sequences;
  const seq = ring[p.sequenceId % ring.length],
    pose = seq.poses[p.framePoseId ?? p.poseId];
  return {
    id: p.actionId,
    direction: p.direction,
    far: Math.abs(range) > 90,
    lock: seq.actionLock,
    normal: pose.cancellable && !short(p, 2124),
    highJump: pose.highJumpCancellable && seq.actionLock >= 10,
    contact: p.actionId < ACTION_RANGE.MELEE[0] || (p.collisionType !== 0 && p.collisionType !== 3),
    spirit: p.spirit,
  };
}

function normalReceipt(
  f: DispatchFacts,
  raw: PlayerInputData,
  kind: ProjectedInput,
  metadata: ForecastMetadata,
) {
  const { keyInput: key, bufferedKeyInput: buffer } = raw;
  if (
    key.changeCard ||
    key.spellcard ||
    buffer.spellcard ||
    raw.commandCombination ||
    raw.movementCombination
  )
    return;
  if (kind === 'jump' && f.id >= ACTION_RANGE.MELEE[0] && f.highJump && key.verticalAxis < 0) {
    return key.horizontalAxis === 0
      ? ACTION_ID.HIGH_JUMP_NEUTRAL
      : key.horizontalAxis * f.direction > 0
        ? ACTION_ID.HIGH_JUMP_FORWARD
        : ACTION_ID.HIGH_JUMP_BACKWARD;
  }
  if (kind === 'jump' || !f.normal || !f.contact || key.verticalAxis < 0 || key.d) return;
  // Only a fresh, unambiguous button edge. Button buffers and movement history
  // otherwise have priority over the requested move.
  const button = kind;
  if (key[button] !== 1 || !buffer[button]) return;
  for (const [k, edge] of [
    ['a', 'keyUpA'],
    ['b', 'keyUpB'],
    ['c', 'keyUpC'],
  ] as const)
    if (k !== button && (key[k] || buffer[k] || raw[edge] === 1 || raw[edge] === 2)) return;
  const forward = key.horizontalAxis * f.direction;
  const down = key.verticalAxis > 0;
  let id;
  if (button === 'a') {
    if (down) id = forward > 0 ? 304 : 303;
    else if (forward > 0) id = 302;
    else if (forward < 0) id = 330;
    else if (f.id === 300 || f.id === 320 || f.id === 321) id = f.id === 300 ? 320 : f.id + 1;
    else id = f.far ? 301 : 300;
  } else {
    const base = button === 'b' ? 400 : 410;
    id = base + (down ? 2 : forward > 0 ? 1 : 0);
  }
  const move = metadata.moves.get(id);
  // A failed directional move can fall through to another normal.
  if (!move || f.lock > move.moveLock || f.spirit < (move.minSpirit ?? 0)) return;
  return id;
}

/** Fighter fields that terminal forecasts retain after dispatch and collision. */
/** 输入处理和碰撞后保留的本方动作、动画进度与手牌，用于核对出招。 */
export interface FighterReceipt {
  readonly actionId: number;
  readonly sequenceId: number;
  readonly currentFrame: number;
  readonly poseFrame: number;
  readonly hand: PlayerHand;
  readonly pennyActive: number;
}

/** Move locks already computed by the caller for the current fighter profile. */
/** 调用方预先算好的招式锁定条件，供快速判断能否转招。 */
export interface ForecastMetadata {
  normalLocks: Readonly<Record<'ground' | 'air', readonly number[]>>;
  moves: ReadonlyMap<number, { moveLock: number; minSpirit?: number }>;
}

type ProjectedInput = 'jump' | 'a' | 'b' | 'c';
type DispatchFacts = NonNullable<ReturnType<typeof groundDispatch>>;
type Projection = { facts: DispatchFacts; reads: InputTraceEntry[] };
type ReceiptFrame = { players: (FighterReceipt | PlayerState)[] };
type Transition<T> = {
  reads: InputTraceEntry[];
  writes: InputTraceEntry[];
  lock: number;
  projection?: Projection;
  next: T;
};

/** A full checkpoint. Treat its state as read-only while the session uses it. */
/** 可继续推演的完整检查点，会话使用期间须保持其状态只读。 */
export interface ForecastNode {
  readonly state: BattleState;
  /** @internal */
  transitions: Transition<ForecastNode>[];
  /** @internal */
  children: Map<InputWord, ForecastNode> | null;
  /** @internal */
  receipts: Transition<{ state: ReceiptFrame }>[];
  /** @internal */
  receiptWords: Map<InputWord, ReceiptFrame> | null;
  /** @internal */
  inputs: Map<InputWord, InputCandidate> | null;
  /** @internal */
  checkpoint: { state: BattleState; reads: InputTraceEntry[] } | null;
  /** @internal */
  shareDispatch: boolean;
}

/** 分支保留独立状态，末帧只保留回执所需字段，临时战局按会话复用。 */
function createForecastTree(
  state: BattleState,
  side: Side,
  data: BattleData,
  metadata: ForecastMetadata | undefined,
  compactReceipts: boolean,
) {
  // Generic terminal recipes keep only their selected fighter's receipt.
  // Checkpoints and continuations own their memory, so this arena can be reused
  // even when the next terminal starts from a different wait or command prefix.
  // 完整回执保留角色内存，物件、随机数和地形都不会离开本次末帧推演。
  const lease = {};
  let arena: ReceiptArena | undefined;
  let closed = false;
  function scratch() {
    if (closed) throw Error('Forecast session is closed');
    if (!arena) {
      arena = leaseArena();
      abandonedArenas.register(lease, arena, lease);
    }
    return arena;
  }
  function close() {
    closed = true;
    if (arena) {
      abandonedArenas.unregister(lease);
      returnArena(arena);
      arena = undefined;
    }
  }
  const cloneTerminal = (s: BattleState) => forkForecastFrame(s, true, scratch(), compactReceipts);
  function node(
    state: BattleState,
    shareDispatch: boolean,
    transitions: Transition<ForecastNode>[] = [],
  ): ForecastNode {
    return {
      state,
      transitions,
      children: null,
      receipts: [],
      receiptWords: null,
      inputs: null,
      checkpoint: null,
      shareDispatch,
    };
  }
  function candidate(parent: ForecastNode, word: InputWord) {
    const inputs = (parent.inputs ??= new Map());
    let input = inputs.get(word);
    if (!input) {
      const raw = inputFor(parent.state.players[side], word, data);
      input = { raw, parts: partsOf(raw) };
      inputs.set(word, input);
    }
    return input;
  }
  function reuse<T extends { state: ReceiptFrame }>(
    parent: ForecastNode,
    word: InputWord,
    transitions: Transition<T>[],
  ) {
    if (!transitions.length || parent.state.matchState !== MATCH_PHASE.FIGHTING) return;
    const input = candidate(parent, word).parts;
    // 只有输入仍满足锁定条件、且先前分支实际读取的字段相符时，才复用该次状态转移。
    for (const t of transitions) {
      if (staysLocked(t.lock, input) && agrees(t.reads, input)) return t;
    }
  }
  function step(parent: ForecastNode, word: InputWord, receiptOnly = false): ReceiptFrame {
    if (closed) throw Error('Forecast session is closed');
    const saved = parent.children?.get(word);
    if (saved) return saved.state;
    // Fighting-frame receipts consume only fighter fields. Once character
    // updates, object contacts and fighter timers finish, the rest of the
    // tick updates world/presentation and round flags. Keep these partial
    // transitions out of the tree of states that can advance another tick.
    receiptOnly &&= parent.state.matchState === MATCH_PHASE.FIGHTING;
    if (receiptOnly) {
      const savedReceipt = parent.receiptWords?.get(word);
      if (savedReceipt) return savedReceipt;
    }
    let result: ForecastNode | undefined;
    const t = reuse(parent, word, parent.transitions);
    if (receiptOnly) {
      if (t) return t.next.state;
      const receipt = reuse(parent, word, parent.receipts);
      if (receipt) return receipt.next.state;
    }
    if (t) {
      const raw = candidate(parent, word).raw;
      parent.inputs!.delete(word);
      result = node(
        overlay(t.next.state, side, word, raw, t.writes),
        parent.shareDispatch && word === 0,
        t.next.transitions,
      );
    }
    if (!result) {
      const clone = receiptOnly ? cloneTerminal : cloneForecastFrame;
      let trace: InputRecorder | undefined,
        projection: Projection | undefined,
        lock = 0;
      const afterInputs =
        parent.state.matchState === MATCH_PHASE.FIGHTING
          ? (s: BattleState) => {
              trace = scratch().trace.start(s.players[side]);
            }
          : undefined;
      /** 只在输入字段吻合时复用分派前的战局，否则调用原始判定。 */
      function dispatch(ctx: BattleContext, p: PlayerState) {
        if (trace && p === ctx.state.players[side] && !trace.writes.length) {
          if ((metadata ? parent.shareDispatch : parent === root) && !parent.checkpoint) {
            const reads = trace.reads.slice();
            trace.detach();
            parent.checkpoint = {
              reads,
              state: (receiptOnly ? cloneReceiptFrame : cloneForecastFrame)(ctx.state),
            };
            trace.resume();
          }
          const facts = metadata && groundDispatch(ctx, p, side);
          if (facts) projection = { facts, reads: trace.reads.slice() };
          const gates = metadata && lockedDispatch(ctx, p, metadata);
          if (gates && staysLocked(gates, trace.raw!)) {
            lock = gates;
            return;
          }
        }
        dispatchInput(ctx, p);
      }
      try {
        let after;
        const checkpoint = parent.checkpoint;
        if (checkpoint) {
          const input = candidate(parent, word);
          if (agrees(checkpoint.reads, input.parts)) {
            after = clone(checkpoint.state);
            parent.inputs!.delete(word);
            installInput(after.players[side], input.raw);
            trace = scratch().trace.start(after.players[side]);
            // These prefix reads are required for reuse on later inputs too.
            trace.reads.push(...checkpoint.reads);
            finishDispatchFrame(
              after,
              parent.state,
              side,
              word,
              data,
              dispatch,
              receiptOnly,
              receiptOnly && Boolean(metadata),
            );
          }
        }
        if (!after) {
          const polled = parent.inputs?.get(word);
          if (polled) parent.inputs!.delete(word);
          const read: typeof applyInput = polled
            ? (p, w, freeze, data, ctx) => {
                if (p === ctx.state.players[side]) installInput(p, polled.raw);
                else applyInput(p, w, freeze, data, ctx);
              }
            : applyInput;
          after = advance(parent.state, side ? 0 : word, side ? word : 0, data, {
            cloneFrame: clone,
            applyInput: read,
            afterInputs,
            dispatchInput: dispatch,
            fighterReceiptOnly: receiptOnly,
          });
        }
        trace?.detach();
        if (receiptOnly) {
          const players: ReceiptFrame['players'] = compactReceipts ? [] : after.players;
          if (compactReceipts) players[side] = projectReceipt(after.players[side]);
          const state = { players };
          if (trace)
            parent.receipts.push({
              reads: trace.reads.slice(),
              writes: trace.writes.slice(),
              lock,
              projection,
              next: { state },
            });
          (parent.receiptWords ??= new Map()).set(word, state);
          return state;
        }
        result = node(after, parent.shareDispatch && word === 0);
        if (trace)
          parent.transitions.push({
            reads: trace.reads.slice(),
            writes: trace.writes.slice(),
            lock,
            projection,
            next: result,
          });
      } catch (error) {
        trace?.clear();
        trace = undefined;
        close();
        throw error;
      } finally {
        trace?.clear();
      }
    }
    (parent.children ??= new Map()).set(word, result);
    return result.state;
  }
  function projectAction(parent: ForecastNode, word: InputWord, kind: ProjectedInput) {
    if (closed) throw Error('Forecast session is closed');
    if (!metadata || parent.children?.has(word)) return;
    let input;
    for (const transitions of [parent.transitions, parent.receipts]) {
      for (const t of transitions) {
        if (!t.projection) continue;
        input ??= candidate(parent, word).parts;
        if (agrees(t.projection.reads, input)) {
          const id = normalReceipt(t.projection.facts, input[INPUT], kind, metadata);
          if (id !== undefined) return id;
        }
      }
    }
  }
  const root = node(state, true);
  return {
    root,
    close,
    fork(parent: ForecastNode, word: InputWord) {
      step(parent, word);
      return parent.children!.get(word)!;
    },
    waitNode(state: BattleState) {
      if (closed) throw Error('Forecast session is closed');
      return node(state, true);
    },
    receipt(parent: ForecastNode, word: InputWord) {
      return step(parent, word, true);
    },
    projectAction,
  };
}

/** A prefix tree for one fighter. The opposing fighter receives neutral input. */
/** 为一方缓存输入前缀，对方每帧使用空输入。 */
export class ForecastSession {
  readonly root: ForecastNode;
  readonly #tree: ReturnType<typeof createForecastTree>;
  readonly #side: Side;

  /** 以当前局面为根，compactReceipts 控制末帧是否只保留精简结果。 */
  constructor(
    state: BattleState,
    side: Side,
    data: BattleData,
    metadata?: ForecastMetadata,
    /** @internal Preserve full receipts for callers of the legacy macro API. */
    compactReceipts = true,
  ) {
    this.#side = side;
    this.#tree = createForecastTree(state, side, data, metadata, compactReceipts);
    this.root = this.#tree.root;
  }

  /** 从指定节点试走一帧，返回可继续分叉的节点。 */
  fork(node: ForecastNode, input: InputWord): ForecastNode {
    return this.#tree.fork(node, input);
  }

  /** 只看末帧本方是否出招或换牌，无需保留后续分支。 */
  receipt(node: ForecastNode, input: InputWord): FighterReceipt {
    const player = this.#tree.receipt(node, input).players[this.#side];
    return 'pennyActive' in player ? player : projectReceipt(player);
  }

  /** Begin a detached prefix at a full checkpoint owned by the caller. */
  /** 从调用方持有的完整等待帧另起一条输入路径。 */
  waitNode(state: BattleState): ForecastNode {
    return this.#tree.waitNode(state);
  }

  /** Try the dispatch shortcut for an unambiguous normal or high jump. */
  /** 尝试直接判定普攻或大跳，返回 undefined 时仍需实际推演。 */
  projectAction(node: ForecastNode, input: InputWord, kind: ProjectedInput): number | undefined {
    return this.#tree.projectAction(node, input, kind);
  }

  /** @internal Preserve the Phase 1 macro adapter's existing return shape. */
  /** 为旧宏接口保留原有的末帧结果结构。 @internal */
  legacyReceipt(node: ForecastNode, input: InputWord): ReceiptFrame {
    return this.#tree.receipt(node, input);
  }

  /** Return the terminal scratch lease. Retained checkpoints and receipts stay valid. */
  close(): void {
    this.#tree.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

export {
  replayStepper,
  cloneYoumuTrainingFrame,
  advanceFrame as advance,
  type AdvanceOptions,
} from '../core/advance-frame.mjs';

/** Prepare a detached fighter for a move probe. */
/** 在分离的预测状态上直接切换动作，供招式探测使用。 */
export function setForecastAction(
  state: BattleState,
  data: BattleData,
  side: Side,
  action: number,
) {
  setAction(frameContext(state, data, {}), state.players[side], action);
}
