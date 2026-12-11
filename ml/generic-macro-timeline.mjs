// 链路 4 · 通用宏的预测时间线。forecastTimeline 从实战帧分叉，按输入前缀复用模拟结果，为规划器返回可继续推进的节点或末帧动作反馈。
import { advance } from '../battle/engine.mjs';
import {
  applyForecastInput as applyInput,
  GV as dispatchInput,
  Ca as grounded,
  Ha as fighting,
  W as timeStop,
  eK as frameContext,
  rK as getPhase,
  hA as updateObjects,
  wCi as combatSuppressed,
  sZ as resolveBodyOverlap,
  SJ,
  IJ,
  xJ,
  yV as updateWeather,
  cW as updateEffects,
  kW,
  TCi,
  ZK,
  qW,
  RCi as checkRoundEnd,
  NCi as updateMatchPhase,
  LCi,
  Ip as getAnimation,
  eB as collisionLimit,
} from '../battle/game-rules.mjs';
import { resolveHits } from '../battle/resolve-hits.mjs';

// Forecasts operate on the engine's fighting-frame schema. History samples,
// actor references and cards are immutable records. Their containers are not.
function copyMemory(source, arena, key) {
  if (!arena) return source.slice();
  const buffer = arena[key];
  if (!buffer || buffer.length !== source.length) return (arena[key] = source.slice());
  buffer.set(source);
  return buffer;
}
function cloneFighter(p, arena, side) {
  const next = { ...p };
  next.mem = copyMemory(p.mem, arena, side);
  next.history = p.history.slice();
  next.deck = p.deck.slice();
  next.inputManager = { ...p.inputManager };
  next.inputData = cloneInputData(p.inputData);
  next.hand = { ...p.hand, cards: p.hand.cards.slice(), used: p.hand.used.slice() };
  next.childrenA = p.childrenA.slice();
  next.sprite = p.sprite && { ...p.sprite };
  next.afterimages = p.afterimages.slice();
  next.destroyedCards = p.destroyedCards.slice();
  return next;
}
function cloneInputData(input) {
  const next = { ...input };
  next.keyInput = { ...input.keyInput };
  next.bufferedKeyInput = { ...input.bufferedKeyInput };
  next.commandInputBuffer = input.commandInputBuffer.slice();
  return next;
}
function cloneObject(o, memory, index) {
  const next = { ...o };
  next.mem = copyMemory(o.mem, memory, index);
  next.children = o.children.slice();
  next.childrenA = o.childrenA.slice();
  next.customData = o.customData.slice();
  next.customRect = o.customRect && { ...o.customRect };
  next.sprite = o.sprite && { ...o.sprite };
  next.spriteRect = o.spriteRect && { ...o.spriteRect };
  next.spriteScroll = o.spriteScroll && { ...o.spriteScroll };
  next.tail = o.tail && { ...o.tail, points: o.tail.points.slice() };
  return next;
}
function cloneManager(m, memory) {
  const slots = m.slots.slice();
  for (const handle of m.order) {
    const index = handle & 65535;
    slots[index] = cloneObject(slots[index], memory, index);
  }
  return { ...m, slots, order: m.order.slice(), unusedIndexes: m.unusedIndexes.slice() };
}
function copyRecords(records) {
  return records.map((record) => ({ ...record }));
}
function forkForecastFrame(s, receiptOnly, arena) {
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
  const weather = receiptOnly
    ? { ...w }
    : {
        ...w,
        hailStones: copyRecords(w.hailStones),
        particles: copyRecords(w.particles),
        sky: { ...w.sky, entries: copyRecords(w.sky.entries) },
        tint: { ...w.tint, target: w.tint.target.slice(), value: w.tint.value.slice() },
      };
  return {
    ...s,
    players: s.players.map((p, i) => cloneFighter(p, arena?.fighters, i)),
    rng: { ...s.rng, mt: copyMemory(s.rng.mt, arena, 'rng') },
    objects: [],
    effects: [],
    objectManagers: s.objectManagers.map((m, i) => cloneManager(m, arena?.objects[i])),
    effectManager: {
      ...s.effectManager,
      list: receiptOnly ? s.effectManager.list.slice() : copyRecords(s.effectManager.list),
    },
    groundHeight: copyMemory(s.groundHeight, arena, 'ground'),
    wallPin: s.wallPin.slice(),
    camera: { ...s.camera },
    spellBackground: { ...s.spellBackground, slots: s.spellBackground.slots.slice() },
    weather,
  };
}
export function cloneForecastFrame(s) {
  return forkForecastFrame(s, false);
}
function cloneReceiptFrame(s) {
  return forkForecastFrame(s, true);
}
export const genericAdvanceOptions = { cloneFrame: cloneForecastFrame, applyInput };

const parts = ['inputData', 'keyInput', 'bufferedKeyInput', 'inputManager'];
const INPUT = 0,
  KEY = 1,
  BUFFER = 2,
  MANAGER = 3;
function partsOf(p) {
  return [p.inputData, p.inputData.keyInput, p.inputData.bufferedKeyInput, p.inputManager];
}

// A neutral timeline includes landings, interrupts, hits, card effects, and
// character-specific animation updates. Two inputs follow the same world
// transition if every input field read by that transition has the same value.
// Retain the *new* input history in either case (it can affect later commands).
function recordInput(p) {
  const raw = partsOf(p);
  const reads = [],
    writes = [];
  const touched = parts.map(() => new Set());
  const proxies = raw.map(
    (obj, part) =>
      new Proxy(obj, {
        get(target, key) {
          if (part === INPUT && key === 'keyInput' && target[key] === raw[KEY]) return proxies[KEY];
          if (part === INPUT && key === 'bufferedKeyInput' && target[key] === raw[BUFFER])
            return proxies[BUFFER];
          if (!touched[part].has(key)) {
            touched[part].add(key);
            reads.push([part, key, target[key]]);
          }
          return target[key];
        },
        set(target, key, value) {
          touched[part].add(key);
          writes.push([part, key, value]);
          target[key] = value;
          return true;
        },
      }),
  );
  p.inputData = proxies[INPUT];
  p.inputManager = proxies[MANAGER];
  return {
    reads,
    writes,
    raw,
    resume() {
      p.inputData = proxies[INPUT];
      p.inputManager = proxies[MANAGER];
    },
    finish() {
      p.inputData = raw[INPUT];
      p.inputManager = raw[MANAGER];
    },
  };
}

function installInput(p, raw) {
  p.inputManager = raw.inputManager;
  p.inputData = raw.inputData;
}

// This starts at the selected input dispatch in a fighting frame. Keep the remaining
// engine phases in advanceFrame order, including collisions and world timers.
function finishDispatchFrame(
  state,
  previous,
  side,
  word,
  data,
  dispatch,
  receiptOnly,
  quietReceipt,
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
  for (const p of state.players) SJ(context, p);
  for (const p of state.players) IJ(context, p);
  for (const p of state.players) xJ(context, p);
  if (receiptOnly) return state;
  updateWeather(state);
  updateEffects(state, data);
  kW(state.spellBackground, state.players);
  TCi(frameContext(state, data));
  const phase = getPhase(previous);
  ZK(state, phase.handler, phase.frameCount);
  qW(state);
  checkRoundEnd(state);
  updateMatchPhase(state, data);
  LCi(state.players, previous.players);
  state.frame++;
  return state;
}

function inputFor(p, word, data) {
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
  applyInput(next, word, 'none', data, {});
  return next;
}

function agrees(reads, input) {
  for (const [part, key, value] of reads) if (input[part][key] !== value) return false;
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
function lockedDispatch(ctx, p, metadata) {
  const id = p.actionId;
  if (id < 300 || id >= 600 || ![0, 2, 6, 7].includes(p.characterId)) return 0;
  const ring = ctx.data.actionSequences(p.characterId, id).sequences;
  const seq = ring[p.sequenceId % ring.length];
  const pose = seq.poses[p.framePoseId ?? p.poseId];
  if (!pose.cancellable && !pose.highJumpCancellable) return CLOSED;
  if (p.characterId !== 2) return 0;
  const ground = grounded(ctx, p);
  const lock = seq.actionLock;
  let gates = STORY;
  if (ground && pose.highJumpCancellable && lock >= 10) gates |= UP;
  if (p.collisionType === 0 || p.collisionType === 3) return gates;
  if (ground || p.airDashCount < (short(p, 1324) === 10 ? 3 : 2)) {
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

function staysLocked(gates, input) {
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

function overlay(state, side, word, raw, writes) {
  const input = partsOf(raw);
  for (const [part, key, value] of writes) input[part][key] = value;
  const players = state.players.slice();
  players[side] = {
    ...players[side],
    prevWord: word,
    inputData: raw.inputData,
    inputManager: raw.inputManager,
  };
  return { ...state, players };
}

const short = (p, k) => ((p.mem[k] | (p.mem[k + 1] << 8)) << 16) >> 16;
const buttons = ['a', 'b', 'c', 'd', 'changeCard', 'spellcard'];

// Guard waits use back or down-back through hitstop and stop at the first
// change of guard action. The command itself may dispatch on the recovery tick.
export function guardEscapeWaits(timeline, side, word) {
  const initial = timeline.root.state;
  const action = initial.players[side].actionId;
  const waits = [{ node: timeline.root, wall: 0 }];
  return function at(active) {
    while (waits.length <= active) {
      let { node, wall } = waits.at(-1);
      let frozen;
      do {
        const { state } = node;
        const p = state.players[side];
        if (
          state.matchState !== fighting ||
          state.currentRound !== initial.currentRound ||
          p.actionId !== action ||
          wall >= 180
        )
          return null;
        frozen = p.hitstop > 0 || short(state.players[1 - side], timeStop) > 0;
        node = timeline.child(node, word);
        wall++;
      } while (frozen);
      waits.push({ node, wall });
    }
    const wait = waits[active];
    return wait.node.state.players[side].actionId === action ? wait : null;
  };
}

function quietOpponent(q, alreadyPolled) {
  if (q.actionId > 5 || q.hp <= 0 || q.roundLost) return false;
  if (alreadyPolled) return true;
  // A neutral P2 word can still dispatch a buffered attack on this tick.
  return (
    q.characterId === 5 &&
    !q.inputData.commandCombination &&
    !q.inputData.movementCombination &&
    buttons.every((k) => !q.inputData.keyInput[k] && !q.inputData.bufferedKeyInput[k]) &&
    ['keyUpA', 'keyUpB', 'keyUpC', 'keyUpD', 'keyUpE', 'keyUpF'].every((k) => !q.inputData[k])
  );
}

function hasInteractiveObjects(state) {
  return state.objectManagers.some((manager, side) =>
    manager.order.some((handle) => {
      const obj = manager.slots[handle & 65535];
      const owner = state.players[side];
      // Dormant Youmu Myon and its visual trails have no collision. An
      // outstanding mailbox message can make the follower attack on this tick.
      return (
        obj &&
        !(
          owner.characterId === 5 &&
          obj.actionId === 899 &&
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
function finishQuietReceipt(ctx) {
  const { state } = ctx;
  if (state.objects.length || state.effects.length) return false;
  for (const manager of state.objectManagers) {
    for (const handle of manager.order) {
      const obj = manager.slots[handle & 65535],
        owner = state.players[obj.owner];
      if (
        owner.characterId !== 5 ||
        obj.actionId !== 899 ||
        obj.collisionLimit !== 0 ||
        (obj.sequenceId !== 1 && (obj.sequenceId !== 0 || short(owner, 2258)))
      )
        return false;
    }
  }
  for (const p of state.players) {
    if (p.characterId === 5 && (p.actionId === 602 || p.actionId === 605)) return false;
    if (
      p.collisionType === 0 &&
      collisionLimit(p) > 0 &&
      getAnimation(ctx, p)?.frame.attackBoxes.length
    )
      return false;
  }
  return true;
}

function projectReceipt(p) {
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
function groundDispatch(ctx, p, side) {
  const q = ctx.state.players[1 - side];
  if (
    p.characterId !== 2 ||
    (p.actionId > 5 && (p.actionId < 300 || p.actionId >= 600)) ||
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
  const ring = ctx.data.actionSequences(2, p.actionId).sequences;
  const seq = ring[p.sequenceId % ring.length],
    pose = seq.poses[p.framePoseId ?? p.poseId];
  return {
    id: p.actionId,
    direction: p.direction,
    far: Math.abs(range) > 90,
    lock: seq.actionLock,
    normal: pose.cancellable && !short(p, 2124),
    highJump: pose.highJumpCancellable && seq.actionLock >= 10,
    contact: p.actionId < 300 || (p.collisionType !== 0 && p.collisionType !== 3),
    spirit: p.spirit,
  };
}

function normalReceipt(f, raw, m, ids, metadata) {
  const { keyInput: key, bufferedKeyInput: buffer } = raw;
  if (
    key.changeCard ||
    key.spellcard ||
    buffer.spellcard ||
    raw.commandCombination ||
    raw.movementCombination
  )
    return;
  if (m >= 5 && m <= 10 && f.id >= 300 && f.highJump && key.verticalAxis < 0) {
    return key.horizontalAxis === 0 ? 208 : key.horizontalAxis * f.direction > 0 ? 209 : 210;
  }
  if (!f.normal || !f.contact || m < 28 || m > 39 || !ids || key.verticalAxis < 0 || key.d) return;
  // Only a fresh, unambiguous button edge. Button buffers and movement history
  // otherwise have priority over the requested move.
  const button = m < 34 ? 'a' : m < 37 ? 'b' : 'c';
  if (key[button] !== 1 || !buffer[button]) return;
  for (const [k, edge] of [
    ['a', 'keyUpA'],
    ['b', 'keyUpB'],
    ['c', 'keyUpC'],
  ])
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
  if (!move || f.lock > move.moveLock || f.spirit < move.minSpirit) return;
  return id;
}

export function forecastTimeline(state, side, data, metadata) {
  // Generic terminal recipes keep only their selected fighter's receipt.
  // Checkpoints and continuations own their memory, so this arena can be reused
  // even when the next terminal starts from a different wait or command prefix.
  const arena = metadata && { fighters: [], objects: [[], []], rng: null, ground: null };
  const cloneTerminal = arena ? (s) => forkForecastFrame(s, true, arena) : cloneReceiptFrame;
  function node(state, shareDispatch, transitions = []) {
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
  function candidate(parent, word) {
    const inputs = (parent.inputs ??= new Map());
    let input = inputs.get(word);
    if (!input) {
      const raw = inputFor(parent.state.players[side], word, data);
      input = { raw, parts: partsOf(raw) };
      inputs.set(word, input);
    }
    return input;
  }
  function reuse(parent, word, transitions) {
    if (!transitions?.length || parent.state.matchState !== fighting) return;
    const input = candidate(parent, word).parts;
    // 只有输入仍满足锁定条件、且先前分支实际读取的字段相符时，才复用该次状态转移。
    for (const t of transitions) {
      if (staysLocked(t.lock, input) && agrees(t.reads, input)) return t;
    }
  }
  function step(parent, word, receiptOnly = false) {
    const saved = parent.children?.get(word);
    if (saved) return saved.state;
    // Fighting-frame receipts consume only fighter fields. Once character
    // updates, object contacts and fighter timers finish, the rest of the
    // tick updates world/presentation and round flags. Keep these partial
    // transitions out of the tree of states that can advance another tick.
    receiptOnly &&= parent.state.matchState === fighting;
    if (receiptOnly) {
      const savedReceipt = parent.receiptWords?.get(word);
      if (savedReceipt) return savedReceipt;
    }
    let result;
    const t =
      reuse(parent, word, parent.transitions) ||
      (receiptOnly && reuse(parent, word, parent.receipts));
    if (t) {
      // The final recipe tick only reads action and card receipts. Only a
      // continuation needs the candidate's distinct command history.
      if (receiptOnly) return t.next.state;
      const raw = candidate(parent, word).raw;
      parent.inputs.delete(word);
      result = node(
        overlay(t.next.state, side, word, raw, t.writes),
        parent.shareDispatch && word === 0,
        t.next.transitions,
      );
    }
    if (!result) {
      const clone = receiptOnly ? cloneTerminal : cloneForecastFrame;
      let trace,
        projection,
        lock = 0;
      const afterInputs =
        parent.state.matchState === fighting
          ? (s) => {
              trace = recordInput(s.players[side]);
            }
          : undefined;
      function dispatch(ctx, p) {
        if (trace && p === ctx.state.players[side] && !trace.writes.length) {
          if (
            (metadata ? parent.shareDispatch : parent === root && side === 1) &&
            !parent.checkpoint
          ) {
            const reads = trace.reads.slice();
            trace.finish();
            parent.checkpoint = {
              reads,
              state: (receiptOnly ? cloneReceiptFrame : cloneForecastFrame)(ctx.state),
            };
            trace.resume();
          }
          const facts = metadata && groundDispatch(ctx, p, side);
          if (facts) projection = { facts, reads: trace.reads.slice() };
          const gates = metadata && lockedDispatch(ctx, p, metadata);
          if (gates && staysLocked(gates, trace.raw)) {
            lock = gates;
            return;
          }
        }
        dispatchInput(ctx, p);
      }
      let after;
      const checkpoint = parent.checkpoint;
      if (checkpoint) {
        const input = candidate(parent, word);
        if (agrees(checkpoint.reads, input.parts)) {
          after = clone(checkpoint.state);
          parent.inputs.delete(word);
          installInput(after.players[side], input.raw);
          trace = recordInput(after.players[side]);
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
            receiptOnly && metadata,
          );
        }
      }
      if (!after) {
        const polled = parent.inputs?.get(word);
        if (polled) parent.inputs.delete(word);
        const read = polled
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
      trace?.finish();
      if (receiptOnly) {
        const players = arena ? [] : after.players;
        if (arena) players[side] = projectReceipt(after.players[side]);
        result = { state: { players } };
      } else result = node(after, parent.shareDispatch && word === 0);
      if (trace) {
        const transitions = receiptOnly ? parent.receipts : parent.transitions;
        transitions.push({
          reads: trace.reads,
          writes: trace.writes,
          lock,
          projection,
          next: result,
        });
      }
    }
    // 末帧反馈只保证角色判定所需的字段，单独缓存；后续模拟从 children 中的完整节点继续。
    if (receiptOnly) (parent.receiptWords ??= new Map()).set(word, result.state);
    else (parent.children ??= new Map()).set(word, result);
    return result.state;
  }
  function terminal(parent, word, m, ids) {
    if (m < 5 || (m > 10 && m < 28) || m > 39 || parent.children?.has(word)) return;
    let input;
    for (const transitions of [parent.transitions, parent.receipts]) {
      for (const t of transitions) {
        if (!t.projection) continue;
        input ??= candidate(parent, word).parts;
        if (agrees(t.projection.reads, input)) {
          const id = normalReceipt(t.projection.facts, input[INPUT], m, ids, metadata);
          if (id !== undefined) return id;
        }
      }
    }
  }
  const root = node(state, true);
  return {
    root,
    child(parent, word) {
      step(parent, word);
      return parent.children.get(word);
    },
    waitNode(state) {
      return node(state, true);
    },
    receipt(parent, word) {
      return step(parent, word, true);
    },
    terminal,
  };
}
