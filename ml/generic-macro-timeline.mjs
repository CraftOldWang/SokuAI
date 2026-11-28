import { advance } from '../battle/engine.mjs';
import { applyForecastInput as applyInput, GV as dispatchInput, Ca as grounded, Ha as fighting, W as timeStop } from '../battle/game-rules.mjs';

// Forecasts operate on the engine's fighting-frame schema. History samples,
// actor references and cards are immutable records. Their containers are not.
function cloneFighter(p) {
  return { ...p, mem: p.mem.slice(), history: p.history.slice(), deck: p.deck.slice(),
    inputManager: { ...p.inputManager }, inputData: { ...p.inputData, keyInput: { ...p.inputData.keyInput },
      bufferedKeyInput: { ...p.inputData.bufferedKeyInput }, commandInputBuffer: p.inputData.commandInputBuffer.slice() },
    hand: { ...p.hand, cards: p.hand.cards.slice(), used: p.hand.used.slice() },
    childrenA: p.childrenA.slice(), sprite: p.sprite && { ...p.sprite },
    afterimages: p.afterimages.slice(), destroyedCards: p.destroyedCards.slice() };
}
function cloneObject(o) {
  return o && { ...o, mem: o.mem.slice(), children: o.children.slice(), childrenA: o.childrenA.slice(),
    customData: o.customData.slice(), customRect: o.customRect && { ...o.customRect },
    sprite: o.sprite && { ...o.sprite }, spriteRect: o.spriteRect && { ...o.spriteRect },
    spriteScroll: o.spriteScroll && { ...o.spriteScroll }, tail: o.tail && structuredClone(o.tail) };
}
function cloneManager(m) {
  return { ...m, slots: m.slots.map(cloneObject), order: m.order.slice(), unusedIndexes: m.unusedIndexes.slice() };
}
function copyRecords(records) {
  return records.map(record => ({ ...record }));
}
export function cloneForecastFrame(s) {
  // Legacy snapshots can carry a second object/effect list with shared refs.
  if (s.objects.length || s.effects.length || s.players.some(p => !p.history || !p.afterimages || !p.destroyedCards)) return structuredClone(s);
  const w = s.weather;
  return { ...s, players: s.players.map(cloneFighter), rng: { ...s.rng, mt: s.rng.mt.slice() },
    objects: [], effects: [], objectManagers: s.objectManagers.map(cloneManager),
    effectManager: { ...s.effectManager, list: copyRecords(s.effectManager.list) },
    groundHeight: s.groundHeight.slice(), wallPin: s.wallPin.slice(), camera: { ...s.camera },
    spellBackground: { ...s.spellBackground, slots: s.spellBackground.slots.slice() }, weather: { ...w, hailStones: copyRecords(w.hailStones),
      particles: copyRecords(w.particles), sky: { ...w.sky, entries: copyRecords(w.sky.entries) },
      tint: { ...w.tint, target: w.tint.target.slice(), value: w.tint.value.slice() } } };
}
export const genericAdvanceOptions = { cloneFrame: cloneForecastFrame, applyInput };

const parts = ['inputData', 'keyInput', 'bufferedKeyInput', 'inputManager'];
const INPUT = 0, KEY = 1, BUFFER = 2, MANAGER = 3;
function partsOf(p) {
  return [p.inputData, p.inputData.keyInput, p.inputData.bufferedKeyInput, p.inputManager];
}

// A neutral timeline includes landings, interrupts, hits, card effects, and
// character-specific animation updates. Two inputs follow the same world
// transition if every input field read by that transition has the same value.
// Retain the *new* input history in either case (it can affect later commands).
function recordInput(p) {
  const raw = partsOf(p);
  const reads = [], writes = [];
  const touched = parts.map(() => new Set());
  const proxies = raw.map((obj, part) => new Proxy(obj, {
    get(target, key) {
      if (part === INPUT && key === 'keyInput' && target[key] === raw[KEY]) return proxies[KEY];
      if (part === INPUT && key === 'bufferedKeyInput' && target[key] === raw[BUFFER]) return proxies[BUFFER];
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
  }));
  p.inputData = proxies[INPUT];
  p.inputManager = proxies[MANAGER];
  return { reads, writes, raw, finish() {
    p.inputData = raw[INPUT];
    p.inputManager = raw[MANAGER];
  } };
}

function inputFor(p, word, data) {
  const inputData = { ...p.inputData, bufferedKeyInput: { ...p.inputData.bufferedKeyInput }, commandInputBuffer: p.inputData.commandInputBuffer.slice() };
  const next = { inputData, inputManager: p.inputManager, actionId: p.actionId,
    simultaneousButtonsOff: p.simultaneousButtonsOff, direction: p.direction };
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
const CLOSED = 1, STORY = 2, UP = 4, MOTION = 8, SPECIAL = 16, CARD = 32;
const NORMAL_A = 64, NORMAL_B = 128, NORMAL_C = 256;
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
  if (lock <= limits[0] || ground && [300, 320, 321, 330].includes(id)) gates |= NORMAL_A;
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
  if (cmd >= 700 && cmd < 800 || (gates & UP) && key.verticalAxis < 0 ||
      (gates & MOTION) && (key.d || state.movementCombination) || (gates & SPECIAL) && cmd ||
      (gates & CARD) && (key.spellcard || buffer.spellcard)) return false;
  return !((gates & NORMAL_A) && (key.a === 2 || buffer.a || state.keyUpA === 1 || state.keyUpA === 2) ||
    (gates & NORMAL_B) && (key.b === 2 || buffer.b || state.keyUpB === 1 || state.keyUpB === 2) ||
    (gates & NORMAL_C) && (key.c === 2 || buffer.c || state.keyUpC === 1 || state.keyUpC === 2));
}

function overlay(state, side, word, raw, writes) {
  const input = partsOf(raw);
  for (const [part, key, value] of writes) input[part][key] = value;
  const players = state.players.slice();
  players[side] = { ...players[side], prevWord: word, inputData: raw.inputData, inputManager: raw.inputManager };
  return { ...state, players };
}

const short = (p, k) => (p.mem[k] | p.mem[k + 1] << 8) << 16 >> 16;
const buttons = ['a', 'b', 'c', 'd', 'changeCard', 'spellcard'];

function quietOpponent(q, alreadyPolled) {
  if (q.actionId > 5 || q.hp <= 0 || q.roundLost) return false;
  if (alreadyPolled) return true;
  // A neutral P2 word can still dispatch a buffered attack on this tick.
  return q.characterId === 5 && !q.inputData.commandCombination && !q.inputData.movementCombination &&
    buttons.every(k => !q.inputData.keyInput[k] && !q.inputData.bufferedKeyInput[k]) &&
    ['keyUpA','keyUpB','keyUpC','keyUpD','keyUpE','keyUpF'].every(k => !q.inputData[k]);
}

// A grounded Sakuya normal or high jump has no damaging hitbox or object on
// entry. In an empty arena with a passive opponent, nothing after dispatch can
// replace its receipt. Other situations use the exact shared world transition.
function groundDispatch(ctx, p, side) {
  const q = ctx.state.players[1-side];
  if (p.characterId !== 2 || p.actionId > 5 && (p.actionId < 300 || p.actionId >= 600) ||
      p.hitstop || short(q, timeStop) || p.hp <= 0 || p.roundLost || !grounded(ctx, p) ||
      ctx.state.objectManagers.some(manager => manager.order.length) || !quietOpponent(q, side === 1)) return;
  const range = Math.fround(q.positionX - p.positionX);
  if (p.direction * range <= 0) return;
  const ring = ctx.data.actionSequences(2, p.actionId).sequences;
  const seq = ring[p.sequenceId % ring.length], pose = seq.poses[p.framePoseId ?? p.poseId];
  return { id: p.actionId, direction: p.direction, far: Math.abs(range) > 90, lock: seq.actionLock,
    normal: pose.cancellable && !short(p, 2124), highJump: pose.highJumpCancellable && seq.actionLock >= 10,
    contact: p.actionId < 300 || p.collisionType !== 0 && p.collisionType !== 3, spirit: p.spirit };
}

function normalReceipt(f, raw, m, ids, metadata) {
  const { keyInput: key, bufferedKeyInput: buffer } = raw;
  if (key.changeCard || key.spellcard || buffer.spellcard || raw.commandCombination || raw.movementCombination) return;
  if (m >= 5 && m <= 10 && f.id >= 300 && f.highJump && key.verticalAxis < 0) {
    return key.horizontalAxis === 0 ? 208 : key.horizontalAxis * f.direction > 0 ? 209 : 210;
  }
  if (!f.normal || !f.contact || m < 28 || m > 39 || !ids || key.verticalAxis < 0 || key.d) return;
  // Only a fresh, unambiguous button edge. Button buffers and movement history
  // otherwise have priority over the requested move.
  const button = m < 34 ? 'a' : m < 37 ? 'b' : 'c';
  if (key[button] !== 1 || !buffer[button]) return;
  for (const [k, edge] of [['a','keyUpA'],['b','keyUpB'],['c','keyUpC']])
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
  function node(state, transitions = []) {
    return { state, transitions, children: null };
  }
  function child(parent, word) {
    const saved = parent.children?.get(word);
    if (saved) return saved;
    let result;
    if (parent.transitions.length && parent.state.matchState === fighting) {
      const raw = inputFor(parent.state.players[side], word, data);
      const input = partsOf(raw);
      for (const t of parent.transitions) {
        if (staysLocked(t.lock, input) && agrees(t.reads, input)) {
          result = node(overlay(t.next.state, side, word, raw, t.writes), t.next.transitions);
          break;
        }
      }
    }
    if (!result) {
      let trace, projection, lock = 0;
      const afterInputs = parent.state.matchState === fighting ? s => { trace = recordInput(s.players[side]); } : undefined;
      function dispatch(ctx, p) {
        if (trace && p === ctx.state.players[side] && !trace.writes.length) {
          const facts = groundDispatch(ctx, p, side);
          if (facts) projection = { facts, reads: trace.reads.slice() };
          const candidate = lockedDispatch(ctx, p, metadata);
          if (candidate && staysLocked(candidate, trace.raw)) {
            lock = candidate;
            return;
          }
        }
        dispatchInput(ctx, p);
      }
      const after = advance(parent.state, side ? 0 : word, side ? word : 0, data, {
        cloneFrame: cloneForecastFrame, applyInput, afterInputs, dispatchInput: dispatch,
      });
      trace?.finish();
      result = node(after);
      if (trace) parent.transitions.push({ reads: trace.reads, writes: trace.writes, lock, projection, next: result });
    }
    (parent.children ??= new Map()).set(word, result);
    return result;
  }
  function terminal(parent, word, m, ids) {
    if (m < 5 || m > 10 && m < 28 || m > 39 || parent.children?.has(word)) return;
    let input;
    for (const t of parent.transitions) {
      if (!t.projection) continue;
      input ??= partsOf(inputFor(parent.state.players[side], word, data));
      if (agrees(t.projection.reads, input))
        return normalReceipt(t.projection.facts, input[INPUT], m, ids, metadata);
    }
  }
  return { root: node(state), child, terminal };
}
