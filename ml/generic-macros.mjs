// 链路 4 · 通用角色宏。用角色动作表和引擎预测验证候选按键；同一份计划供合法掩码、逐帧执行与回放标注使用。
import { tapeFor, inverse } from './macro-replay-labeler.mjs';
import { advance, copy, startMatch } from '../battle/engine.mjs';
import {
  forecastTimeline,
  cloneForecastFrame,
  genericAdvanceOptions,
  guardEscapeWaits,
} from './generic-macro-timeline.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import {
  GENERIC_MACRO_V3_SCHEMA,
  MACRO_V4_CARD_DIM,
  writeMacroV4CardFeatures,
} from './features.mjs';
import {
  Ca as grounded,
  Eb as context,
  Ha as fighting,
  sa as setAction,
  W as stop,
  ba as weather,
  kb as skillSlots,
} from '../battle/game-rules.mjs';
import {
  MACRO_NAMES,
  DELAY_BUCKETS,
  MACRO_COUNT,
  MACRO_OUTCOME,
  MACRO_EXTRA_DIM,
  DEFAULT_HOLD_CADENCE,
} from './macro-vocabulary.mjs';

export { MACRO_NAMES, DELAY_BUCKETS, MACRO_COUNT, MACRO_EXTRA_DIM, DEFAULT_HOLD_CADENCE };
const normalWords = [16, 20, 18, 26, 24, 17, 32, 34, 40, 64, 66, 72];
const motion = [
  [2, 10, 8],
  [8, 2, 10],
  [2, 6, 4],
  [2, 0, 2],
];
const fly = [6, 2, 10, 4, 8, 5, 1, 9];
const jump = [1, 9, 5];
const border = [2, 6, 8, 4];
const guard = (id) => id >= 150 && id <= 166;
const borderGuard = (id) => id >= 150 && id <= 158;
const downed = (id) => id === 97 || id === 98;
const world = (w, face) => (face > 0 ? w : (w & ~12) | ((w & 4) << 1) | ((w & 8) >> 1));
const short = (p, k) => ((p.mem[k] | (p.mem[k + 1] << 8)) << 16) >> 16;
const entered = (old, p) =>
  old.actionId !== p.actionId ||
  (p.currentFrame === 0 &&
    p.poseFrame === 0 &&
    (old.currentFrame > 0 || old.sequenceId !== p.sequenceId));
const inRange = (x, low, high) => x >= low && x <= high;
const cache = new WeakMap();
const HOLD = Object.freeze({ hold: true });
const IMMEDIATE = [0];
const isSkillCard = (id) => inRange(id, 100, 199);
function character(p, charId) {
  if (charId !== undefined && p.characterId !== charId)
    throw Error('Generic macro character mismatch');
  return p.characterId;
}
function charge(p) {
  if (!p.mem[2036] || !inRange(p.actionId, 300, 599)) return 0;
  const held =
    p.prevWord & (p.actionId < 400 ? 16 : p.actionId < 410 ? 32 : p.actionId < 500 ? 64 : 96);
  return held && !(held & (held - 1)) ? held : 0;
}
function variant(p, slot, stride) {
  for (const v of [2, 1]) if (inRange(p.mem[1700 + stride * v + slot], 1, 127)) return v;
  return 0;
}

export function extractGenericMacroExtraFeatures(
  state,
  side,
  { data, charId, macroSchema } = {},
  out = new Float32Array(
    MACRO_EXTRA_DIM + (macroSchema === GENERIC_MACRO_V3_SCHEMA ? MACRO_V4_CARD_DIM : 0),
  ),
) {
  const p = state.players[side],
    id = character(p, charId);
  out[11] = out[12] = 0;
  const stride = skillSlots(id);
  for (let slot = 0; slot < 4; slot++) {
    const v = variant(p, slot, stride);
    out[slot] = v / 2;
    out[slot + 4] = Math.min(4, p.mem[1700 + stride * v + slot]) / 4;
  }
  out[8] = Math.max(0, (short(p, weather) === 10 ? 3 : 2) - p.airDashCount) / 3;
  out[9] = p.actionId === 214 ? Math.min(7, p.sequenceId + 1) / 7 : 0;
  out[10] = Number(Boolean(charge(p)));
  if (p.actionId >= 300) {
    const seq = data.actionSequences(id, p.actionId).sequences;
    const poses = seq?.[p.sequenceId % seq.length]?.poses;
    for (const [i, key] of ['cancellable', 'highJumpCancellable'].entries()) {
      if (!poses?.[p.poseId]?.[key]) continue;
      let age = p.poseFrame + 1;
      for (let j = p.poseId - 1; j >= 0 && poses[j][key]; j--) age += poses[j].duration;
      out[11 + i] = Math.min(age, 60) / 60;
    }
  }
  const freeze = Math.max(0, short(state.players[1 - side], stop));
  out[13] = Math.min(1, (freeze + p.hitstop - Number(Boolean(freeze && p.hitstop))) / 60);
  out[14] = Math.min(1, p.inputData.bufferTimer / 10);
  out[15] = downed(p.actionId) ? short(p, 2000) / 2 : 0;
  if (macroSchema === GENERIC_MACRO_V3_SCHEMA)
    writeMacroV4CardFeatures(out, MACRO_EXTRA_DIM, state, side);
  return out;
}
export { extractGenericMacroExtraFeatures as extractMacroExtraFeatures };

function attackWords(m, p, dashTicks = 1) {
  if (m < 40) return [normalWords[m - 28]];
  if (m < 43) {
    const word = 8 | (16 << (m - 40));
    return p.actionId === 200 ? [word] : [136, ...Array(dashTicks - 1).fill(8), word];
  }
  const [x, y, z] = motion[(m - 43) >> 1];
  return [x, y, z | ((m - 43) % 2 ? 64 : 32)];
}
function wordVariants(base) {
  const variants = [];
  for (const facing of [-1, 1]) {
    const words = base.map((w) => world(w, facing));
    variants.push(words, words.length === 1 ? [0, ...words] : words);
  }
  return variants;
}
function step(state, side, word, data) {
  return advance(state, side ? 0 : word, side ? word : 0, data, {});
}

// Record the dispatched action, including aliases, with clean input history. Skill
// levels are copied from the live fighter so alternate cards get their own map.
function profile(data, p) {
  let chars = cache.get(data);
  if (!chars) cache.set(data, (chars = new Map()));
  const id = p.characterId;
  let char = chars.get(id);
  if (!char) {
    char = { seed: startMatch(data, id, 7, 14, id), profiles: new Map() };
    chars.set(id, char);
  }
  // Steady-state calls reuse the last skill vector without constructing a key.
  if (char.last) {
    let same = true;
    for (let i = 0; i < 16 && same; i++)
      same = p.mem[1700 + i] === char.last.levels[i] && p.mem[1732 + i] === char.last.learned[i];
    if (same) return char.last.result;
  }
  const levels = p.mem.subarray(1700, 1716),
    learned = p.mem.subarray(1732, 1748);
  const key = levels.join(',') + '/' + learned.join(',');
  if (char.profiles.has(key)) {
    char.last = char.profiles.get(key);
    return char.last.result;
  }
  const result = { ground: new Map(), air: new Map(), moves: new Map() };
  for (const [stance, distance] of [
    ['ground', 50],
    ['ground', 340],
    ['air', 180],
  ]) {
    const seed = copy(char.seed),
      player = seed.players[0];
    player.mem.set(levels, 1700);
    player.mem.set(learned, 1732);
    player.positionX = 300;
    seed.players[1].positionX = 300 + distance;
    if (stance === 'air') {
      player.positionY = 190;
      setAction(context(seed, data, {}), player, 9);
    }
    const seen = new Set();
    for (let m = 28; m <= 50; m++) {
      if ((stance === 'ground' && m === 33) || inRange(m, 40, 42)) continue;
      let branch = seed;
      for (const word of attackWords(m, player)) branch = step(branch, 0, word, data);
      const receipt = branch.players[0].actionId;
      if (
        !inRange(receipt, m < 40 ? 300 : 500, m < 40 ? 499 : 599) ||
        seen.has(receipt) ||
        data.actionSequences(id, receipt).kind !== 'ok'
      )
        continue;
      seen.add(receipt);
      result.moves.set(receipt, {
        moveLock: data.actionSequences(id, receipt).sequences[0].moveLock,
        minSpirit: m >= 34 ? 200 : 0,
      });
      const table = result[stance];
      if (!table.has(m)) table.set(m, new Set());
      table.get(m).add(receipt);
    }
  }
  // Some dashes have a startup before accepting an attack. Discard receipts
  // already produced by a standing, crouching or airborne normal.
  if (!char.dash) {
    char.dash = new Map();
    const normals = new Set(
      [result.ground, result.air].flatMap((table) =>
        [...table].filter(([m]) => m < 40).flatMap(([, ids]) => [...ids]),
      ),
    );
    let dash = step(char.seed, 0, 136, data);
    for (
      let tick = 1;
      tick <= 24 && dash.players[0].actionId === 200 && char.dash.size < 3;
      tick++
    ) {
      for (let m = 40; m <= 42; m++) {
        if (char.dash.has(m)) continue;
        const next = step(dash, 0, 8 | (16 << (m - 40)), data).players[0].actionId;
        if (
          inRange(next, 300, 499) &&
          !normals.has(next) &&
          data.actionSequences(id, next).kind === 'ok'
        ) {
          char.dash.set(m, { id: next, tick });
          normals.add(next);
        }
      }
      dash = step(dash, 0, 8, data);
    }
  }
  for (const [m, dash] of char.dash) result.ground.set(m, new Set([dash.id]));
  result.attacks = [];
  result.normalLocks = {};
  for (let m = 28; m <= 50; m++) {
    const dash = char.dash.get(m);
    const words = wordVariants(attackWords(m, char.seed.players[0], dash?.tick));
    result.attacks[m] = { words, dashing: dash ? wordVariants([8 | (16 << (m - 40))]) : words };
    if (dash)
      result.moves.set(dash.id, {
        moveLock: data.actionSequences(id, dash.id).sequences[0].moveLock,
      });
  }
  for (const stance of ['ground', 'air']) {
    const limits = [-Infinity, -Infinity, -Infinity];
    for (const [macro, ids] of result[stance]) {
      if (macro >= 40) continue;
      const button = macro < 34 ? 0 : macro < 37 ? 1 : 2;
      for (const id of ids)
        limits[button] = Math.max(limits[button], result.moves.get(id).moveLock);
    }
    result.normalLocks[stance] = limits;
  }
  result.cards = new Set([...data.cardTable('common').keys(), ...data.cardTable(id).keys()]);
  char.last = { levels: levels.slice(), learned: learned.slice(), result };
  char.profiles.set(key, char.last);
  return result;
}
export function genericMoveTable(state, side, { data, charId }) {
  const p = state.players[side];
  character(p, charId);
  const tables = profile(data, p);
  return Object.fromEntries(
    ['ground', 'air'].map((stance) => [
      stance,
      Object.fromEntries(Array.from(tables[stance], ([m, ids]) => [MACRO_NAMES[m], [...ids]])),
    ]),
  );
}

function ownDirection(p, q) {
  return Math.sign(q.positionX - p.positionX) || p.direction;
}
function holdWord(m, p, q) {
  if (m === 1) return world(8, ownDirection(p, q));
  if (m === 2 || m === 4) return world(4, ownDirection(p, q)) | (m === 4 ? 2 : 0);
  if (m === 3) return 2;
  if (m === 11) return world(8, p.direction);
  if (inRange(m, 13, 20)) return world(128 | fly[m - 13], p.direction);
  return m === 53 ? charge(p) : 0;
}
function isHold(m, p, ground) {
  const free = p.actionId <= 5 || p.actionId === 9;
  if (m === 0) return true;
  if (m === 1 || m === 3) return !!(ground && free);
  if (m === 2 || m === 4)
    return free || guard(p.actionId) || inRange(p.actionId, 6, 9) || inRange(p.actionId, 180, 299);
  if (m === 11) return p.actionId === 200;
  if (inRange(m, 13, 20)) return p.actionId === 214 && p.sequenceId < 5 && p.spirit > 0;
  return m === 53 && !!charge(p);
}
function recipe(m, p, ground) {
  if (inRange(m, 5, 10)) return [jump[(m - 5) % 3] | (m >= 8 ? 128 : 0)];
  if (m === 11 || m === 12) {
    const dir = m === 11 ? 8 : 4;
    return ground ? [128 | dir] : [0, dir, 0, dir];
  }
  if (inRange(m, 13, 20)) return ground ? null : [128 | fly[m - 13]];
  if (inRange(m, 25, 27)) {
    if ((ground && !downed(p.actionId)) || (!ground && (!inRange(p.actionId, 50, 149) || m === 27)))
      return null;
    const button = !(p.prevWord & 16) ? 16 : !(p.prevWord & 32) ? 32 : 128;
    return [m === 27 ? 0 : (m === 25 ? 8 : 4) | button];
  }
  if (m === 52) return p.hand.cards.length > 1 ? [256] : null;
  return null;
}

function borderWords(m, p, guardWord) {
  const direction = world(border[m - 21], p.direction);
  const press = 128 | direction;
  // The first D edge may already be in the replay's command history.
  return [[press], p.prevWord & 128 ? [guardWord, press] : [128 | guardWord, guardWord, press]];
}

function cardWords(m, p) {
  const word = 512 | (m === 54 ? p.prevWord & 14 || 2 : 0);
  // The engine accepts the second held tick and the short-lived button buffer.
  return p.inputData.keyInput.spellcard || p.inputData.bufferedKeyInput.spellcard
    ? [[word], [word & 15, word]]
    : [[word]];
}

export function cardEvent(old, p) {
  const card = old.hand.cards[0]?.id,
    id = p.actionId;
  if (card === undefined) return null;
  if (card === 12 && (p.pennyActive ?? p.mem[2108]) && !old.mem[2108]) return 'penny';
  const consumed = p.hand.used[old.hand.used.length] === card;
  if (id === 690) return old.actionId !== 690 && isSkillCard(card) && consumed ? 'upgrade' : null;
  // Neutral skill use installs the skill and performs its move in the 500 range.
  if (isSkillCard(card))
    return consumed && inRange(id, 500, 599) && entered(old, p) ? 'card' : null;
  // Some spells pay their cost during startup, after the cast was labeled.
  if (inRange(id, 600, 699)) return id !== old.actionId ? 'card' : null;
  return consumed ? 'card' : null;
}

function receipt(m, old, p, ids) {
  const id = p.actionId;
  if (m === 52)
    return p.inputData.keyInput.changeCard === 4 && old.inputData.keyInput.changeCard !== 4;
  if (m === 51 || m === 54) {
    const event = cardEvent(old, p);
    return m === 54 ? event === 'upgrade' : event === 'card' || event === 'penny';
  }
  if (!entered(old, p)) return false;
  if (inRange(m, 28, 50)) return ids?.has(id) || (m === 28 && inRange(id, 320, 329));
  if (inRange(m, 5, 7)) return id === m + 1;
  if (inRange(m, 8, 10)) return id === m + 200 || (m < 10 && id === m + 203);
  if (m === 11 || m === 12) return id === m + 189 || id === m + 191;
  if (inRange(m, 13, 20)) return id === 214;
  if (inRange(m, 21, 24))
    return (
      borderGuard(old.actionId) &&
      (id === [220, 222, 223, 224][m - 21] || (m === 23 && id === 226) || (m === 24 && id === 225))
    );
  return inRange(m, 25, 27) && (id === 197 + m - 25 || (m < 27 && id === 180 + m - 25));
}

const plansCache = new WeakMap();
function framePlans(state, data) {
  let cached = plansCache.get(state);
  if (cached?.frame !== state.frame || cached.data !== data) {
    cached = { frame: state.frame, data, sides: [], accepted: [], lockedCycles: [] };
    plansCache.set(state, cached);
  }
  return cached;
}

function lockedAttack(p) {
  return (
    inRange(p.actionId, 300, 599) &&
    !(p.poseCancellable || p.poseHighJumpCancellable || p.poseFrame + 2 >= p.poseDuration)
  );
}

function cardOnlyDecision(state, side, p) {
  return !p.hitstop && short(state.players[1 - side], stop) <= 0 && p.currentFrame % 16 === 0;
}

function lockedCycle(state, side, data) {
  const cycles = framePlans(state, data).lockedCycles;
  if (cycles[side] !== undefined) return cycles[side];
  const p = state.players[side];
  if (p.hand.cards.length <= 1) return (cycles[side] = null);
  const held = Boolean(p.prevWord & 256);
  const before = held ? advance(state, 0, 0, data, genericAdvanceOptions) : state;
  const after = advance(before, side ? 0 : 256, side ? 256 : 0, data, genericAdvanceOptions);
  return (cycles[side] = receipt(52, before.players[side], after.players[side])
    ? {
        words: held ? [0, 256] : [256],
        wait: 0,
        elapsed: held ? 2 : 1,
        expected: after.players[side].actionId,
      }
    : null);
}

// A locked attack offers only WAIT, charge and cycle. On a cycle sampling
// tick an exact release/press forecast takes at most two steps.
export function isKnownForcedTick(state, side, charId, data) {
  const p = state.players[side];
  character(p, charId);
  return (
    state.matchState !== fighting ||
    p.hp <= 0 ||
    (lockedAttack(p) &&
      !charge(p) &&
      (p.hand.cards.length <= 1 ||
        !cardOnlyDecision(state, side, p) ||
        (data !== undefined && !lockedCycle(state, side, data))))
  );
}

const holdPlan = Object.freeze({ bits: 1, row: Object.freeze([HOLD]), cancel: false });
const decisionProbes = [28, 34, 37, 5, 11, 17, 2, 29, 30, 8, 12];
const remainingDecisionProbes = Array.from({ length: MACRO_COUNT - 1 }, (_, i) => i + 1).filter(
  (m) => m !== 52 && !decisionProbes.includes(m),
);

// All recipe checks in a session share wait states and command prefixes.
// The frame cache keeps only complete plans, leaving the forecast tree local.
export function createLazyPlanSession(state, side, { data, charId }) {
  const p = state.players[side],
    q = state.players[1 - side];
  character(p, charId);
  const unavailable = state.matchState !== fighting || p.hp <= 0;
  const locked = lockedAttack(p);
  const cancel = inRange(p.actionId, 300, 599);
  const ground = !unavailable && !locked && grounded({ state, data }, p);
  const blocking = guard(p.actionId);
  const lowGuard = p.prevWord & 2 || inRange(p.actionId, 154, 157) || p.actionId >= 163;
  const guardWord = blocking ? holdWord(lowGuard ? 4 : 2, p, q) : 0;
  const projectsNormals = p.characterId === 2;
  const checked = [];
  const missedImmediate = [];
  let metadata, table, timeline, waits, guardWait;
  let reachedEnd = false;
  // 延迟桶按有效帧推进；计划另存实际等待帧数 wall，供执行器逐帧重放。
  function delayed(bucket) {
    while (waits.length <= bucket) {
      if (reachedEnd) return null;
      const { node, wall: startWall } = waits.at(-1);
      const target = DELAY_BUCKETS[waits.length];
      let active = DELAY_BUCKETS[waits.length - 1],
        wall = startWall;
      let branch = node.state,
        child,
        tick;
      while (active < target) {
        if (
          branch.matchState !== fighting ||
          branch.currentRound !== state.currentRound ||
          branch.players[side].actionId !== p.actionId ||
          wall >= 180
        ) {
          reachedEnd = true;
          return null;
        }
        const frozen =
          branch.players[side].hitstop > 0 || short(branch.players[1 - side], stop) > 0;
        if (!frozen) active++;
        if (!child) {
          child = timeline.child(node, 0);
          branch = child.state;
        } else {
          // Only the first neutral step shares a command prefix at this
          // bucket. The remaining ticks can advance one owned frame in place.
          if (!tick) {
            branch = cloneForecastFrame(branch);
            tick = replayStepper(branch, data, undefined, genericAdvanceOptions);
          }
          tick(0, 0);
        }
        wall++;
      }
      waits.push({ node: tick ? timeline.waitNode(branch) : child, wall });
    }
    return waits[bucket];
  }
  function forecastRecipe(m, words, node, ids, wake, escape) {
    for (let i = 0; i + 1 < words.length; i++) {
      node = timeline.child(node, words[i]);
      if (escape && !borderGuard(node.state.players[side].actionId)) return null;
    }
    let old = node.state.players[side];
    const word = words.at(-1);
    const expected = projectsNormals ? timeline.terminal(node, word, m, ids) : undefined;
    const after =
      expected === undefined
        ? wake || m === 52
          ? timeline.child(node, word).state
          : timeline.receipt(node, word)
        : null;
    let now = after
        ? after.players[side]
        : { actionId: expected, currentFrame: 0, poseFrame: 0, sequenceId: 0 },
      elapsed = words.length;
    if (wake && downed(now.actionId)) {
      const branch = cloneForecastFrame(after),
        tick = replayStepper(branch, data);
      while (downed(branch.players[side].actionId) && elapsed < 150) {
        old = { actionId: branch.players[side].actionId };
        tick(side ? 0 : word, side ? word : 0);
        elapsed++;
      }
      now = branch.players[side];
    }
    return receipt(m, old, now, ids) ? { words, elapsed, expected: now.actionId, ids } : null;
  }
  function scan(m, first, plan, immediate = false) {
    if (m === 0) return holdPlan;
    if (unavailable) return null;
    if (locked) {
      if (m === 53 && charge(p)) return holdPlan;
      const cycle = m === 52 && lockedCycle(state, side, data);
      return cycle ? { bits: 1, row: [cycle], cancel: false } : null;
    }
    if (isHold(m, p, ground)) return holdPlan;
    if (m <= 4 || m === 53 || (m >= 5 && m <= 10 && !ground)) return null;
    const attack = inRange(m, 28, 50);
    const escape = inRange(m, 21, 24);
    const highJump = inRange(m, 8, 10);
    const guardJump = blocking && highJump;
    const guardEscape = guardJump || escape;
    const card = m === 51 || m === 54;
    const top = p.hand.cards[0]?.id;
    if (
      (escape && !borderGuard(p.actionId)) ||
      (card && (top === undefined || (m === 54 && !isSkillCard(top))))
    )
      return null;
    const base = attack || escape || card ? null : recipe(m, p, ground);
    if (!attack && !escape && !card && !base) return null;
    if (!metadata) {
      metadata = profile(data, p);
      table = metadata[ground ? 'ground' : 'air'];
    }
    const ids = table.get(m);
    if ((attack && !ids) || (card && !metadata.cards.has(top))) return null;
    const facing = inRange(m, 25, 26) && !ground ? ownDirection(p, q) : p.direction;
    let words;
    if (attack) {
      const spec = metadata.attacks[m];
      const variants = p.actionId === 200 ? spec.dashing : spec.words;
      const index = facing > 0 ? 2 : 0;
      const release =
        variants[index].length === 1 && Boolean(variants[index][0] & p.prevWord & 1008);
      words = variants[index + Number(release)];
    } else if (base && !highJump) {
      words = base.map((w) => world(w, facing));
      if (words.length === 1 && words[0] & p.prevWord & 1008 && !inRange(m, 25, 27))
        words = [0, ...words];
    }
    const wake = ground && inRange(m, 25, 27);
    const delayedCancel = guardEscape || (cancel && m !== 52);
    const offsets = delayedCancel && !immediate ? DELAY_BUCKETS : IMMEDIATE;
    if (!timeline) {
      timeline = forecastTimeline(state, side, data, metadata);
      waits = [{ node: timeline.root, wall: 0 }];
    }
    if (guardEscape) guardWait ??= guardEscapeWaits(timeline, side, guardWord);
    for (let b = plan?.row.length ?? Number(Boolean(missedImmediate[m])); b < offsets.length; b++) {
      const offset = offsets[b];
      // Blockstun can end between buckets. Search the guard-jump window for
      // its first executable frame while keeping the emitted guard intact.
      const end = guardJump && !immediate ? (offsets[b + 1] ?? offset + 1) : offset + 1;
      let candidate;
      for (let tick = offset; tick < end && !candidate; tick++) {
        const wait = guardEscape ? guardWait(tick) : delayed(b);
        const old = wait?.node.state.players[side];
        if (!old || old.actionId !== p.actionId) break;
        const variants = escape
          ? borderWords(m, old, guardWord)
          : highJump
            ? [[world(base[0], old.direction)]]
            : card
              ? cardWords(m, old)
              : [words];
        for (const input of variants) {
          const result = forecastRecipe(m, input, wait.node, ids, wake, escape);
          if (!result) continue;
          candidate = { ...result, wait: wait.wall, elapsed: result.elapsed + wait.wall };
          if (guardEscape && wait.wall) candidate.waitWord = guardWord;
          break;
        }
      }
      if (!candidate) continue;
      plan ??= { bits: 0, row: [], cancel: delayedCancel };
      plan.bits |= 1 << b;
      plan.row[b] = candidate;
      if (first) break;
    }
    return plan ?? null;
  }

  // 只需判断能否决策时，找到首个合法方案即可。选中宏后 completeMacro 再补齐可用延迟。
  function planSingleMacro(m) {
    if (checked[m] === undefined) checked[m] = scan(m, true);
    return checked[m] !== null;
  }

  function canStartNow(m) {
    if (checked[m] !== undefined) return checked[m] !== null;
    if (missedImmediate[m]) return false;
    const plan = scan(m, true, undefined, true);
    if (plan || !(cancel || (blocking && (inRange(m, 8, 10) || inRange(m, 21, 24)))))
      checked[m] = plan;
    else missedImmediate[m] = true;
    return plan !== null;
  }

  function hasDecision(selected = 0) {
    if (selected !== 0 && (selected !== 52 || cardOnlyDecision(state, side, p))) return true;
    if (unavailable) return false;
    if (locked) return !!charge(p) || (cardOnlyDecision(state, side, p) && planSingleMacro(52));
    // A legal hold proves a decision without advancing the forecast.
    if (isHold(2, p, ground) || isHold(11, p, ground) || isHold(13, p, ground) || charge(p))
      return true;
    // An immediate receipt on a second recipe can avoid forecasting every
    // delay on the first recipe just to establish that this is a boundary.
    return (
      decisionProbes.some(canStartNow) ||
      (cancel && decisionProbes.some(planSingleMacro)) ||
      remainingDecisionProbes.some(planSingleMacro) ||
      (cardOnlyDecision(state, side, p) && planSingleMacro(52))
    );
  }

  return {
    planSingleMacro,
    hasDecision,
    completeMacro(m) {
      const first = checked[m];
      const plan = first && !first.cancel ? first : scan(m, false, first);
      if (!plan) throw RangeError('Illegal generic macro ' + MACRO_NAMES[m]);
      framePlans(state, data).accepted[side] = { m, row: plan.row };
      return plan;
    },
    allPlans() {
      const plans = {
        rows: new Array(MACRO_COUNT),
        bits: new Uint8Array(MACRO_COUNT),
        count: 0,
        cancel: false,
      };
      for (let m = 0; m < MACRO_COUNT; m++) {
        const plan = scan(m, false);
        if (!plan) continue;
        plans.rows[m] = plan.row;
        plans.bits[m] = plan.bits;
        plans.count++;
        plans.cancel ||= plan.cancel;
      }
      return plans;
    },
  };
}

export function plansFor(state, side, options) {
  character(state.players[side], options.charId);
  const { sides } = framePlans(state, options.data);
  return (sides[side] ??= createLazyPlanSession(state, side, options).allPlans());
}
export function extractMacroMasks(state, side, options) {
  const plans = plansFor(state, side, options);
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT),
    delayMask = options.delayMask ?? new Uint8Array(MACRO_COUNT);
  macroMask.fill(0);
  delayMask.fill(0);
  for (let m = 0; m < MACRO_COUNT; m++) {
    if (!plans.bits[m]) continue;
    macroMask[m] = 1;
    delayMask[m] = plans.bits[m];
  }
  return { macroMask, delayMask, legalMacroCount: plans.count, isCancelContext: plans.cancel };
}

// A skill card can issue its move immediately or install via the directional
// card input. Read both receipts from the same plans used by the executor.
export function resolveGenericTopCard(state, side, options) {
  const p = state.players[side],
    charId = character(p, options.charId),
    card = p.hand.cards[0];
  if (!card) return null;
  const plans = plansFor(state, side, options);
  const skill = isSkillCard(card.id);
  const stride = skillSlots(charId);
  return {
    id: card.id,
    cost: card.cost,
    kind: skill ? 'skill' : card.id < 100 ? 'system' : 'spell',
    slot: skill ? (card.id - 100) % stride : null,
    variant: skill ? Math.floor((card.id - 100) / stride) : null,
    activate: plans.rows[51]?.[0]?.expected ?? null,
    upgrade: plans.rows[54]?.[0]?.expected ?? null,
  };
}

export function createMacroExecutor(options) {
  const { side, holdCadence = DEFAULT_HOLD_CADENCE } = options;
  if (![0, 1].includes(side) || !Number.isInteger(holdCadence) || holdCadence < 1)
    throw RangeError('Invalid macro executor options');
  let active,
    previous,
    elapsed = 0,
    last = { active: false, committed: false, interrupted: false, elapsedFrames: 0 };
  function observe(state) {
    if (!active || !previous || state === previous) return;
    const old = previous.players[side],
      p = state.players[side],
      { m, plan } = active;
    elapsed++;
    let reason = null,
      done = false;
    if (previous.currentRound !== state.currentRound) reason = 'round-change';
    else if (plan.hold)
      done = elapsed >= holdCadence || entered(old, p) || old.poseCancellable !== p.poseCancellable;
    // 到预计完成帧，再从实战前后状态核对动作或换牌是否生效；据此记录完成或 command-rejected。
    else if (elapsed >= plan.elapsed) {
      done = receipt(m, old, p, plan.ids) && (m === 52 || p.actionId === plan.expected);
      if (!done) reason = 'command-rejected';
    } else if (
      entered(old, p) &&
      ((inRange(p.actionId, 50, 166) && !downed(p.actionId)) || p.direction !== old.direction)
    )
      reason = 'interrupted';
    if (done || reason) {
      last = {
        active: false,
        macroId: m,
        delayBucket: active.delay,
        elapsedFrames: elapsed,
        committed: done,
        interrupted: !!reason,
        interruptReason: reason,
      };
      active = null;
    }
    previous = null;
  }
  return {
    startMacro(state, m, delay = 0) {
      observe(state);
      character(state.players[side], options.charId);
      const accepted = framePlans(state, options.data).accepted[side];
      const row = accepted?.m === m ? accepted.row : plansFor(state, side, options).rows[m];
      const plan = row?.[DELAY_BUCKETS.indexOf(delay)];
      if (active || !plan)
        throw RangeError('Illegal generic macro ' + MACRO_NAMES[m] + ' at ' + delay);
      active = { plan, m, delay };
      elapsed = 0;
      previous = null;
    },
    needsDecision(state) {
      observe(state);
      return !active && state.matchState === fighting;
    },
    nextWord(state) {
      observe(state);
      if (!active) return 0;
      previous = state;
      const { plan, m } = active;
      if (plan.hold) return holdWord(m, state.players[side], state.players[1 - side]);
      return elapsed < plan.wait
        ? (plan.waitWord ?? 0)
        : plan.words[Math.min(elapsed - plan.wait, plan.words.length - 1)];
    },
    status() {
      return active
        ? {
            active: true,
            macroId: active.m,
            delayBucket: active.delay,
            elapsedFrames: elapsed,
            committed: false,
          }
        : last;
    },
    lastOutcome() {
      return last;
    },
    outcomeCode() {
      if (active) return MACRO_OUTCOME.pending;
      if (last.interruptReason === 'round-change') return MACRO_OUTCOME.interrupted;
      return last.committed ? MACRO_OUTCOME.completed : MACRO_OUTCOME.invalid;
    },
  };
}

export function labelGenericEvent(old, p, { data, charId }) {
  character(old, charId);
  const id = p.actionId;
  if (receipt(52, old, p) && old.hand.cards.length > 1) return { macro: 52, id, kind: 'cycle' };
  const kind = cardEvent(old, p);
  if (kind) return { macro: kind === 'upgrade' ? 54 : 51, id, kind };
  if (!entered(old, p)) return null;
  if (inRange(id, 300, 599)) {
    const tables = profile(data, old);
    const table = tables[old.positionY > 0 ? 'air' : 'ground'];
    for (const [m, ids] of table) if (ids.has(id)) return { macro: m, id, kind: 'entry' };
    return { macro: inRange(id, 320, 329) ? 28 : null, id, kind: 'entry' };
  }
  if (id === 214) {
    const dir = world(p.prevWord & 15, p.direction),
      i = fly.indexOf(dir);
    return { macro: i < 0 ? null : 13 + i, id, kind: 'entry' };
  }
  for (let m = 5; m <= 27; m++) if (receipt(m, old, p)) return { macro: m, id, kind: 'entry' };
  return null;
}

export function hasMacroDecision(state, side, masks) {
  if (masks.legalMacroCount <= 1) return false;
  const p = state.players[side];
  return masks.legalMacroCount !== 2 || !masks.macroMask[52] || cardOnlyDecision(state, side, p);
}

export function labelGenericDecision(state, replay, side, data) {
  const options = { data, charId: state.players[side].characterId, executor: createMacroExecutor };
  options.labelEvent = (old, p) => labelGenericEvent(old, p, options);
  const masks = extractMacroMasks(state, side, options);
  const tape = tapeFor(state, replay, data, side, true, options);
  if (
    !hasMacroDecision(state, side, masks) &&
    !(masks.macroMask[52] && tape.get(1)?.event?.macro === 52)
  )
    return null;
  return inverse(tape, side, data, masks, true);
}
