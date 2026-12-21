// 独立的旧版逐帧预言机，逐帧检查指令起点与持续动作节奏。
import { guardHolds } from '../../macro/planner/generic-input.ts';
import { moveSequences, getLegacyWeatherWord } from '../../battle/queries/index.ts';
import { advance, copy, startMatch } from '../../battle/engine.ts';
import { replayStepper } from '../../battle/engine.ts';
import {
  grounded,
  context,
  fighting,
  setAction,
  timeStop as stop,
} from '../../battle/queries/replay.ts';
import {
  MACRO_NAMES,
  DELAY_BUCKETS,
  MACRO_COUNT,
  DEFAULT_HOLD_CADENCE,
  BASIC_HOLD_CADENCE,
} from '../../macro/vocabulary.ts';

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
function attackWords(m, p, dashTicks = 1) {
  if (m < 40) return [normalWords[m - 28]];
  if (m < 43) {
    const word = 8 | (16 << (m - 40));
    return p.actionId === 200 ? [word] : [136, ...Array(dashTicks - 1).fill(8), word];
  }
  const [x, y, z] = motion[(m - 43) >> 1];
  return [x, y, z | ((m - 43) % 2 ? 64 : 32)];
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
  const levels = p.mem.subarray(1700, 1716),
    learned = p.mem.subarray(1732, 1748);
  const key = levels.join(',') + '/' + learned.join(',');
  if (char.profiles.has(key)) return char.profiles.get(key);
  const result = { ground: new Map(), air: new Map() };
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
      Object.values(result).flatMap((table) =>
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
  if (char.profiles.size >= 12) char.profiles.delete(char.profiles.keys().next().value);
  char.profiles.set(key, result);
  return result;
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
function isHold(m, p, ground, guards) {
  const free = p.actionId <= 5 || p.actionId === 9;
  if (m === 0) return true;
  if (m === 1 || m === 3) return !!(ground && free);
  if (m === 2 || m === 4) return !!(guards & (m === 2 ? 1 : 2));
  if (m === 11) return p.actionId === 200;
  if (inRange(m, 13, 20)) return p.actionId === 214 && p.sequenceId < 5 && p.spirit > 0;
  return m === 53 && !!charge(p);
}
function recipe(m, p, q, ground) {
  if (inRange(m, 5, 10)) return [jump[(m - 5) % 3] | (m >= 8 ? 128 : 0)];
  if (m === 11 || m === 12) {
    const dir = m === 11 ? 8 : 4;
    return ground ? [128 | dir] : [0, dir, 0, dir];
  }
  if (inRange(m, 13, 20)) return ground ? null : [128 | fly[m - 13]];
  if (inRange(m, 21, 24)) return guard(p.actionId) ? [128, 0, 128 | border[m - 21]] : null;
  if (inRange(m, 25, 27)) {
    if ((ground && !downed(p.actionId)) || (!ground && (!inRange(p.actionId, 50, 149) || m === 27)))
      return null;
    const button = !(p.prevWord & 16) ? 16 : !(p.prevWord & 32) ? 32 : 128;
    return [m === 27 ? 0 : (m === 25 ? 8 : 4) | button];
  }
  if (inRange(m, 28, 50)) return attackWords(m, p);
  const card = p.hand.cards[0]?.id;
  if (m === 52) return p.hand.cards.length > 1 ? [256] : null;
  if (m === 51 || m === 54)
    return card === undefined || (m === 54 && !inRange(card, 100, 199))
      ? null
      : [512 | (m === 54 ? 2 : 0)];
  return null;
}

function receipt(m, old, p, ids) {
  const id = p.actionId;
  if (m === 52)
    return p.inputData.keyInput.changeCard === 4 && old.inputData.keyInput.changeCard !== 4;
  if (m === 51 || m === 54) {
    const top = old.hand.cards[0]?.id;
    if (top === undefined) return false;
    const consumed =
      p.hand.used.length > old.hand.used.length && p.hand.used[old.hand.used.length] === top;
    const skill = inRange(top, 100, 199);
    if (m === 54) return skill && consumed && id === 690 && old.actionId !== 690;
    if (id === 690) return false;
    if (top === 12 && p.mem[2108] && !old.mem[2108]) return true;
    if (skill) return consumed && inRange(id, 500, 599) && entered(old, p);
    return inRange(id, 600, 699) ? id !== old.actionId : consumed;
  }
  // A later animation sequence is not a new command.
  if (id === old.actionId && p.sequenceId !== 0) return false;
  if (!entered(old, p)) return false;
  if (inRange(m, 28, 50)) return ids?.has(id) || (m === 28 && inRange(id, 320, 329));
  if (inRange(m, 5, 7)) return id === m + 1;
  if (inRange(m, 8, 10)) return id === m + 200 || (m < 10 && id === m + 203);
  if (m === 11 || m === 12) return id === m + 189 || id === m + 191;
  if (inRange(m, 13, 20)) return id === 214;
  if (inRange(m, 21, 24))
    return (
      inRange(old.actionId, 150, 158) &&
      (id === [220, 222, 223, 224][m - 21] || (m === 23 && id === 226) || (m === 24 && id === 225))
    );
  return inRange(m, 25, 27) && (id === 197 + m - 25 || (m < 27 && id === 180 + m - 25));
}

// Simulate shared input prefixes once per decision. Only compact accepted plans
// survive this call. An executor checks the live receipt when an opponent acts.
const plansCache = new WeakMap();
export function plansFor(state, side, { data, charId }) {
  const p = state.players[side],
    q = state.players[1 - side];
  character(p, charId);
  let cached = plansCache.get(state);
  if (cached?.frame !== state.frame || cached.data !== data) {
    cached = { frame: state.frame, data, sides: [] };
    plansCache.set(state, cached);
  }
  if (cached.sides[side]) return cached.sides[side];
  const plans = Array.from({ length: MACRO_COUNT }, () => new Map());
  cached.sides[side] = plans;
  plans[0].set(0, { hold: true });
  if (state.matchState !== fighting || p.hp <= 0) return plans;
  const ground = grounded({ state, data }, p);
  const table = profile(data, p)[ground ? 'ground' : 'air'];
  const cancel = inRange(p.actionId, 300, 599);
  const open = p.poseCancellable || p.poseHighJumpCancellable || p.poseFrame + 2 >= p.poseDuration;
  const root = { state, children: new Map() };
  function child(node, word) {
    if (!node.children.has(word))
      node.children.set(word, { state: step(node.state, side, word, data), children: new Map() });
    return node.children.get(word);
  }
  // Hold eligibility is checked against live hits in static-planner.test.ts.
  const guards = guardHolds(
    p,
    moveSequences(data, p.characterId, p.actionId),
    ground,
    !!p.hitstop || short(q, stop) > 0,
    getLegacyWeatherWord(p),
    p.inputData.commandInputBuffer,
    holdWord(2, p, q),
  );
  const block = guard(p.actionId);
  const low = Boolean(p.prevWord & 2) || inRange(p.actionId, 154, 157) || p.actionId >= 163;
  const back = holdWord(low ? 4 : 2, p, q);
  const neutralWaits = [{ node: root, wall: 0 }],
    guardedWaits = [{ node: root, wall: 0 }];
  function delayed(activeTicks, guarded) {
    const waits = guarded ? guardedWaits : neutralWaits;
    while (waits.length <= activeTicks) {
      let { node, wall } = waits.at(-1);
      let frozen;
      do {
        const branch = node.state;
        if (
          branch.matchState !== fighting ||
          branch.currentRound !== state.currentRound ||
          branch.players[side].actionId !== p.actionId ||
          wall >= 180
        )
          return null;
        frozen = branch.players[side].hitstop > 0 || short(branch.players[1 - side], stop) > 0;
        node = child(node, guarded ? back : 0);
        wall++;
      } while (frozen);
      waits.push({ node, wall });
    }
    return waits[activeTicks];
  }
  for (let m = 1; m < MACRO_COUNT; m++) {
    if (isHold(m, p, ground, guards)) {
      plans[m].set(0, { hold: true });
      continue;
    }
    if (m <= 4 || m === 53 || (m >= 5 && m <= 10 && !ground)) continue;
    const ids = table.get(m);
    if ((inRange(m, 28, 50) && !ids) || (cancel && !open && m !== 52)) continue;
    const escape = inRange(m, 21, 24),
      highJump = inRange(m, 8, 10);
    const guardJump = block && highJump,
      guarded = guardJump || escape;
    const cardMove = m === 51 || m === 54;
    if (escape && !inRange(p.actionId, 150, 158)) continue;
    if (cardMove) {
      const card = p.hand.cards[0]?.id;
      if (!data.cardTable('common').has(card) && !data.cardTable(p.characterId).has(card)) continue;
    }
    const dash = inRange(m, 40, 42) && cache.get(data).get(p.characterId).dash.get(m);
    const base = dash ? attackWords(m, p, dash.tick) : recipe(m, p, q, ground);
    if (!base) continue;
    const facing = inRange(m, 25, 26) && !ground ? ownDirection(p, q) : p.direction;
    let words = base.map((w) => world(w, facing));
    // A held attack/card needs a fresh edge. Motions already release the button.
    if (words.length === 1 && words[0] & p.prevWord & 1008 && !inRange(m, 25, 27))
      words = [0, ...words];
    const wake = ground && inRange(m, 25, 27);
    for (const [bucket, delay] of (guarded || (cancel && open && m !== 52)
      ? DELAY_BUCKETS
      : [0]
    ).entries()) {
      const end = guardJump ? (DELAY_BUCKETS[bucket + 1] ?? delay + 1) : delay + 1;
      for (let tick = delay; tick < end && !plans[m].has(delay); tick++) {
        const wait = delayed(tick, guarded);
        const start = wait?.node.state.players[side];
        if (!start || start.actionId !== p.actionId) break;
        let variants = [words];
        // Independently try the last tap against the engine before replaying
        // the full double tap. No planner history matcher is used here.
        if (!ground && (m === 11 || m === 12)) variants.unshift([words.at(-1)]);
        if (!wait.wall && m >= 28 && m <= 42 && words.length === 2 && words[0] === 0) {
          const key = words[1] & 16 ? 'a' : words[1] & 32 ? 'b' : 'c';
          if (start.inputData.bufferTimer > 0 && start.inputData.bufferedKeyInput[key])
            variants.unshift([words[1]]);
        }
        if (escape) {
          const press = 128 | world(border[m - 21], start.direction);
          variants = [[press], start.prevWord & 128 ? [back, press] : [128 | back, back, press]];
        } else if (highJump) {
          variants = [[world(base[0], start.direction)]];
        } else if (cardMove) {
          const press = 512 | (m === 54 ? start.prevWord & 14 || 2 : 0);
          variants = [[press]];
          if (start.inputData.keyInput.spellcard || start.inputData.bufferedKeyInput.spellcard)
            variants.push([press & 15, press]);
        }
        for (const input of variants) {
          let node = wait.node;
          for (const word of input.slice(0, -1)) node = child(node, word);
          let old = node.state.players[side];
          if (escape && !inRange(old.actionId, 150, 158)) continue;
          const after = step(node.state, side, input.at(-1), data);
          let now = after.players[side],
            elapsed = input.length;
          if (wake && downed(now.actionId)) {
            const replay = replayStepper(after, data);
            while (downed(after.players[side].actionId) && elapsed < 150) {
              old = { actionId: after.players[side].actionId };
              replay(side ? 0 : input.at(-1), side ? input.at(-1) : 0);
              elapsed++;
            }
            now = after.players[side];
          }
          if (!receipt(m, old, now, ids)) continue;
          const plan = {
            words: input,
            wait: wait.wall,
            elapsed: elapsed + wait.wall,
            expected: now.actionId,
            ids,
          };
          if (guarded && wait.wall) plan.waitWord = back;
          plans[m].set(delay, plan);
          break;
        }
      }
    }
  }
  return plans;
}
export function extractMacroMasks(state, side, options) {
  const plans = plansFor(state, side, options);
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT),
    delayMask = options.delayMask ?? new Uint16Array(MACRO_COUNT);
  macroMask.fill(0);
  delayMask.fill(0);
  let legalMacroCount = 0,
    isCancelContext = false;
  for (const [m, list] of plans.entries()) {
    if (!list.size) continue;
    macroMask[m] = 1;
    legalMacroCount++;
    for (const [delay, plan] of list) {
      delayMask[m] |= 1 << DELAY_BUCKETS.indexOf(delay);
      const action = state.players[side].actionId;
      if (
        !plan.hold &&
        ((m !== 52 && inRange(action, 300, 599)) ||
          (guard(action) && (inRange(m, 8, 10) || inRange(m, 21, 24))))
      )
        isCancelContext = true;
    }
  }
  return { macroMask, delayMask, legalMacroCount, isCancelContext };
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
      done =
        elapsed >= (m <= 4 || m === 11 ? BASIC_HOLD_CADENCE : holdCadence) ||
        entered(old, p) ||
        old.poseCancellable !== p.poseCancellable;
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
      const plan = plansFor(state, side, options)[m]?.get(delay);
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
  };
}

export function hasMacroDecision(state, side, masks) {
  if (masks.legalMacroCount <= 1) return false;
  const p = state.players[side];
  return (
    masks.legalMacroCount !== 2 ||
    !masks.macroMask[52] ||
    (!p.hitstop && short(state.players[1 - side], stop) <= 0 && p.currentFrame % 16 === 0)
  );
}
