/**
 * 【macro/ 宏动作层】用仿真试走各角色的候选指令，找出当前能执行的宏和延迟。
 * 策略用掩码选动作，执行器和回放标注共用对应的输入计划。
 */

import type { BattleState, BattleData, PlayerState, Side } from '../../battle/types.ts';
import type { MacroPlan, MacroMasks } from '../../contracts/index.ts';
import {
  downed,
  inRange,
  character,
  charge,
  variant,
  lockedAttack,
  cardOnlyDecision,
} from '../mechanics/generic.ts';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import { startMatch, copy } from '../../battle/engine.ts';
import {
  advance,
  replayStepper,
  setForecastAction,
  type ForecastNode,
  type FighterReceipt,
} from '../../battle/forecast/index.ts';
import {
  skillSlots,
  isOnGround as grounded,
  getTimeStopFrames,
  getLegacyWeatherWord,
  moveSequences,
} from '../../battle/queries/index.ts';
import {
  forecastTimeline,
  cloneForecastFrame,
  genericAdvanceOptions,
  guardEscapeWaits,
  type Timeline,
  type Wait,
} from '../timeline/generic.ts';
import { MACRO_NAMES, DELAY_BUCKETS, MACRO_COUNT } from '../vocabulary.ts';
import { guardHolds, normalWords, motions as motion, bufferedAirDash } from './generic-input.ts';
import {
  ayaFollowup,
  ayaFollowups,
  submergedMove,
  suwakoDashSkills,
  leagueMoves,
} from './static/league-moves.ts';

const fighting = MATCH_PHASE.FIGHTING;
/** 战斗数据决定可试招式，可指定角色校验并传入两组可复用掩码。 */
export interface GenericOptions {
  data: BattleData;
  charId?: number;
  macroMask?: Uint8Array;
  delayMask?: Uint16Array;
}
type Table = Map<number, Set<number>>;
type Words = readonly number[];
type Variants = readonly Words[];
interface Profile {
  ground: Table;
  air: Table;
  dashSkills?: Table;
  moves: Map<number, { moveLock: number; minSpirit?: number }>;
  attacks: { words: Variants; dashing: Variants }[];
  available: Record<'ground' | 'air', (Set<number> | undefined)[]>;
  normalLocks: Record<'ground' | 'air', number[]>;
  cards: Set<number>;
}
type SkillProfile = { levels: Uint8Array; learned: Uint8Array; result: Profile };
type CharacterCache = {
  seed: BattleState;
  profiles: Map<string, SkillProfile>;
  last?: SkillProfile;
  dash?: Map<number, { id: number; tick: number }>;
};
/** 需要按顺序等待和输入的指令计划，完成时要核对实际动作。 */
export type Command = Exclude<MacroPlan, { hold: true }>;
type Plan = { bits: number; row: (MacroPlan | undefined)[]; cancel: boolean };
type AllPlans = {
  rows: (Plan['row'] | undefined)[];
  bits: Uint16Array;
  count: number;
  cancel: boolean;
};
type FramePlans = {
  frame: number;
  round: number;
  inputIndex: number;
  contacts: readonly [number, number];
  hitstop: readonly [number, number];
  data: BattleData;
  sides: AllPlans[];
  accepted: { m: number; row: Plan['row'] }[];
  lockedCycles: (Command | null)[];
};
type Entry = Pick<PlayerState, 'actionId' | 'currentFrame' | 'poseFrame' | 'sequenceId'>;
type PreviousPlayer = Entry & {
  hand: { cards: readonly { id: number }[]; used: { length: number } };
  inputData: { keyInput: { changeCard: number } };
  mem: { [offset: number]: number };
};
type Receipt = PlayerState | FighterReceipt | Entry;
const fly = [6, 2, 10, 4, 8, 5, 1, 9];
const jump = [1, 9, 5];
const border = [2, 6, 8, 4];
const guard = (id: number) => id >= 150 && id <= 166;
const borderGuard = (id: number) => id >= 150 && id <= 158;
const world = (w: number, face: number) =>
  face > 0 ? w : (w & ~12) | ((w & 4) << 1) | ((w & 8) >> 1);
/** 比较相邻帧的动作及进度，识别重新起招。 */
export const entered = (old: Entry, p: Entry) =>
  old.actionId !== p.actionId ||
  (p.currentFrame === 0 &&
    p.poseFrame === 0 &&
    (old.currentFrame > 0 || old.sequenceId !== p.sequenceId));
// Pose changes end a hold. A command starts a new action or restarts
// sequence zero. Landing, flight and wake-up advance internally.
function commandEntered(old: Entry, p: Entry) {
  return entered(old, p) && (old.actionId !== p.actionId || p.sequenceId === 0);
}
const cache = new WeakMap<BattleData, Map<number, CharacterCache>>();
const HOLD = Object.freeze({ hold: true });
const followupIds = new Set([554]);
const IMMEDIATE = [0];
const isSkillCard = (id: number) => inRange(id, 100, 199);
function attackWords(m: number, p: PlayerState, dashTicks = 1): number[] {
  if (m < 40) return [normalWords[m - 28]];
  if (m < 43) {
    const word = 8 | (16 << (m - 40));
    return p.actionId === 200 ? [word] : [136, ...Array(dashTicks - 1).fill(8), word];
  }
  const [x, y, z] = motion[(m - 43) >> 1];
  return [x, y, z | ((m - 43) % 2 ? 64 : 32)];
}
function wordVariants(base: Words): Variants {
  const variants: Words[] = [];
  for (const facing of [-1, 1]) {
    const words = Object.freeze(base.map((w) => world(w, facing)));
    variants.push(words, words.length === 1 ? Object.freeze([0, words[0]]) : words);
  }
  return Object.freeze(variants);
}
function bufferedAttack(p: PlayerState, word: number) {
  const { bufferedKeyInput: keys, bufferTimer } = p.inputData;
  return bufferTimer > 0 && (word & 16 ? keys.a : word & 32 ? keys.b : keys.c);
}
function availableWords(variants: Variants, facing: number, previous: number) {
  const index = facing > 0 ? 2 : 0;
  const press = variants[index];
  return press.length === 1 && press[0] & previous & 1008 ? variants[index + 1] : press;
}

const jumpVariants = Object.freeze(
  Array.from({ length: 6 }, (_, i) => wordVariants([jump[i % 3] | (i >= 3 ? 128 : 0)])),
);
const groundedDash = [wordVariants([136]), wordVariants([132])];
const airborneDash = [wordVariants([0, 8, 0, 8]), wordVariants([0, 4, 0, 4])];
const flights = fly.map((direction) => wordVariants([128 | direction]));
const techVariants = [8, 4].map((direction) =>
  [16, 32, 128].map((button) => wordVariants([direction | button])),
);
const recover = Object.freeze([0]);
const cycleWords = wordVariants([256]);
const cardInputs = Array.from({ length: 15 }, (_, direction) => {
  const word = 512 | direction;
  const press = Object.freeze([word]);
  return [Object.freeze([press]), Object.freeze([press, Object.freeze([direction, word])])];
});
const borderInputs = border.map((direction) =>
  [-1, 1].map((facing) => {
    const press = 128 | world(direction, facing);
    const single = Object.freeze([press]);
    return Array.from({ length: 16 }, (_, guardWord) => [
      Object.freeze([single, Object.freeze([128 | guardWord, guardWord, press])]),
      Object.freeze([single, Object.freeze([guardWord, press])]),
    ]);
  }),
);
/** 招式表探测只分叉一帧，复用预测层的按字段复制。 */
function step(state: BattleState, side: Side, word: number, data: BattleData) {
  return advance(state, side ? 0 : word, side ? word : 0, data, { cloneFrame: cloneForecastFrame });
}

// Record the dispatched action, including aliases, with clean input history. Skill
// levels are copied from the live fighter so alternate cards get their own map.
/** 用初始战局和当前技能等级建立可复用的招式表。 */
function profile(data: BattleData, p: PlayerState) {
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
    char.last = char.profiles.get(key)!;
    return char.last.result;
  }
  const result: Profile = {
    ground: new Map(),
    air: new Map(),
    moves: new Map(),
    attacks: [],
    available: { ground: [], air: [] },
    normalLocks: { air: [], ground: [] },
    cards: new Set(),
  };
  for (const [stance, distance] of [
    ['ground', 50],
    ['ground', 340],
    ['air', 180],
  ] as const) {
    const seed = copy(char.seed),
      player = seed.players[0];
    player.mem.set(levels, 1700);
    player.mem.set(learned, 1732);
    player.positionX = 300;
    seed.players[1].positionX = 300 + distance;
    if (stance === 'air') {
      player.positionY = 190;
      setForecastAction(seed, data, 0, 9);
    }
    const seen = new Set<number>();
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
      register(result[stance], m, receipt);
    }
  }
  function register(table: Table, m: number, action: number) {
    if (!action) return;
    const move = moveSequences(data, id, action)?.[0];
    if (!move) return;
    result.moves.set(action, { moveLock: move.moveLock, minSpirit: m >= 34 ? 200 : 0 });
    if (!table.has(m)) table.set(m, new Set());
    table.get(m)!.add(action);
  }
  // Neutral probes cannot observe the submerged stance. Keep the shared
  // receipts here and verify dispatch against the live frame during planning.
  if (id === 19) {
    result.dashSkills = new Map();
    for (let m = 28; m <= 39; m++) register(result.ground, m, submergedMove(m, 0));
    for (let m = 43; m <= 50; m++) {
      const slot = leagueMoves[id].slots[(m - 43) >> 1];
      const v = variant(p, slot, skillSlots(id));
      register(result.ground, m, submergedMove(m, v));
      register(result.dashSkills, m, suwakoDashSkills[v][m - 43]);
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

  for (let m = 28; m <= 50; m++) {
    const dash = char.dash.get(m);
    const words = wordVariants(attackWords(m, char.seed.players[0], dash?.tick));
    result.attacks[m] = { words, dashing: dash ? wordVariants([8 | (16 << (m - 40))]) : words };
    if (dash)
      result.moves.set(dash.id, {
        moveLock: moveSequences(data, id, dash.id)![0].moveLock,
      });
  }
  for (const stance of ['ground', 'air'] as const) {
    const limits = [-Infinity, -Infinity, -Infinity];
    for (const [macro, ids] of result[stance]) {
      result.available[stance][macro] = ids;
      if (macro >= 40) continue;
      const button = macro < 34 ? 0 : macro < 37 ? 1 : 2;
      for (const id of ids)
        limits[button] = Math.max(limits[button], result.moves.get(id)!.moveLock);
    }
    result.normalLocks[stance] = limits;
  }
  result.cards = new Set([
    ...(data.cardTable?.('common')?.keys() ?? []),
    ...(data.cardTable?.(id)?.keys() ?? []),
  ]);
  char.last = { levels: levels.slice(), learned: learned.slice(), result };
  char.profiles.set(key, char.last);
  return result;
}
/** 按本方技能配置列出地面和空中各宏可触发的引擎动作编号。 */
export function genericMoveTable(state: BattleState, side: Side, { data, charId }: GenericOptions) {
  const p = state.players[side];
  character(p, charId);
  const tables = profile(data, p);
  return Object.fromEntries(
    (['ground', 'air'] as const).map((stance) => [
      stance,
      Object.fromEntries(Array.from(tables[stance], ([m, ids]) => [MACRO_NAMES[m], [...ids]])),
    ]),
  );
}

function ownDirection(p: PlayerState, q: PlayerState) {
  return Math.sign(q.positionX - p.positionX) || p.direction;
}
/** 为持续宏计算本帧实际按键，方向随双方位置和朝向调整。 */
export function holdWord(m: number, p: PlayerState, q: PlayerState) {
  if (m === 1) return world(8, ownDirection(p, q));
  if (m === 2 || m === 4) return world(4, ownDirection(p, q)) | (m === 4 ? 2 : 0);
  if (m === 3) return 2;
  if (m === 11) return world(8, p.direction);
  if (inRange(m, 13, 20)) return world(128 | fly[m - 13], p.direction);
  return m === 53 ? charge(p) : 0;
}
function isHold(m: number, p: PlayerState, ground: boolean, guards: number) {
  const free = p.actionId <= 5 || p.actionId === 9;
  if (m === 0) return true;
  if (m === 1 || m === 3) return !!(ground && free);
  if (m === 2 || m === 4) return !!(guards & (m === 2 ? 1 : 2));
  if (m === 11) return p.actionId === 200;
  if (inRange(m, 13, 20)) return p.actionId === 214 && p.sequenceId < 5 && p.spirit > 0;
  return m === 53 && !!charge(p);
}
function recipe(m: number, p: PlayerState, ground: boolean, facing: number) {
  if (inRange(m, 5, 10)) return availableWords(jumpVariants[m - 5], facing, p.prevWord);
  if (m === 11 || m === 12) {
    const variants = (ground ? groundedDash : airborneDash)[m - 11];
    return availableWords(variants, facing, p.prevWord);
  }
  if (inRange(m, 13, 20))
    return ground ? null : availableWords(flights[m - 13], facing, p.prevWord);
  if (inRange(m, 25, 27)) {
    if ((ground && !downed(p.actionId)) || (!ground && (!inRange(p.actionId, 50, 149) || m === 27)))
      return null;
    const button = !(p.prevWord & 16) ? 0 : !(p.prevWord & 32) ? 1 : 2;
    return m === 27 ? recover : techVariants[m - 25][button][facing > 0 ? 2 : 0];
  }
  if (m === 52)
    return p.hand.cards.length > 1 ? availableWords(cycleWords, facing, p.prevWord) : null;
  return null;
}

function borderWords(m: number, p: PlayerState, guardWord: number) {
  // The first D edge may already be in the replay's command history.
  return borderInputs[m - 21][p.direction > 0 ? 1 : 0][guardWord][p.prevWord & 128 ? 1 : 0];
}

function cardWords(m: number, p: PlayerState) {
  const direction = m === 54 ? p.prevWord & 14 || 2 : 0;
  // The engine accepts the second held tick and the short-lived button buffer.
  return cardInputs[direction][
    p.inputData.keyInput.spellcard || p.inputData.bufferedKeyInput.spellcard ? 1 : 0
  ];
}

/** 根据前后手牌和动作识别用卡或升级，避免把延后扣费重复计入。 */
export function cardEvent(old: PreviousPlayer, p: PlayerState | FighterReceipt) {
  const card = old.hand.cards[0]?.id,
    id = p.actionId;
  if (card === undefined) return null;
  if (card === 12 && ('pennyActive' in p ? p.pennyActive : p.mem[2108]) && !old.mem[2108])
    return 'penny';
  const consumed = p.hand.used[old.hand.used.length] === card;
  if (id === 690) return old.actionId !== 690 && isSkillCard(card) && consumed ? 'upgrade' : null;
  // Neutral skill use installs the skill and performs its move in the 500 range.
  if (isSkillCard(card))
    return consumed && inRange(id, 500, 599) && entered(old, p) ? 'card' : null;
  // Some spells pay their cost during startup, after the cast was labeled.
  if (inRange(id, 600, 699)) return id !== old.actionId ? 'card' : null;
  return consumed ? 'card' : null;
}

/** 比较输入前后角色状态，核实指定宏对应的动作或牌序变化是否发生。 */
export function receipt(
  m: number,
  old: PreviousPlayer,
  p: Receipt,
  ids?: ReadonlySet<number>,
): boolean {
  const id = p.actionId;
  if (m === 52)
    return (
      'inputData' in p &&
      p.inputData.keyInput.changeCard === 4 &&
      old.inputData.keyInput.changeCard !== 4
    );
  if (m === 51 || m === 54) {
    if (!('hand' in p)) return false;
    const event = cardEvent(old, p);
    return m === 54 ? event === 'upgrade' : event === 'card' || event === 'penny';
  }
  if (!commandEntered(old, p)) return false;
  if (inRange(m, 28, 50)) return !!ids?.has(id) || (m === 28 && inRange(id, 320, 329));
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

const plansCache = new WeakMap<BattleState, FramePlans>();
/** 按回合、战局帧和输入进度复用计划，让掩码计算和执行取得同一组结果。 */
export function framePlans(state: BattleState, data: BattleData) {
  let cached = plansCache.get(state);
  if (
    cached?.frame !== state.frame ||
    cached.round !== state.currentRound ||
    cached.inputIndex !== state.inputIndex ||
    cached.contacts[0] !== state.players[0].collisionType ||
    cached.contacts[1] !== state.players[1].collisionType ||
    cached.hitstop[0] !== state.players[0].hitstop ||
    cached.hitstop[1] !== state.players[1].hitstop ||
    cached.data !== data
  ) {
    cached = {
      frame: state.frame,
      round: state.currentRound,
      inputIndex: state.inputIndex,
      contacts: [state.players[0].collisionType, state.players[1].collisionType],
      hitstop: [state.players[0].hitstop, state.players[1].hitstop],
      data,
      sides: [],
      accepted: [],
      lockedCycles: [],
    };
    plansCache.set(state, cached);
  }
  return cached;
}

function lockedCycle(state: BattleState, side: Side, data: BattleData) {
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
/** 快速排除确定无需决策的帧，返回假时仍需检查可用计划。 */
export function isKnownForcedTick(
  state: BattleState,
  side: Side,
  charId: number,
  data: BattleData,
) {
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

const holdPlan: Plan = { bits: 1, row: [HOLD], cancel: false };
Object.freeze(holdPlan.row);
Object.freeze(holdPlan);
const decisionProbes = [28, 34, 37, 5, 11, 17, 2, 29, 30, 8, 12];
const remainingDecisionProbes = Array.from({ length: MACRO_COUNT - 1 }, (_, i) => i + 1).filter(
  (m) => m !== 52 && !decisionProbes.includes(m),
);

// All recipe checks in a session share wait states and command prefixes.
// The frame cache keeps only complete plans, leaving the forecast tree local.
/** 共享等待帧和指令前缀，先试是否有选择，再按需补齐所选宏的延迟。 */
export function createLazyPlanSession(
  state: BattleState,
  side: Side,
  { data, charId }: GenericOptions,
) {
  const p = state.players[side],
    q = state.players[1 - side];
  character(p, charId);
  const unavailable = state.matchState !== fighting || p.hp <= 0;
  const locked = lockedAttack(p);
  const cancel = inRange(p.actionId, 300, 599);
  const ground = !unavailable && !locked && grounded({ state, data }, p);
  const guards =
    unavailable || locked
      ? 0
      : guardHolds(
          p,
          p.actionId >= 300 || p.actionId === 202 || p.actionId === 203
            ? moveSequences(data, p.characterId, p.actionId)
            : undefined,
          ground,
          !!p.hitstop || getTimeStopFrames(q) > 0,
          getLegacyWeatherWord(p),
          p.inputData.commandInputBuffer,
          holdWord(2, p, q),
        );
  const blocking = guard(p.actionId);
  const lowGuard = p.prevWord & 2 || inRange(p.actionId, 154, 157) || p.actionId >= 163;
  const guardWord = blocking ? holdWord(lowGuard ? 4 : 2, p, q) : 0;
  const projectsNormals = p.characterId === 2;
  const checked: (Plan | null | undefined)[] = [];
  const missedImmediate: boolean[] = [];
  const recipes: (ReturnType<typeof prepareRecipe> | undefined)[] = [];
  let metadata: Profile | undefined,
    table: Profile['available']['ground'],
    timeline: Timeline,
    waits: Wait[],
    guardWait: ReturnType<typeof guardEscapeWaits>;
  let reachedEnd = false;
  let decision: boolean | undefined;
  // 延迟桶按有效帧推进；计划另存实际等待帧数 wall，供执行器逐帧重放。
  function delayed(bucket: number) {
    while (waits.length <= bucket) {
      if (reachedEnd) return null;
      const { node, wall: startWall } = waits.at(-1)!;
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
          branch.players[side].hitstop > 0 || getTimeStopFrames(branch.players[1 - side]) > 0;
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
      waits.push({ node: tick ? timeline.waitNode(branch) : child!, wall });
    }
    return waits[bucket];
  }
  function forecastRecipe(
    m: number,
    words: Words,
    node: ForecastNode,
    ids: Set<number> | undefined,
    wake: boolean,
    escape: boolean,
  ) {
    for (let i = 0; i + 1 < words.length; i++) {
      node = timeline.child(node, words[i]);
      if (escape && !borderGuard(node.state.players[side].actionId)) return null;
    }
    let old = node.state.players[side];
    const word = words.at(-1)!;
    const expected = projectsNormals ? timeline.terminal(node, word, m, ids) : undefined;
    let elapsed = words.length,
      now: Receipt;
    if (expected !== undefined) {
      now = { actionId: expected, currentFrame: 0, poseFrame: 0, sequenceId: 0 };
    } else if (wake || m === 52) {
      const after = timeline.child(node, word).state;
      now = after.players[side];
      if (wake && downed(now.actionId)) {
        const branch = cloneForecastFrame(after);
        const tick = replayStepper(branch, data);
        // Save the final pre-wakeup action before the in-place step.
        let previous = now.actionId;
        while (downed(branch.players[side].actionId) && elapsed < 150) {
          previous = branch.players[side].actionId;
          tick(side ? 0 : word, side ? word : 0);
          elapsed++;
        }
        old = { ...old, actionId: previous };
        now = branch.players[side];
      }
    } else now = timeline.receipt(node, word).players[side];
    return receipt(m, old, now, ids) ? { words, elapsed, expected: now.actionId, ids } : null;
  }
  /** 每个会话只整理一次指令变体和静态合法条件，失败也在本帧内复用。 */
  function prepareRecipe(m: number) {
    if (m <= 4 || m === 53 || (m >= 5 && m <= 10 && !ground)) return null;
    const attack = inRange(m, 28, 50);
    const escape = inRange(m, 21, 24);
    const highJump = inRange(m, 8, 10);
    const guardEscape = (blocking && highJump) || escape;
    const card = m === 51 || m === 54;
    const top = p.hand.cards[0]?.id;
    if (
      (escape && !borderGuard(p.actionId)) ||
      (card && (top === undefined || (m === 54 && !isSkillCard(top))))
    )
      return null;
    const facing = inRange(m, 25, 26) && !ground ? ownDirection(p, q) : p.direction;
    let words = attack || escape || card ? null : recipe(m, p, ground, facing);
    if (!attack && !escape && !card && !words) return null;
    if (!metadata) {
      metadata = profile(data, p);
      table = metadata.available[ground ? 'ground' : 'air'];
    }
    let ids = table[m];
    if (ayaFollowup(p.characterId, p.actionId, p.sequenceId)) {
      const follow = ayaFollowups.find((x) => x.macro === m);
      if (follow && inRange(p.mem[1742], follow.level, 127)) ids = followupIds;
    }
    if (m >= 43 && attack && p.actionId === 200 && metadata.dashSkills)
      ids = metadata.dashSkills.get(m);
    if ((attack && !ids) || (card && !metadata.cards.has(top))) return null;
    if (attack) {
      const spec = metadata.attacks[m];
      const variants = p.actionId === 200 ? spec.dashing : spec.words;
      words = availableWords(variants, facing, p.prevWord);
    }
    const wake = ground && inRange(m, 25, 27);
    const delayedCancel = guardEscape || (cancel && m !== 52);
    return {
      ids,
      words,
      wake,
      card,
      escape,
      highJump,
      guardEscape,
      delayedCancel,
    };
  }

  function scan(m: number, first: boolean, plan?: Plan | null, immediate = false): Plan | null {
    if (m === 0) return holdPlan;
    if (unavailable) return null;
    if (locked) {
      if (m === 53 && charge(p)) return holdPlan;
      const cycle = m === 52 && lockedCycle(state, side, data);
      return cycle ? { bits: 1, row: [cycle], cancel: false } : null;
    }
    if (isHold(m, p, ground, guards)) return holdPlan;
    if (recipes[m] === undefined) recipes[m] = prepareRecipe(m);
    const spec = recipes[m];
    if (!spec) return null;
    const { ids, words, wake, card, escape, highJump, guardEscape, delayedCancel } = spec;
    const offsets = delayedCancel && !immediate ? DELAY_BUCKETS : IMMEDIATE;
    if (!timeline) {
      timeline = forecastTimeline(state, side, data, metadata);
      waits = [{ node: timeline.root, wall: 0 }];
    }
    if (guardEscape) guardWait ??= guardEscapeWaits(timeline, side, guardWord);
    for (let b = plan?.row.length ?? Number(Boolean(missedImmediate[m])); b < offsets.length; b++) {
      const offset = offsets[b];
      let candidate: Command | undefined;
      const wait = guardEscape ? guardWait(offset) : delayed(b);
      const old = wait?.node.state.players[side];
      if (!wait || !old || old.actionId !== p.actionId) continue;
      let variants = escape ? borderWords(m, old, guardWord) : card ? cardWords(m, old) : null;
      // A press stored during hitstop or dash startup can already dispatch.
      // Verify the short input first and keep release/repress as a fallback.
      if (
        words &&
        ((!ground &&
          inRange(m, 11, 12) &&
          bufferedAirDash(old.inputData.commandInputBuffer, words[1])) ||
          (!wait.wall &&
            inRange(m, 28, 42) &&
            words.length === 2 &&
            words[0] === 0 &&
            bufferedAttack(old, words[1])))
      )
        variants = [[words[1]], words];
      const single = highJump ? jumpVariants[m - 5][old.direction > 0 ? 2 : 0] : words;
      for (let i = 0; i < (variants?.length ?? 1); i++) {
        const input = variants ? variants[i] : single!;
        const result = forecastRecipe(m, input, wait.node, ids, wake, escape);
        if (!result) continue;
        candidate = { ...result, wait: wait.wall, elapsed: result.elapsed + wait.wall };
        if (guardEscape && wait.wall) candidate.waitWord = guardWord;
        break;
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
  /** 试到首个可行延迟就停止，同一宏再次询问可复用结果。 */
  function planSingleMacro(m: number) {
    if (checked[m] === undefined) checked[m] = scan(m, true);
    return checked[m] !== null;
  }

  function canStartNow(m: number) {
    if (checked[m] !== undefined) return checked[m] !== null;
    if (missedImmediate[m]) return false;
    const plan = scan(m, true, undefined, true);
    if (plan || !(cancel || (blocking && (inRange(m, 8, 10) || inRange(m, 21, 24)))))
      checked[m] = plan;
    else missedImmediate[m] = true;
    return plan !== null;
  }

  /** 优先检查已选宏和持续按键，必要时试走指令，找到可选项即可停止。 */
  function hasDecision(selected = 0) {
    if (selected !== 0 && (selected !== 52 || cardOnlyDecision(state, side, p))) return true;
    if (unavailable) return false;
    if (locked) return !!charge(p) || (cardOnlyDecision(state, side, p) && planSingleMacro(52));
    // A legal hold proves a decision without advancing the forecast.
    if (guards || isHold(11, p, ground, guards) || isHold(13, p, ground, guards) || charge(p))
      return true;
    // An immediate receipt on a second recipe can avoid forecasting every
    // delay on the first recipe just to establish that this is a boundary.
    return (decision ??=
      decisionProbes.some(canStartNow) ||
      (cancel && decisionProbes.some(planSingleMacro)) ||
      remainingDecisionProbes.some(planSingleMacro) ||
      (cardOnlyDecision(state, side, p) && planSingleMacro(52)));
  }

  return {
    [Symbol.dispose]() {
      timeline?.close();
    },
    planSingleMacro,
    hasDecision,
    /** 补齐指定宏的合法延迟桶并缓存给执行器，没有方案时抛错。 */
    completeMacro(m: number) {
      const first = checked[m];
      const plan = first && !first.cancel ? first : scan(m, false, first);
      if (!plan) throw RangeError('Illegal generic macro ' + MACRO_NAMES[m]);
      framePlans(state, data).accepted[side] = { m, row: plan.row };
      return plan;
    },
    /** 扫描全部宏，按宏编号汇总输入方案、延迟位集和可选总数。 */
    allPlans() {
      const plans = {
        rows: new Array<Plan['row'] | undefined>(MACRO_COUNT),
        bits: new Uint16Array(MACRO_COUNT),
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

/** 校验本方角色后按席位缓存完整计划表，行列分别对应宏和延迟桶。 */
export function plansFor(state: BattleState, side: Side, options: GenericOptions) {
  character(state.players[side], options.charId);
  const { sides } = framePlans(state, options.data);
  if (sides[side]) return sides[side];
  using session = createLazyPlanSession(state, side, options);
  return (sides[side] = session.allPlans());
}
/** 按计划填充宏可用位和每宏的延迟位集，传入的数组会被清零重写。 */
export function extractMacroMasks(state: BattleState, side: Side, options: GenericOptions) {
  const plans = plansFor(state, side, options);
  const macroMask = options.macroMask ?? new Uint8Array(MACRO_COUNT),
    delayMask = options.delayMask ?? new Uint16Array(MACRO_COUNT);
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
/** 从执行计划区分首牌直接发动和升级的预期动作，空手时返回 null。 */
export function resolveGenericTopCard(state: BattleState, side: Side, options: GenericOptions) {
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

function attackMacro(table: Table, id: number, word: number) {
  let fallback = null;
  for (const [m, ids] of table) {
    if (!ids.has(id)) continue;
    fallback ??= m;
    if (m < 40 && normalWords[m - 28] === (word & 127)) return m;
    if (m >= 43 && (word & 96) === (m % 2 ? 32 : 64)) return m;
  }
  return fallback;
}

/** 将换牌、用卡或新动作映射回宏，无法确定宏时保留原动作编号。 */
export function labelGenericEvent(
  old: PlayerState,
  p: PlayerState,
  { data, charId }: GenericOptions,
) {
  character(old, charId);
  const id = p.actionId;
  if (receipt(52, old, p) && old.hand.cards.length > 1) return { macro: 52, id, kind: 'cycle' };
  const kind = cardEvent(old, p);
  if (kind) return { macro: kind === 'upgrade' ? 54 : 51, id, kind };
  if (!commandEntered(old, p)) return null;
  if (inRange(id, 300, 599)) {
    const tables = profile(data, old);
    if (inRange(id, 320, 329)) return { macro: 28, id, kind: 'entry' };
    if (id === 554 && ayaFollowup(old.characterId, old.actionId, old.sequenceId)) {
      const follow = ayaFollowups.find((x) => x.sequence === p.sequenceId);
      return { macro: follow?.macro ?? null, id, kind: 'entry' };
    }
    // Landing can precede dispatch. Prefer the starting stance and use
    // the other table only if the action is missing from the first.
    const air = old.positionY > 0;
    const word = world(p.prevWord, old.direction);
    const dash =
      old.actionId === 200 && tables.dashSkills ? attackMacro(tables.dashSkills, id, word) : null;
    const macro =
      dash ??
      attackMacro(air ? tables.air : tables.ground, id, word) ??
      attackMacro(air ? tables.ground : tables.air, id, word);
    return { macro, id, kind: 'entry' };
  }
  if (id === 214) {
    const dir = world(p.prevWord & 15, p.direction),
      i = fly.indexOf(dir);
    return { macro: i < 0 ? null : 13 + i, id, kind: 'entry' };
  }
  for (let m = 5; m <= 27; m++) if (receipt(m, old, p)) return { macro: m, id, kind: 'entry' };
  return null;
}

/** 排除只有等待的帧，仅剩换牌可选时按换牌节奏决定是否询问策略。 */
export function hasMacroDecision(state: BattleState, side: Side, masks: MacroMasks) {
  if (masks.legalMacroCount <= 1) return false;
  const p = state.players[side];
  return masks.legalMacroCount !== 2 || !masks.macroMask[52] || cardOnlyDecision(state, side, p);
}
