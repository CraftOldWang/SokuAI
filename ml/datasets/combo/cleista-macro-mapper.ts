/** 把 Cleista 路线映射成可回放的宏决策，再将决策及监督标签导出为演示数据。 */
import type { BattleState, Side, BattleData, PlayerState } from '../../../battle/types.ts';
import { mkdir, open, unlink } from 'node:fs/promises';
import { modelFingerprints } from '../../../contracts/index.ts';
import { endianness } from 'node:os';
import { resolve } from 'node:path';
import { fighting } from '../../../battle/queries/replay.ts';
import * as youmu from '../../../features/youmu.ts';
import * as generic from '../../../features/generic.ts';
import { genericAdvanceOptions } from '../../../macro/timeline/generic.ts';
import {
  MACRO_COUNT,
  MACRO_NAMES,
  DELAY_BUCKETS,
  DEFAULT_HOLD_CADENCE,
} from '../../../macro/vocabulary.ts';
import {
  CARD_EMBED_DIM,
  CARD_EMBED_VOCAB,
  HAND_SLOTS,
  SELF_DIM_V2,
  extractActionIds,
  extractHandCardTokens,
  extractSelfFeaturesV2,
  macroEnvFeatures,
  MACRO_V5_SCHEMA,
  MACRO_V4_SCHEMA,
  YOUMU_MACRO_LAYOUTS,
  GENERIC_MACRO_V3_SCHEMA,
  GENERIC_MACRO_V3_SELF_DIM,
  GENERIC_MACRO_ENV_DIM,
} from '../../../features/frame.ts';
import {
  advanceCombat,
  compareRoutes,
  initialCombat,
  openingKind,
  parseCleistaRoute,
  playCleistaRoute,
  prepareCleistaSearch,
  verifiedCombat,
} from './cleista-searcher.ts';

export const schemas = {
  [MACRO_V5_SCHEMA]: YOUMU_MACRO_LAYOUTS[MACRO_V5_SCHEMA],
  [MACRO_V4_SCHEMA]: YOUMU_MACRO_LAYOUTS[MACRO_V4_SCHEMA],
  [GENERIC_MACRO_V3_SCHEMA]: {
    selfDim: GENERIC_MACRO_V3_SELF_DIM,
    envDim: GENERIC_MACRO_ENV_DIM,
    featureVersion: 3,
  },
};

const movement = new Map([
  [6, 5],
  [7, 6],
  [8, 7],
  [208, 8],
  [209, 9],
  [210, 10],
  [211, 8],
  [212, 9],
  [200, 11],
  [201, 12],
  [202, 11],
  [203, 12],
]);
const youmuAttacks = new Map([
  [300, 28],
  [301, 28],
  [330, 29],
  [303, 30],
  [311, 30],
  [304, 31],
  [302, 32],
  [309, 33],
  [306, 28],
  [307, 32],
  [308, 30],
  [305, 40],
  [408, 41],
  [418, 42],
  [400, 34],
  [404, 34],
  [402, 35],
  [406, 35],
  [401, 36],
  [410, 37],
  [414, 37],
  [412, 38],
  [416, 38],
  [411, 39],
  [415, 39],
]);
for (let id = 320; id <= 329; id++) youmuAttacks.set(id, 28);

function runtime(
  initial: BattleState,
  side: Side,
  data: BattleData,
  schema: string,
  defensePlanVersion: any,
) {
  const charId = initial.players[side].characterId;
  const info = schemas[schema as keyof typeof schemas];
  if (!info) throw RangeError('Unsupported macro schema ' + schema);
  const v5 = schema === MACRO_V5_SCHEMA;
  const v4 = schema === MACRO_V4_SCHEMA || v5;
  if (v4 && charId !== 5) throw RangeError('Youmu macro requires Youmu (5)');
  const impl = v4 ? youmu : generic;
  const advanceOptions = v4 ? {} : genericAdvanceOptions;
  const options = {
    side,
    data,
    charId,
    defensePlanVersion,
    macroSchema: schema,
    actionable: true,
    v3: v4,
    v4,
    v5,
    exactHold: true,
    myonDeliveryGate: v4,
    holdCadence: DEFAULT_HOLD_CADENCE,
    advanceOptions,
  };
  return { impl, options, advanceOptions, info, side, data };
}

function masksAt(rt: ReturnType<typeof runtime>, state: BattleState) {
  const { impl, side, options } = rt;
  const masks = impl.extractMacroMasks(state, side, options);
  if (impl.hasMacroDecision(state, side, masks)) return { ...masks, forced: false };
  const macroMask = new Uint8Array(MACRO_COUNT),
    delayMask = new Uint16Array(MACRO_COUNT);
  macroMask[0] = delayMask[0] = 1;
  return { macroMask, delayMask, forced: true, isCancelContext: false };
}

import { createLayout, FeatureWriter } from '../../../features/index.ts';
const layout = createLayout(['self', 'environment', 'actions']);
function rowAt(
  rt: ReturnType<typeof runtime>,
  state: BattleState,
  masks: ReturnType<typeof masksAt>,
  macroId: number,
  delayBucket: number,
  cancelContactAge: number,
  dt: number,
) {
  const self = new Float32Array(rt.info.selfDim);
  self.set(extractSelfFeaturesV2(state, rt.side, rt.data));
  self.set(
    rt.impl.extractMacroExtraFeatures(state, rt.side, { ...rt.options, cancelContactAge }),
    SELF_DIM_V2,
  );
  const delayBits = masks.delayMask[macroId];
  const multiple = (delayBits & (delayBits - 1)) !== 0;
  return {
    ...new FeatureWriter(layout).write({ state, side: rt.side, data: rt.data, cancelContactAge }),
    frame: state.frame,
    round: state.currentRound,
    self,
    env: macroEnvFeatures(state, rt.side, rt.info.envDim, rt.data),
    actions: extractActionIds(state, rt.side),
    ...extractHandCardTokens(state, rt.side),
    macroMask: masks.macroMask,
    delayMask: masks.delayMask,
    target: macroId | (delayBucket << 8),
    flags: Number(!masks.forced) | (Number(masks.isCancelContext) << 1) | (Number(multiple) << 2),
    dt,
  };
}

// 延迟掩码是每个宏各自的位集，选中的宏和延迟档必须同时可用。
function legal(
  masks: Pick<ReturnType<typeof masksAt>, 'macroMask' | 'delayMask'>,
  macroId: number,
  delayBucket: number,
) {
  return (
    Number.isInteger(macroId) &&
    macroId >= 0 &&
    macroId < MACRO_COUNT &&
    Number.isInteger(delayBucket) &&
    delayBucket >= 0 &&
    delayBucket < DELAY_BUCKETS.length &&
    masks.macroMask[macroId] === 1 &&
    Boolean(masks.delayMask[macroId] & (1 << delayBucket))
  );
}

// Same decision boundary as MacroEnv. Forced openings advance with
// the executor's fallback input until a real prompt appears.
function runDecision(
  rt: ReturnType<typeof runtime>,
  node: Record<string, any>,
  masks: ReturnType<typeof masksAt>,
  macroId: number,
  delayBucket: number,
  endFrame: number,
  clock?: ReturnType<typeof youmu.createCancelClock> | null,
) {
  const { impl, options, side, data, advanceOptions } = rt;
  const executor = impl.createMacroExecutor(options);
  const combat = { ...node.combat };
  let state = node.state,
    dt = 0,
    action = null,
    lastHitFrame = node.lastHitFrame;
  const cancelContactAge = clock?.(state, side) ?? 0;
  if (!masks.forced) executor.startMacro(state, macroId, DELAY_BUCKETS[delayBucket]);
  do {
    const hits = combat.hits;
    const from = state.players[side].actionId;
    state = advanceCombat(
      state,
      side,
      executor.nextWord(state),
      data,
      combat,
      advanceOptions,
    ).state;
    if (combat.hits > hits) lastHitFrame = state.frame;
    dt++;
    clock?.(state, side);
    if (
      macroId >= 5 &&
      macroId !== 53 &&
      !action &&
      executor.needsDecision(state) &&
      executor.lastOutcome().committed
    ) {
      action = { id: state.players[side].actionId, from, frame: state.frame };
    }
    if (combat.invalid || combat.closed || state.frame >= endFrame || state.matchState !== fighting)
      break;
    if (executor.needsDecision(state)) {
      const live = impl.extractMacroMasks(state, side, options);
      if (impl.hasMacroDecision(state, side, live)) break;
    }
  } while (true);
  return { state, combat, dt, action, lastHitFrame, cancelContactAge };
}

export function replayMacroTrajectory(
  options: Record<string, any>,
  decisions: readonly { macroId: number; delayBucket: number }[],
  { recordRows = true } = {},
) {
  const { state, side = 0, data, kind = openingKind(state, side), maxFrames = 420 } = options;
  const schema =
    options.schema ??
    (state.players[side].characterId === 5 ? MACRO_V4_SCHEMA : GENERIC_MACRO_V3_SCHEMA);
  const rt = runtime(state, side, data, schema, options.defensePlanVersion);
  const clock = rt.options.v4 ? youmu.createCancelClock() : null;
  let node: Record<string, any> = { state, combat: initialCombat(state, side, kind) };
  const rows = [],
    entries = [];
  for (const [index, { macroId, delayBucket }] of decisions.entries()) {
    if (node.combat.closed || node.combat.invalid || node.state.frame >= state.frame + maxFrames) {
      throw RangeError('Macro decision exceeds the conversion window at step ' + index);
    }
    const masks = masksAt(rt, node.state);
    if (!legal(masks, macroId, delayBucket))
      throw RangeError('Masked macro/delay at step ' + index);
    const next = runDecision(rt, node, masks, macroId, delayBucket, state.frame + maxFrames, clock);
    if (macroId >= 5 && macroId !== 53 && !next.action)
      throw Error('Macro failed to commit at step ' + index);
    if (recordRows)
      rows.push(rowAt(rt, node.state, masks, macroId, delayBucket, next.cancelContactAge, next.dt));
    entries.push(next.action);
    node = next;
  }
  const { projectileSources, myonCommand, ...result } = node.combat;
  return {
    ...result,
    schema,
    charId: rt.options.charId,
    side,
    decisions,
    rows,
    entries,
    endFrame: node.state.frame,
    lastHitFrame: node.lastHitFrame,
    verified: node.combat.closed && verifiedCombat(node.combat),
  };
}

function receiptsFromWords(prepared: any, route: any) {
  const { state: initial, side, data, kind } = prepared;
  const frames = route?.words ?? route;
  const paired = Array.isArray(frames?.[0]);
  const words = paired ? frames.map((pair: Record<string, any>) => pair[side]) : frames;
  const opposing = paired
    ? frames.map((pair: Record<string, any>) => pair[1 - side])
    : route?.defenderWords;
  const validWords = (list: any) =>
    Array.from(list as ArrayLike<number>).every(
      (word) => Number.isInteger(word) && word >= 0 && word <= 1023,
    );
  if (
    !words?.length ||
    !validWords(words) ||
    (opposing && (opposing.length !== words.length || !validWords(opposing)))
  ) {
    throw RangeError('Expected Cleista input words in the range 0..1023');
  }
  const combat = initialCombat(initial, side, kind),
    steps = [];
  let state = initial;
  for (const [i, word] of words.entries()) {
    const old = state.players[side];
    state = advanceCombat(state, side, word, data, combat, {}, opposing?.[i]).state;
    const p = state.players[side],
      id = p.actionId;
    if (
      (id !== old.actionId || (id >= 300 && p.currentFrame < old.currentFrame)) &&
      (id >= 300 || movement.has(id) || id === 214)
    ) {
      steps.push({
        name: 'action ' + id,
        actions: [id],
        frame: state.frame - initial.frame,
        delay: 0,
      });
    }
    if (combat.invalid || combat.closed) break;
  }
  return steps;
}

function macroCandidates(step: Record<string, any>, moveTable: Record<string, any> | null) {
  const values = new Set();
  for (const id of step.actions) {
    if (movement.has(id)) values.add(movement.get(id));
    else if (id === 214) for (let m = 13; m <= 20; m++) values.add(m);
    else if (id >= 600 && id < 690) values.add(51);
    else if (id === 690) values.add(54);
    else if (moveTable) {
      for (const table of [moveTable.ground, moveTable.air]) {
        for (const [name, actions] of Object.entries<number[]>(table)) {
          if (actions.includes(id)) values.add(MACRO_NAMES.indexOf(name));
        }
      }
      if (id >= 320 && id <= 329) values.add(28);
    } else if (youmuAttacks.has(id)) values.add(youmuAttacks.get(id));
    else if (id >= 500 && id < 580) {
      const slot = Math.floor((id - 500) / 20);
      values.add(43 + 2 * slot);
      values.add(44 + 2 * slot);
    }
  }
  return [...values];
}

function referenceSteps(
  prepared: Awaited<ReturnType<typeof prepareCleistaSearch>>,
  route: Record<string, any>,
) {
  if (typeof route === 'string' || route?.expected) {
    let expected = typeof route === 'string' ? route : route.expected;
    if (
      typeof route === 'string' &&
      prepared.kind === 'crush' &&
      prepared.cfg.character === 5 &&
      prepared.state.players[prepared.side].actionId === 560
    ) {
      // A documented 22B starter has already resolved at the crush anchor.
      expected = expected.trim().replace(/^d?22b(?:(?:\s*[→>,]\s*)|\s+)/i, '');
    }
    const reference = route?.entries ? route : playCleistaRoute(prepared, expected);
    const steps = reference.steps ?? parseCleistaRoute(reference.expected, prepared.cfg.character);
    return {
      expected: reference.expected,
      steps: steps.map((step: any, i: number) => ({ ...step, frame: reference.entries[i]?.frame })),
    };
  }
  const steps = receiptsFromWords(prepared, route);
  return { expected: steps.map((step) => '#' + step.actions[0]).join(' '), steps };
}

/** 基础等待每帧决策，以路线的实际帧数上限约束结算。 */
function finish(rt: ReturnType<typeof runtime>, node: Record<string, any>, endFrame: number) {
  while (!node.combat.closed && !node.combat.invalid && node.state.frame < endFrame) {
    const masks = masksAt(rt, node.state);
    const next = runDecision(rt, node, masks, 0, 0, endFrame);
    node = { ...node, ...next, decisions: [...node.decisions, { macroId: 0, delayBucket: 0 }] };
  }
  return node;
}

export async function mapCleistaRoute(options: Record<string, any>, route: any) {
  const prepared = options.prepared ?? (await prepareCleistaSearch(options));
  const { state, side, data, kind } = prepared;
  const schema =
    options.schema ??
    (state.players[side].characterId === 5 ? MACRO_V4_SCHEMA : GENERIC_MACRO_V3_SCHEMA);
  const rt = runtime(state, side, data, schema, options.defensePlanVersion);
  const endFrame = state.frame + (options.maxFrames ?? 420);
  const { expected, steps } = referenceSteps(prepared, route);
  const moveTable = rt.impl === generic ? generic.genericMoveTable(state, side, rt.options) : null;
  const targets = steps.map((step: any) => ({ ...step, macros: macroCandidates(step, moveTable) }));
  if (!targets.length || targets.some((target: Record<string, any>) => !target.macros.length))
    return null;
  const beam = options.macroBeam ?? 8;
  const maxStates = options.maxStates ?? 180;
  if (![beam, maxStates, endFrame - state.frame].every((n) => Number.isSafeInteger(n) && n > 0)) {
    throw RangeError('Invalid macro search limits');
  }
  const crushJump =
    kind === 'crush' &&
    rt.options.charId === 5 &&
    targets[0].actions.some((id: number) => id >= 208 && id <= 212) &&
    targets.some((step: Record<string, any>) => step.actions.includes(308));
  let frontier: Record<string, any>[] = [
    { state, combat: initialCombat(state, side, kind), decisions: [], index: 0, error: 0 },
  ];
  let best: Record<string, any> | undefined,
    expanded = 0;
  while (frontier.length && expanded < maxStates) {
    const children = [];
    for (const node of frontier) {
      if (expanded >= maxStates) break;
      expanded++;
      const target = targets[node.index];
      const masks = masksAt(rt, node.state);
      const guards = kind === 'rebound' && !node.combat.blocked22b ? [2, 4] : [];
      for (const macroId of [...target.macros, 0, ...guards]) {
        for (let delayBucket = 0; delayBucket < DELAY_BUCKETS.length; delayBucket++) {
          if (!legal(masks, macroId, delayBucket)) continue;
          let next = runDecision(rt, node, masks, macroId, delayBucket, endFrame);
          const aligned = target.macros.includes(macroId);
          const decisions = [...node.decisions, { macroId, delayBucket }];
          // 破防跳取消的滞空时间较长，按短段展开等待，遇到目标动作开放或参考时机立即停下。
          // 段内逐次检查合法性并保留每帧决策，导出后可直接由线上执行器重放。
          if (crushJump && !aligned && !masks.forced) {
            const until = Math.min(
              endFrame,
              node.state.frame + DEFAULT_HOLD_CADENCE,
              target.frame === undefined ? endFrame : state.frame + target.frame - 1,
            );
            while (!next.combat.invalid && !next.combat.closed && next.state.frame < until) {
              const live = masksAt(rt, next.state);
              if (
                live.forced ||
                !legal(live, macroId, delayBucket) ||
                target.macros.some((m: number) => live.macroMask[m] && !masks.macroMask[m])
              )
                break;
              next = runDecision(rt, next, live, macroId, delayBucket, endFrame);
              decisions.push({ macroId, delayBucket });
            }
          }
          if (
            next.combat.invalid ||
            (aligned && (!next.action || !target.actions.includes(next.action.id)))
          )
            continue;
          if (
            aligned &&
            node.index === 0 &&
            crushJump &&
            state.players[side].actionId === 560 &&
            next.action!.from !== 560
          )
            continue;
          const error = !aligned
            ? 0
            : target.frame === undefined
              ? Math.abs(DELAY_BUCKETS[delayBucket] - target.delay)
              : Math.abs(next.action!.frame - state.frame - target.frame);
          const child = {
            ...next,
            index: node.index + Number(aligned),
            error: node.error + error,
            decisions,
          };
          if (child.index === targets.length) {
            const settled = finish(rt, child, endFrame);
            const contacts = settled.combat.contacts;
            if (
              !settled.combat.closed ||
              !verifiedCombat(settled.combat) ||
              !contacts.some(
                (hit: { damage: number; frame: number; actionId: number }) =>
                  hit.damage > 0 &&
                  hit.frame >= next.action!.frame &&
                  target.actions.includes(hit.actionId),
              ) ||
              (crushJump &&
                contacts.find((hit: Record<string, any>) => hit.damage > 0)?.actionId !== 308)
            )
              continue;
            if (
              !best ||
              compareRoutes(settled.combat, best.combat) < 0 ||
              (!compareRoutes(settled.combat, best.combat) && settled.error < best.error)
            )
              best = settled;
          } else if (!next.combat.closed && next.state.frame < endFrame) {
            children.push(child);
          }
        }
      }
    }
    if (
      best &&
      !children.some((child) => child.index >= targets.length - 1 && child.error <= best!.error)
    )
      break;
    children.sort(
      (a, b) =>
        b.index - a.index ||
        a.error - b.error ||
        b.combat.damage - a.combat.damage ||
        a.state.frame - b.state.frame,
    );
    // Preserve a wait path for the next unconsumed move when several legal
    // bucket offsets all advance the leading path at once.
    const next = children.slice(0, beam);
    if (next.length === beam) {
      const lagging = children.find((child) => child.index < next.at(-1)!.index);
      if (lagging) next[beam - 1] = lagging;
    }
    frontier = next;
  }
  if (!best) return null;
  const replayed = replayMacroTrajectory(
    { state, side, data, kind, schema, maxFrames: endFrame - state.frame },
    best.decisions,
  );
  if (
    !replayed.verified ||
    compareRoutes(replayed, best.combat) ||
    replayed.lastHitFrame !== best.lastHitFrame
  ) {
    throw Error('Macro trajectory changed on independent replay');
  }
  return { ...replayed, expected, alignmentError: best.error, searchedStates: expanded };
}

type DemoRow = ReturnType<typeof rowAt>;
type Column =
  | typeof Float32Array
  | typeof Int16Array
  | typeof Uint16Array
  | typeof Uint8Array
  | typeof Int32Array
  | typeof Uint32Array;
const columns: Record<string, [Column, (row: DemoRow) => ArrayLike<number>]> = {
  'dense.f32': [Float32Array, (row) => row.dense],
  'tokens.i32': [Int32Array, (row) => row.tokens],
  'frame_index.u32': [Uint32Array, (row) => [row.frame]],
  'round_index.u32': [Uint32Array, (row) => [row.round]],
  'self.f32': [Float32Array, (row) => row.self],
  'env.f32': [Float32Array, (row) => row.env],
  'acts.i16': [Int16Array, (row) => row.actions],
  'self_card_ids.bin': [Uint16Array, (row) => row.selfCards],
  'opp_card_ids.bin': [Uint16Array, (row) => row.oppCards],
  'macro_masks.u8': [Uint8Array, (row) => row.macroMask],
  'delay_masks.u16': [Uint16Array, (row) => row.delayMask],
  'targets.u16': [Uint16Array, (row) => [row.target]],
  'flags.u8': [Uint8Array, (row) => [row.flags]],
  'dt.u16': [Uint16Array, (row) => [row.dt]],
};

export async function exportCleistaDemos(
  outDir: string,
  demos: Record<string, any>[],
  {
    schema = demos[0]?.schema,
    valGroups = 1,
    audit,
    trimTrailingWaits = false,
  }: { schema?: string; valGroups?: number; audit?: unknown; trimTrailingWaits?: boolean } = {},
) {
  const info = schemas[schema as keyof typeof schemas];
  if (endianness() !== 'LE' || !info || !demos.length)
    throw Error('Expected nonempty little-endian macro demos');
  const charId = demos[0].charId;
  const rows: DemoRow[] = [],
    episodes = [],
    replayGroups = new Map(),
    perspectives = new Set();
  const summaries = [];
  for (const demo of demos) {
    const {
      anchorId,
      tag,
      replayId,
      group,
      oppChar,
      side,
      round,
      sha256,
      expected,
      decisions,
      damage,
      hits,
      limit,
      spiritSpent,
      meterSpent,
      knockdown,
      kind,
      timingRobustness,
    } = demo;
    if (
      !demo.verified ||
      demo.schema !== schema ||
      demo.charId !== charId ||
      !anchorId ||
      !replayId ||
      !group ||
      !demo.rows.length
    )
      throw Error('Incomplete verified macro demo');
    const start = rows.length;
    let frames = 0,
      valid = 0;
    const isMove = (row: Record<string, any>) => (row.target & 255) !== 0;
    const firstMove = demo.rows.findIndex(isMove);
    const lastMove = demo.rows.findLastIndex(isMove);
    if (firstMove === -1) throw Error('Demo has no combo decision at ' + anchorId);
    const trainingRows = trimTrailingWaits ? demo.rows.slice(0, lastMove + 1) : demo.rows;
    for (const [index, row] of trainingRows.entries()) {
      const m = row.target & 255,
        b = row.target >> 8,
        bits = row.delayMask[m];
      if (
        !legal(row, m, b) ||
        !Number.isInteger(row.dt) ||
        row.dt < 1 ||
        row.dt > 65535 ||
        row.flags < 0 ||
        row.flags > 7 ||
        row.self.length !== info.selfDim ||
        row.env.length !== info.envDim ||
        !row.self.every(Number.isFinite) ||
        !row.env.every(Number.isFinite) ||
        [row.selfCards, row.oppCards].some(
          (cards) =>
            cards.length !== HAND_SLOTS || cards.some((id: number) => id >= CARD_EMBED_VOCAB),
        ) ||
        row.macroMask.length !== MACRO_COUNT ||
        row.delayMask.length !== MACRO_COUNT ||
        row.macroMask[0] !== 1 ||
        row.delayMask.some(
          (mask: number, i: number) =>
            Number(Boolean(mask)) !== row.macroMask[i] ||
            mask >= 1 << DELAY_BUCKETS.length ||
            (mask >= 2 && !(row.flags & 2)),
        ) ||
        Boolean(row.flags & 4) !== Boolean(bits & (bits - 1))
      )
        throw Error('Invalid demo row at ' + anchorId);
      frames += row.dt;
      // Keep setup and verification frames in the timeline, and teach WAIT only between moves.
      const flags = index < firstMove || index > lastMove ? row.flags & ~1 : row.flags;
      valid += flags & 1;
      rows.push(flags === row.flags ? row : { ...row, flags });
    }
    if (valid === 0) throw Error('Demo has no supervised combo decision at ' + anchorId);
    const oldGroup = replayGroups.get(replayId);
    if (oldGroup !== undefined && oldGroup !== group) throw Error('Replay crosses opponent groups');
    replayGroups.set(replayId, group);
    perspectives.add(JSON.stringify([replayId, side]));
    episodes.push({
      start,
      length: trainingRows.length,
      frames,
      replayId,
      group,
      side,
      round,
      oppChar,
      valid,
      outOfRange: trainingRows.filter(
        (row: Record<string, any>) => row.actions[1] < 0 || row.actions[1] > 1023,
      ).length,
    });
    summaries.push({
      anchorId,
      tag,
      replayId,
      group,
      side,
      round,
      sha256,
      cleistaRoute: expected,
      ...(charId === 5 ? { defensePlanVersion: demo.defensePlanVersion ?? 2 } : {}),
      decisions: trimTrailingWaits ? decisions.slice(0, lastMove + 1) : decisions,
      ...(trimTrailingWaits ? { settleWaits: decisions.length - lastMove - 1 } : {}),
      damage,
      hits,
      limit,
      spiritSpent,
      meterSpent,
      knockdown,
      kind,
      timingRobustness,
    });
  }
  const groups = new Set(replayGroups.values());
  if (!Number.isSafeInteger(valGroups) || valGroups < 1 || groups.size <= valGroups) {
    throw Error(
      'Dataset needs at least ' + (valGroups + 1) + ' replay groups for training and validation',
    );
  }
  const meta = {
    layoutFingerprint: layout.fingerprint,
    actionsFingerprint: modelFingerprints().actionsFingerprint,
    blockIds: layout.blockIds,
    schema,
    macroSchema: schema,
    ...info,
    macroCount: MACRO_COUNT,
    delayBuckets: DELAY_BUCKETS,
    cardVocabSize: CARD_EMBED_VOCAB,
    handSlots: HAND_SLOTS,
    cardEmbedDim: CARD_EMBED_DIM,
    holdCadence: DEFAULT_HOLD_CADENCE,
    oppActLayout: 'fixed-1024-unk0',
    actionable: true,
    myonDeliveryGate: schema !== GENERIC_MACRO_V3_SCHEMA,
    charId,
    macroMode: schema === GENERIC_MACRO_V3_SCHEMA ? 'generic' : 'youmu',
    totalMacroSteps: rows.length,
    totalFightingFrames: episodes.reduce((sum, episode) => sum + episode.frames, 0),
    valid: episodes.reduce((sum, episode) => sum + episode.valid, 0),
    cancels: rows.filter((row) => row.flags & 2).length,
    totalPerspectives: perspectives.size,
    replayIds: [...replayGroups.keys()],
    episodes,
  };
  await mkdir(outDir, { recursive: true });
  const written: string[] = [];
  const write = async (name: string, content: string | Buffer) => {
    const path = resolve(outDir, name);
    const file = await open(path, 'wx');
    written.push(path);
    try {
      await file.writeFile(content);
    } finally {
      await file.close();
    }
  };
  try {
    for (const [name, [Type, get]] of Object.entries(columns)) {
      const width = get(rows[0]).length;
      const packed = new Type(rows.length * width);
      rows.forEach((row, i) => packed.set(get(row), i * width));
      await write(name, Buffer.from(packed.buffer));
    }
    await write(
      'routes.json',
      JSON.stringify({ audit, delayBuckets: DELAY_BUCKETS, routes: summaries }, null, 2) + '\n',
    );
    await write('meta.json', JSON.stringify(meta, null, 2) + '\n');
  } catch (error) {
    await Promise.allSettled(written.map((path) => unlink(path)));
    throw error;
  }
  return meta;
}
