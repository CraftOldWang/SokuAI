import type { BattleState, Side, BattleData, PlayerState } from '../../../battle/types.ts';
// 链路六 · 从给定局面搜索 Cleista 连段，回放候选输入，返回已验证路线及搜索预算的使用情况。
import { advance, copy, loadMatchData } from '../../../battle/engine.ts';
import { fighting } from '../../../battle/queries/replay.ts';
import { remilia22bOpponent } from '../../../scenarios/drills/specialist-drill.ts';
import {
  candidates,
  COMBO_SEARCH_EFFORT,
  COMBO_SEARCH_POSITIONS,
  ComboFinder,
  ComboSearch,
  equippedSkills,
  findCombosSync,
  parseRouteText,
  routeString,
  trialDoc,
  TRUE_COMBO_DEFENDER,
} from '../../../vendor/cleista-web/2026-11-16/player/chunks/combo-search-PS4QSA5Q.js';
import {
  _a as RoutePlayer,
  hb as TrialSession,
  Pa as parseMoves,
  Ta as makeTrial,
  Tb as chooseDefense,
} from '../../../vendor/cleista-web/2026-11-16/player/chunks/chunk-RGKPSAZP.js';

export { ComboFinder, ComboSearch, findCombosSync };

const isCrushed = (id: number) => id === 143 || id === 145;
const isStunned = (id: number) => id >= 50 && id < 143;
const isGroundedKnockdown = (id: number) => id === 97 || id === 98;

function integer(value: number, min: number, max: number, label: string) {
  if (!Number.isSafeInteger(value) || value < min || value > max)
    throw RangeError('Invalid ' + label);
  return value;
}

function delays(values: number[], label: string) {
  if (!Array.isArray(values)) throw TypeError(label + ' must be an array');
  return [...new Set(values.map((value) => integer(value, 0, 600, label)))].sort((a, b) => a - b);
}

export function parseCleistaRoute(route: string, charId: number, allowed?: string[]) {
  const normalized = String(route)
    .toLowerCase()
    .replace(/→/g, ' ')
    .replace(/\bj\./g, 'j')
    .replace(/\bhjc\b/g, 'hj9');
  // The vendor move compiler validates character-specific names and supplies action receipts.
  const tokens = normalized.split(/[\s,>]+/).filter(Boolean);
  const names = allowed ?? tokens.map((token) => token.split(':')[0]);
  const resolved = tokens.map((token) => {
    const [name] = token.split(':');
    if (!allowed || allowed.includes(name)) return token;
    const aliases = allowed.filter((move) => move.replace(/^(j?)(d|a[12])(?=\d)/, '$1') === name);
    return aliases.length === 1 ? aliases[0] + token.slice(name.length) : token;
  });
  const parsed = parseRouteText(resolved.join(' '), names);
  if (parsed.error) throw RangeError('Invalid Cleista route ' + JSON.stringify(parsed.error));
  return parsed.steps.map((step) => ({
    ...step,
    actions: parseMoves(step.name, charId)[0].actions.flat(),
  }));
}

export function openingKind(state: BattleState, side: Side, anchored = true) {
  const q = state.players[1 - side];
  if (!anchored) return 'starter';
  if (isCrushed(q.actionId)) return 'crush';
  if (q.characterId === 6 && (q.actionId === 560 || q.actionId === 564)) return 'rebound';
  if (isStunned(q.actionId) && state.players[side].comboCount > 0) return 'continuation';
  if (q.actionId >= 300) return 'punish';
  return 'starter';
}

export function initialCombat(state: BattleState, side: Side, kind: string) {
  const p = state.players[side],
    q = state.players[1 - side];
  const continuing = kind === 'continuation';
  return {
    kind,
    target: q.actionId,
    blocked22b: q.actionId === 564,
    initialHits: continuing ? p.comboCount & 65535 : 0,
    initialDamage: continuing ? p.comboDamage & 65535 : 0,
    damage: 0,
    hits: 0,
    limit: continuing ? q.realLimit : 0,
    spiritSpent: 0,
    meterSpent: 0,
    knockdown: false,
    closed: false,
    invalid: false,
    contacts: [] as { frame: number; actionId: number; damage: number; victimActionId: number }[],
    projectileSources: new Map<number, number>(),
    myonCommand: null as number | null,
  };
}

export type Combat = ReturnType<typeof initialCombat>;
export function defenseWord(
  state: BattleState,
  side: Side,
  word: number,
  data: BattleData,
  combat: Combat,
  advanceOptions = {},
) {
  if (combat.kind === 'rebound' && [560, 564].includes(state.players[1 - side].actionId)) {
    return remilia22bOpponent(state, side ? 0 : 1);
  }
  if (combat.kind === 'starter' && !combat.hits) return 0;
  return chooseDefense(state, side, word, TRUE_COMBO_DEFENDER, data, advanceOptions).word;
}

export function advanceCombat(
  state: BattleState,
  side: Side,
  word: number,
  data: BattleData,
  combat: Combat,
  advanceOptions = {},
  opponentWord?: number,
) {
  const other = opponentWord ?? defenseWord(state, side, word, data, combat, advanceOptions);
  const events: import('../../../battle/types.ts').EngineEvent[] = [];
  const next = advance(state, side ? other : word, side ? word : other, data, {
    ...advanceOptions,
    stats: { event: (event) => events.push(event) },
  });
  const p = state.players[side],
    q = state.players[1 - side],
    victim = next.players[1 - side];
  let sources = combat.projectileSources;
  combat.meterSpent += Math.max(0, next.players[side].hand.used.length - p.hand.used.length);
  for (const event of events) {
    if (event.side !== side) continue;
    if (event.kind === 'blockedContact' && event.actionId === 560) combat.blocked22b = true;
    if (event.kind === 'spiritSpent') {
      combat.spiritSpent += event.amount;
      if (
        p.characterId === 5 &&
        [410, 411, 412, 414, 415, 416, 560, 561].includes(event.actionId ?? -1)
      ) {
        combat.myonCommand = event.actionId ?? null;
      }
    }
    if (event.kind === 'spawn' && event.object) {
      const handle = event.spawner?.handle;
      const parent = handle === undefined ? null : state.objectManagers[side].slots[handle & 65535];
      const source =
        event.actionId ??
        (handle === undefined ? undefined : sources.get(handle)) ??
        (p.characterId === 5 && parent?.handle === handle && parent?.actionId === 899
          ? combat.myonCommand
          : null);
      if (source != null) {
        if (sources === combat.projectileSources) sources = new Map(sources);
        sources.set(event.object.handle, source);
      }
    }
    if (event.kind === 'comboReset' && (combat.hits || combat.initialHits)) combat.closed = true;
    if (event.kind !== 'comboHit') continue;
    if (
      combat.closed ||
      (!combat.hits &&
        ((combat.kind === 'crush' && !isCrushed(q.actionId)) ||
          (combat.kind === 'rebound' && (!combat.blocked22b || q.actionId !== 564)) ||
          (combat.kind === 'punish' && q.actionId !== combat.target)))
    )
      combat.invalid = true;
    combat.damage += event.amount;
    combat.hits += event.hits ?? 1;
    combat.limit = victim.realLimit;
    combat.contacts = [
      ...combat.contacts,
      {
        frame: next.frame,
        damage: event.amount,
        actionId: event.object
          ? (sources.get(event.object.handle) ?? event.actionId ?? p.actionId)
          : (event.actionId ?? p.actionId),
        victimActionId: event.victimActionId ?? q.actionId,
      },
    ];
  }
  combat.projectileSources = sources;
  if (
    next.players[side].hp < p.hp ||
    events.some((event) => event.side !== side && event.kind === 'comboHit')
  )
    combat.invalid = true;
  if (combat.hits || combat.initialHits) {
    combat.knockdown ||= isGroundedKnockdown(victim.actionId) || combat.limit >= 100;
    if (!isStunned(victim.actionId) && victim.hp > 0) combat.closed = true;
  } else if (
    (combat.kind === 'crush' && !isCrushed(victim.actionId)) ||
    (combat.kind === 'rebound' &&
      ((q.actionId === 564 && victim.actionId !== 564) ||
        (q.actionId === 560 && ![560, 564].includes(victim.actionId)))) ||
    (combat.kind === 'punish' && victim.actionId !== combat.target)
  )
    combat.closed = true;
  if (state.currentRound !== next.currentRound || next.matchState !== fighting)
    combat.closed = true;
  return { state: next, opponentWord: other };
}

// 普通起手至少要打出两击；从已有局面接手时，一次新增命中即可满足命中数要求。
export function verifiedCombat(combat: Combat) {
  return !combat.invalid && combat.damage > 0 && combat.hits >= (combat.kind === 'starter' ? 2 : 1);
}

export function compareRoutes(a: Record<string, any>, b: Record<string, any>) {
  return (
    b.damage - a.damage ||
    a.meterSpent - b.meterSpent ||
    a.spiritSpent - b.spiritSpent ||
    Number(b.knockdown) - Number(a.knockdown) ||
    b.limit - a.limit ||
    (b.timingRobustness ?? 0) - (a.timingRobustness ?? 0) ||
    b.hits - a.hits
  );
}

function ids(cards: (number | { id: number })[]) {
  if (!Array.isArray(cards)) throw TypeError('Expected an array of card IDs');
  return cards.map((card) => integer(typeof card === 'number' ? card : card.id, 0, 999, 'card ID'));
}

export interface SearchOptions {
  snapshot?: BattleState | { state: BattleState; key?: { side: Side } };
  state?: BattleState;
  side?: Side;
  character?: number;
  dummy?: number;
  data?: BattleData;
  kind?: string;
  position?: string;
  deck?: (number | { id: number })[];
  hand?: (number | { id: number })[];
  skills?: boolean | [number, number][];
  spells?: boolean;
  effort?: string;
  maxLength?: number;
  maxTicks?: number;
  beam?: number;
  noPrune?: boolean;
  moves?: string[];
  offsets?: number[];
  airOffsets?: number[];
  movementOffsets?: number[];
  starter?: string;
  seeds?: string[];
  maxRoutes?: number;
  maxChecks?: number;
}
function restrictCards(cfg: Record<string, any>, p: PlayerState, options: SearchOptions) {
  const current = p.hand.cards.map((card: Record<string, any>) => card.id);
  const hand = options.hand === undefined ? current : ids(options.hand);
  const deck = options.deck === undefined ? null : ids(options.deck);
  const top = current[0];
  cfg.hand =
    options.spells !== false && top >= 200 && hand[0] === top && (!deck || deck.includes(top))
      ? [top]
      : [];
  cfg.useSkills = options.skills !== false;
  cfg.skills = equippedSkills(p);
}

function makeConfig(options: SearchOptions, state: BattleState, side: Side) {
  const effort = options.effort ?? 'quick';
  if (!Object.hasOwn(COMBO_SEARCH_EFFORT, effort))
    throw RangeError('Unknown Cleista effort ' + effort);
  const defaults = COMBO_SEARCH_EFFORT[effort as keyof typeof COMBO_SEARCH_EFFORT];
  const maxLength = integer(options.maxLength ?? 6, 1, 20, 'maxLength');
  const p = state.players[side],
    q = state.players[1 - side];
  const cfg: Record<string, any> = {
    character: p.characterId,
    dummy: q.characterId,
    px: p.positionX,
    dx: q.positionX,
    dy: q.positionY,
    counterHit: false,
    movement: true,
    starter: [],
    perMove: 2,
    depth: maxLength,
    offsets: delays(options.offsets ?? defaults.offsets, 'offsets'),
    airOffsets: delays(options.airOffsets ?? defaults.airOffsets, 'airOffsets'),
    movementOffsets: delays(options.movementOffsets ?? [], 'movementOffsets'),
    maxTicks: integer(
      options.maxTicks ?? defaults.maxTicks,
      1,
      Number.MAX_SAFE_INTEGER,
      'maxTicks',
    ),
    beam: integer(options.beam ?? defaults.beam, 1, 1000, 'beam'),
    noPrune: options.noPrune === true,
  };
  restrictCards(cfg, p, options);
  if (options.moves) cfg.moves = options.moves;
  return cfg;
}

// Cleista assumes an already stunned defender for a continuation. Crush and
// recovery anchors instead keep their original opening until the first hit.
// The vendored JavaScript constructor defaults the optional anchor to null.
type SearchConstructor = new (
  cfg: Record<string, any>,
  data: BattleData,
  options: object,
  routes: unknown[],
  anchor: { state: BattleState; attacker: Side },
) => InstanceType<typeof ComboSearch>;
class AnchoredSearch extends (ComboSearch as unknown as SearchConstructor) {
  readonly combat: Combat;
  constructor(cfg: any, data: BattleData, state: BattleState, side: Side, combat: Combat) {
    super(cfg, data, {}, [], { state, attacker: side });
    this.combat = combat;
  }

  stepFrom(state: BattleState, word: number) {
    const combat = this.combat;
    const p = state.players[this.side];
    const connected =
      (p.comboCount & 65535) > combat.initialHits &&
      (p.comboDamage & 65535) > combat.initialDamage &&
      isStunned(this.foe(state).actionId);
    const other = defenseWord(state, this.side, word, this.data, {
      ...combat,
      hits: Number(connected),
    });
    return advance(state, this.side ? other : word, this.side ? word : other, this.data, {});
  }

  tick(run: Parameters<InstanceType<typeof ComboSearch>['tick']>[0], word: number) {
    if (this.out) throw budgetExhausted;
    super.tick(run, word);
  }

  probe(run: Parameters<InstanceType<typeof ComboSearch>['tick']>[0], word: number) {
    if (this.out) throw budgetExhausted;
    return super.probe(run, word);
  }

  failed(run: Record<string, any>) {
    if (run.out < 2) return false;
    const id = this.foe(run.state).actionId;
    const p = this.me(run.state);
    if (this.combat.kind === 'continuation') return true;
    if (this.combat.kind === 'rebound') return id !== 560 && id !== 564;
    if (this.combat.kind === 'punish') return id !== this.combat.target;
    return this.combat.kind !== 'starter' || (p.comboCount & 65535) > 0;
  }

  root() {
    const root = super.root();
    if (this.combat.kind !== 'continuation') root.score = { hits: 0, damage: 0, limit: 0 };
    return root;
  }
}

const budgetExhausted = Symbol('Cleista tick budget exhausted');

export async function prepareCleistaSearch(options: SearchOptions = {}) {
  const snapshot = options.snapshot ?? options.state;
  const side =
    options.side ?? (snapshot && 'key' in snapshot ? snapshot.key?.side : undefined) ?? 0;
  integer(side, 0, 1, 'attacker side');
  let state = snapshot && 'state' in snapshot ? snapshot.state : snapshot;
  if (state && (!Array.isArray(state.players) || state.players.length !== 2)) {
    throw TypeError('Expected a restored battle snapshot');
  }
  const charId = state?.players[side].characterId ?? options.character ?? 5;
  const opponent = state?.players[1 - side].characterId ?? options.dummy ?? 5;
  const data = options.data ?? (await loadMatchData(charId, opponent));
  if (!state) {
    if (side !== 0) throw RangeError('Fresh training positions put the attacker on side 0');
    if (
      options.position !== undefined &&
      !Object.hasOwn(COMBO_SEARCH_POSITIONS, options.position)
    ) {
      throw RangeError('Unknown training position ' + options.position);
    }
    const deck = options.deck === undefined ? [] : ids(options.deck);
    const hand = options.hand === undefined ? null : ids(options.hand);
    if (
      hand &&
      (hand.length > 5 ||
        (options.deck !== undefined &&
          hand.some(
            (id) =>
              hand.filter((card) => card === id).length > deck.filter((card) => card === id).length,
          )))
    ) {
      throw RangeError('Training hand exceeds the deck or five card slots');
    }
    const ctx = {
      data,
      step: {},
      setup: { p1: { character: charId, deck }, p2: { character: opponent } },
    };
    const finder = new ComboFinder(
      { ...options, starter: '', spells: options.spells === true },
      ctx,
      { check: 0 },
    );
    if (Array.isArray(options.skills) && options.deck !== undefined) {
      const slots = finder.cfg.skills.length;
      if (
        options.skills.some(
          ([variant, level]: [number, number], slot: number) =>
            level > 0 && variant > 0 && !deck.includes(100 + slot + slots * variant),
        )
      )
        throw RangeError('Training skill is outside the supplied deck');
    }
    const cfg: Record<string, any> = {
      ...finder.cfg,
      ...(Array.isArray(options.skills) && { skills: options.skills }),
      ...(hand && { hand }),
    };
    state = TrialSession.forTrial(makeTrial(trialDoc(cfg, '5a', null)), data, {}).trialDemoStart()!
      .state;
  }
  if (
    !state ||
    state.matchState !== fighting ||
    state.players.some((p: PlayerState) => p.hp <= 0)
  ) {
    throw RangeError('Cleista needs a live fighting state');
  }
  const cfg = makeConfig(options, state, side);
  const kind = options.kind ?? openingKind(state, side, !!snapshot);
  if (!['starter', 'crush', 'continuation', 'rebound', 'punish'].includes(kind))
    throw RangeError('Unknown opening kind');
  return { state: copy(state), data, side, cfg, kind };
}

export function playCleistaRoute(
  prepared: Awaited<ReturnType<typeof prepareCleistaSearch>>,
  route: string,
  { maxFrames = 420 } = {},
) {
  const { state: initial, data, side, cfg, kind } = prepared;
  const steps = parseCleistaRoute(
    route,
    cfg.character,
    candidates(cfg).map((move) => move.name),
  );
  const expected = routeString(steps, true);
  const trial = makeTrial(trialDoc(cfg, expected, null));
  const player = new RoutePlayer({ ...trial, demo: null });
  let state = initial;
  const combat = initialCombat(initial, side, kind);
  const words: number[] = [],
    defenderWords: number[] = [],
    entries = [];
  const tick = (word: number) => {
    const next = advanceCombat(state, side, word, data, combat);
    words.push(word);
    defenderWords.push(next.opponentWord);
    state = next.state;
  };
  const probe = (word: number) => {
    const other = defenseWord(state, side, word, data, combat);
    return advance(state, side ? other : word, side ? word : other, data, {}).players[side];
  };
  Object.assign(player, { probe });
  while (!player.done && !combat.closed && !combat.invalid && words.length < maxFrames) {
    const oldMove = player.move;
    tick(player.word(state.players[side], state));
    player.observe(state.players[side]);
    if (player.move > oldMove)
      entries.push({ actionId: state.players[side].actionId, frame: words.length });
  }
  const complete = player.done;
  while (complete && !combat.closed && !combat.invalid && words.length < maxFrames) tick(0);
  const finalMove = steps.at(-1),
    finalEntry = entries.at(-1);
  const finisherHit =
    finalEntry &&
    combat.contacts.some(
      (hit) =>
        hit.damage > 0 &&
        hit.frame >= initial.frame + finalEntry.frame &&
        finalMove!.actions.includes(hit.actionId),
    );
  const { projectileSources, myonCommand, ...result } = combat;
  return {
    ...result,
    expected,
    steps,
    words,
    defenderWords,
    entries,
    complete,
    verified: complete && combat.closed && finisherHit && verifiedCombat(combat),
  };
}

export async function searchCleistaCombos(options: SearchOptions = {}) {
  const prepared = await prepareCleistaSearch(options);
  const { state, side, cfg, data, kind } = prepared;
  const combat = initialCombat(state, side, kind);
  const search = new AnchoredSearch(cfg, data, state, side, combat);
  const starter = options.starter
    ? parseCleistaRoute(
        options.starter,
        cfg.character,
        search.cands.map((move) => move.name),
      )
    : [];
  if (starter.length > cfg.depth) throw RangeError('Starter exceeds maxLength');
  if (starter.length) {
    search.force(starter);
    cfg.depth -= starter.length;
  }
  const seeds = (options.seeds ?? []).map((route: string) =>
    parseCleistaRoute(
      route,
      cfg.character,
      search.cands.map((move) => move.name),
    ),
  );
  search.seed(seeds.filter((seed: unknown[]) => seed.length <= cfg.depth + starter.length));
  try {
    for (const _ of search.run()) {
      /* consume the synchronous vendored search */
    }
  } catch (error) {
    if (error !== budgetExhausted) throw error;
  }

  const maxRoutes = integer(options.maxRoutes ?? 8, 1, 1000, 'maxRoutes');
  const maxChecks = integer(options.maxChecks ?? maxRoutes * 4, 1, 4000, 'maxChecks');
  const exactStarterDelay = String(options.starter ?? '')
    .split(/[\s,>→]+/)
    .filter(Boolean)
    .map((token) => token.includes(':'));
  const found = [...search.found.values()]
    .filter(
      (row) =>
        row.steps.length <= cfg.depth + starter.length &&
        starter.every(
          (step, i) =>
            row.steps[i]?.name === step.name &&
            (!exactStarterDelay[i] || row.steps[i].delay === step.delay),
        ) &&
        row.final.damage > combat.initialDamage,
    )
    .sort(
      (a, b) => b.final.damage - a.final.damage || b.final.hits - a.final.hits || a.ticks - b.ticks,
    );
  const candidatesByRoute = new Map(found.slice(0, maxChecks).map((row) => [row.route, row]));
  const seedRoutes = new Set();
  for (const seed of seeds) {
    const expected = routeString(seed, true);
    if (
      seed.length <= cfg.depth + starter.length &&
      starter.every(
        (step, i) =>
          seed[i]?.name === step.name && (!exactStarterDelay[i] || seed[i].delay === step.delay),
      )
    ) {
      seedRoutes.add(expected);
      if (!candidatesByRoute.has(expected)) candidatesByRoute.set(expected, null);
    }
  }
  const routes = [];
  let verificationTicks = 0;
  for (const [expected, row] of candidatesByRoute) {
    const replayed = playCleistaRoute(prepared, expected);
    verificationTicks += replayed.words.length;
    if (
      !replayed.verified ||
      (row &&
        !seedRoutes.has(expected) &&
        (replayed.damage !== row.final.damage - combat.initialDamage ||
          replayed.hits !== row.final.hits - combat.initialHits))
    ) {
      continue;
    }
    let successfulShifts = 0,
      testedShifts = 0;
    for (let i = kind === 'starter' ? 1 : 0; i < replayed.steps.length; i++) {
      for (const shift of [-1, 1]) {
        if (replayed.steps[i].delay + shift < 0 || replayed.steps[i].delay + shift > 600) continue;
        const shifted = replayed.steps.map((step, j) =>
          j === i ? { ...step, delay: step.delay + shift } : step,
        );
        const check = playCleistaRoute(prepared, routeString(shifted, true));
        verificationTicks += check.words.length;
        testedShifts++;
        successfulShifts += Number(
          check.verified && check.damage === replayed.damage && check.hits === replayed.hits,
        );
      }
    }
    routes.push({
      ...replayed,
      timingRobustness: testedShifts ? successfulShifts / testedShifts : 1,
    });
  }
  cfg.depth += starter.length;
  routes.sort(compareRoutes);
  return {
    ...prepared,
    routes: routes.slice(0, maxRoutes),
    verifiedSeeds: routes.filter((route) => seedRoutes.has(route.expected)),
    ticks: search.totalTicks,
    verificationTicks,
    truncated: search.out,
    starterTrace: search.forcedTrace,
  };
}
