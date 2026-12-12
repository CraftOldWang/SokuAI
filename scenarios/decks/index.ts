import type { BattleState, BattleData } from '../../battle/types.ts';
import { advance, initializeReplay } from '../../battle/engine.ts';
import { type AdvanceOptions, replayStepper } from '../../battle/forecast/index.ts';
import { godDeck } from '../../battle/god-ai-decks.mjs';
import { MATCH_PHASE } from '../../battle/constants/common.ts';
import {
  MAINSTREAM_YOUMU_DECKS,
  getMainstreamOpponentDeck,
  getModernOpponentDeck,
  hasMainstreamOpponentDeck,
} from './catalog.ts';

const fighting = MATCH_PHASE.FIGHTING;
export const DEFAULT_DECKS = [
  [12, 12, 12, 14, 101, 101, 101, 108, 108, 108, 108, 202, 202, 202, 203, 203, 204, 204, 205, 205],
  [12, 12, 12, 12, 14, 14, 101, 101, 101, 108, 108, 108, 108, 201, 201, 203, 203, 203, 204, 204],
];

export * from './catalog.ts';

const godProfileSlots = 4;
export function mainstreamDeck(data: BattleData, char: number, index = 0) {
  return hasMainstreamOpponentDeck(char)
    ? getMainstreamOpponentDeck(char, index)
    : godDeck(data, char, index % godProfileSlots);
}

export type DeckOverride = number | string | number[];
export interface DeckConfig {
  p1Deck?: DeckOverride;
  p2Deck?: DeckOverride;
  p1DeckId?: number;
  p2DeckId?: number;
  modernDecks?: boolean;
}
type Opponent = { char?: number; humanBC?: boolean; type?: string; defaultDeck?: number };
export type DeckPolicy = 'default' | 'mainstream' | 'modern' | 'god' | 'empty';
export interface ScenarioSpec extends DeckConfig {
  deckPolicy: DeckPolicy;
  characters: readonly [number, number];
}
export function selectDecks(data: BattleData, spec: ScenarioSpec, rng: () => number = () => 0) {
  return spec.characters.map((char, i) => {
    const override = i ? (spec.p2Deck ?? spec.p2DeckId) : (spec.p1Deck ?? spec.p1DeckId);
    if (override !== undefined) return explicitDeck(data, override, char);
    switch (spec.deckPolicy) {
      case 'empty':
        return [];
      case 'default':
        return char === 5 ? [...DEFAULT_DECKS[i]] : defaultOpponentDeck(data, char);
      case 'modern':
        return getModernOpponentDeck(char, Math.floor(rng() * 3));
      case 'mainstream':
        return mainstreamDeck(data, char, Math.floor(rng() * 3));
      case 'god':
        return godDeck(data, char);
      default:
        throw Error('Unknown deck policy');
    }
  });
}
export function trainingDecks(
  data: BattleData,
  policy: DeckPolicy,
  opponent: Opponent,
  config: DeckConfig,
  rng: () => number,
  p1Char = 5,
  genericV3 = false,
) {
  const { p1Deck, p1DeckId, p2DeckId } = config;
  if (policy === 'empty') return [[], []];
  if (config.modernDecks || policy === 'modern') {
    if ([p1Deck, p1DeckId, p2DeckId, config.p2Deck].some((value) => value !== undefined))
      throw Error('Modern training deck overrides conflict');
    return [p1Char, opponent.char ?? 5].map((char) =>
      getModernOpponentDeck(char, Math.floor(rng() * 3)),
    );
  }
  if (p1Char !== 5 || genericV3) {
    const sample = (char: number) => mainstreamDeck(data, char, Math.floor(rng() * 3));
    const char = opponent.char ?? 5;
    return [
      p1Deck !== undefined || p1DeckId !== undefined
        ? explicitDeck(data, p1Deck ?? p1DeckId!, p1Char)
        : sample(p1Char),
      p2DeckId === undefined ? sample(char) : godDeck(data, char, p2DeckId),
    ];
  }
  if (
    policy === 'default' &&
    !opponent.humanBC &&
    p1DeckId === undefined &&
    p2DeckId === undefined
  ) {
    return p1Deck === undefined ? DEFAULT_DECKS : [explicitDeck(data, p1Deck, 5), DEFAULT_DECKS[1]];
  }
  const sample = () => MAINSTREAM_YOUMU_DECKS[Math.floor(rng() * MAINSTREAM_YOUMU_DECKS.length)];
  const mainstream = policy === 'mainstream';
  const playerDeck =
    p1Deck !== undefined
      ? explicitDeck(data, p1Deck, p1Char)
      : mainstream && p1DeckId === undefined
        ? sample()
        : godDeck(data, p1Char, p1DeckId);
  return [
    playerDeck,
    opponent.humanBC && p2DeckId === undefined
      ? defaultOpponentDeck(data, opponent.char ?? 5)
      : mainstream && opponent.type === 'neural' && p2DeckId === undefined
        ? sample()
        : godDeck(data, opponent.char ?? 5, p2DeckId ?? opponent.defaultDeck),
  ];
}

// Both deck overrides accept a character's God AI slot or twenty card IDs (CSV or JSON).
function explicitDeck(data: BattleData, value: DeckOverride, char: number): number[] {
  if (typeof value === 'number') return godDeck(data, char, value);
  if (typeof value === 'string') value = value.trim();
  if (!Array.isArray(value) && /^\d+$/.test(String(value)))
    return godDeck(data, char, Number(value));
  const cards: unknown = Array.isArray(value)
    ? value
    : value.startsWith('[')
      ? JSON.parse(value)
      : value.split(',').map((id) => (/^\d+$/.test(id.trim()) ? Number(id) : NaN));
  if (
    !Array.isArray(cards) ||
    cards.length !== 20 ||
    cards.some(
      (id) =>
        !Number.isInteger(id) ||
        !(data.cardTable?.('common')?.has(id) || data.cardTable?.(char)?.has(id)) ||
        cards.filter((card) => card === id).length > 4,
    )
  ) {
    throw Error('Expected a deck slot or 20 valid card IDs (at most four copies each)');
  }
  return cards.slice();
}

// A replay snapshot can have already paid/discarded cards. Every visible card
// must still fit in the original audited 20-card deck, in its original seat.
export function verifySnapshotDecks(data: BattleData, state: BattleState, decks: number[][]) {
  if (!Array.isArray(decks) || decks.length !== 2)
    throw Error('Expected the original decks for both snapshot seats');
  return state.players.map((p, side) => {
    if (!Array.isArray(decks[side])) throw Error('Missing original snapshot deck');
    const deck = explicitDeck(data, decks[side], p.characterId),
      remaining = [...deck];
    // 按副本数从原始牌组逐张扣除快照中仍可见、已用和已毁的牌，可发现卡牌 ID 正确但数量超出的快照。
    for (const id of [
      ...p.deck,
      ...p.hand.cards.map((card) => card.id),
      ...p.hand.used,
      ...(p.destroyedCards ?? []),
    ]) {
      const index = remaining.indexOf(id);
      if (index < 0) throw Error('Snapshot cards disagree with their audited replay deck');
      remaining.splice(index, 1);
    }
    return deck;
  });
}

function defaultOpponentDeck(data: BattleData, char: number) {
  return hasMainstreamOpponentDeck(char) ? getMainstreamOpponentDeck(char) : godDeck(data, char);
}

export function evaluationDecks(
  data: BattleData,
  policy: {
    charId?: number;
    useDefaults?: boolean;
    deckPolicy: DeckPolicy;
    generic?: boolean;
  },
  { deck, p1Deck, p2Deck }: DeckConfig & { deck?: string },
  script: { charId: number; defaultDeck?: number } | null,
  neuralOpponent: { charId?: number } | null,
) {
  const p1Char = policy.charId ?? 5;
  const useDefaults = policy.useDefaults;
  const decks: (readonly number[])[] = script
    ? [godDeck(data, 5), godDeck(data, script.charId, script.defaultDeck)]
    : useDefaults
      ? [...DEFAULT_DECKS]
      : [[], []];

  const genericV3 = policy.generic;
  const mainstream = genericV3 || policy.deckPolicy === 'mainstream';
  if (mainstream && (script || deck === 'auto' || (genericV3 && deck === 'default'))) {
    decks[0] = deck === 'empty' ? [] : mainstreamDeck(data, p1Char);
    if (neuralOpponent) decks[1] = MAINSTREAM_YOUMU_DECKS[0];
  }
  if (p1Char !== 5 && decks[0].length) {
    decks[0] = mainstreamDeck(data, p1Char, 0);
    if (!script && (neuralOpponent?.charId ?? 5) === 5) decks[1] = MAINSTREAM_YOUMU_DECKS[0];
  }
  if (p1Deck !== undefined) decks[0] = explicitDeck(data, p1Deck, p1Char);
  const char = neuralOpponent?.charId ?? script?.charId ?? 5;
  if (char !== 5 && neuralOpponent && deck !== 'empty') decks[1] = defaultOpponentDeck(data, char);
  if (p2Deck !== undefined) decks[1] = explicitDeck(data, p2Deck, char);
  return decks;
}

export function startYoumuDeckMatch(
  data: BattleData,
  seed: number,
  advanceOptions: AdvanceOptions & { owned?: boolean } = {},
  oppCharId = 5,
  decks = DEFAULT_DECKS,
  p1Char = 5,
) {
  const [player1, player2] = decks.map((deck, i) => ({
    character: { id: i ? oppCharId : p1Char },
    deck,
    unknown: 1,
  }));
  let state = initializeReplay(
    { player1, player2, randomSeed: seed, stageId: 14, musicId: 43, postPlayer: 1 },
    data,
    {},
  );
  const step = advanceOptions.owned
    ? replayStepper(state, data, advanceOptions.stats, advanceOptions)
    : (p1: number, p2: number) => advance(state, p1, p2, data, advanceOptions);
  for (let i = 0; i < 900 && state.matchState !== fighting; i++) state = step(0, 0);
  if (state.matchState !== fighting) throw new Error('Match did not reach the fighting phase');
  return state;
}
