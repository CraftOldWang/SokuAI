import { advance } from '../battle/engine.mjs';
import { replayStepper } from '../battle/advance-frame.mjs';
import { godDeck } from '../battle/god-ai-decks.mjs';
import { GENERIC_MACRO_V3_SCHEMA, MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM } from './features.mjs';
import { MAINSTREAM_YOUMU_DECKS, getMainstreamOpponentDeck, hasMainstreamOpponentDeck } from './opponent-decks.mjs';
import { Ha as fighting, Ma as initializeReplay } from '../battle/game-rules.mjs';

export const DEFAULT_DECKS = [
  [12, 12, 12, 14, 101, 101, 101, 108, 108, 108, 108, 202, 202, 202, 203, 203, 204, 204, 205, 205],
  [12, 12, 12, 12, 14, 14, 101, 101, 101, 108, 108, 108, 108, 201, 201, 203, 203, 203, 204, 204],
];

export { MAINSTREAM_YOUMU_DECKS };

const godProfileSlots = 4;
export function mainstreamDeck(data, char, index = 0) {
  return hasMainstreamOpponentDeck(char) ? getMainstreamOpponentDeck(char, index) :
    godDeck(data, char, index % godProfileSlots);
}

export function trainingDecks(data, envDim, opponent, config, rng, p1Char=5, genericV3=false) {
  const {p1Deck, p1DeckId, p2DeckId} = config;
  if (p1Char !== 5 || genericV3) {
    const sample = char => mainstreamDeck(data, char, Math.floor(rng() * 3));
    const char = opponent.char ?? 5;
    return [p1Deck !== undefined || p1DeckId !== undefined ? explicitDeck(data, p1Deck ?? p1DeckId, p1Char) : sample(p1Char),
      p2DeckId === undefined ? sample(char) : godDeck(data, char, p2DeckId)];
  }
  if (envDim === 71 && !opponent.humanBC && p1DeckId === undefined && p2DeckId === undefined) {
    return p1Deck === undefined ? DEFAULT_DECKS : [explicitDeck(data, p1Deck, 5), DEFAULT_DECKS[1]];
  }
  const sample = () => MAINSTREAM_YOUMU_DECKS[Math.floor(rng() * MAINSTREAM_YOUMU_DECKS.length)];
  const mainstream = [MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM].includes(envDim);
  const playerDeck = p1Deck !== undefined ? explicitDeck(data, p1Deck, p1Char) :
    mainstream && p1DeckId === undefined ? sample() : godDeck(data, p1Char, p1DeckId);
  return [
    playerDeck,
    opponent.humanBC && p2DeckId === undefined ? defaultOpponentDeck(data, opponent.char) :
    mainstream && opponent.type === 'neural' && p2DeckId === undefined ? sample() :
      godDeck(data, opponent.char ?? 5, p2DeckId ?? opponent.defaultDeck),
  ];
}

// Both deck overrides accept a character's God AI slot or twenty card IDs (CSV or JSON).
function explicitDeck(data, value, char) {
  if (typeof value === 'string') value = value.trim();
  if (!Array.isArray(value) && /^\d+$/.test(value)) return godDeck(data, char, Number(value));
  const cards = Array.isArray(value) ? value : value.startsWith('[') ? JSON.parse(value) :
    value.split(',').map(id => /^\d+$/.test(id.trim()) ? Number(id) : NaN);
  if (!Array.isArray(cards) || cards.length !== 20 || cards.some(id => !Number.isInteger(id) ||
      !(data.cardTable('common').has(id) || data.cardTable(char).has(id)) || cards.filter(card => card === id).length > 4)) {
    throw Error('Expected a deck slot or 20 valid card IDs (at most four copies each)');
  }
  return cards;
}

function defaultOpponentDeck(data, char) {
  return hasMainstreamOpponentDeck(char) ? getMainstreamOpponentDeck(char) : godDeck(data, char);
}

export function evaluationDecks(data, policy, {deck, p1Deck, p2Deck, mode}, script, neuralOpponent) {
  const p1Char = policy.charId ?? 5;
  const useDefaults = script || deck === 'default' || deck === 'auto' &&
    (mode === 'full-match' || policy.arch === 'gru_macro' || policy.featureVersion >= 2);
  const decks = script ? [godDeck(data, 5), godDeck(data, script.charId, script.defaultDeck)] :
    useDefaults ? [...DEFAULT_DECKS] : [[], []];
  const genericV3 = policy.macroSchema === GENERIC_MACRO_V3_SCHEMA;
  const mainstream = genericV3 || [MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM].includes(policy.envDim);
  if (mainstream && (script || deck === 'auto' || genericV3 && deck === 'default')) {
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

export function startYoumuDeckMatch(data, seed, advanceOptions = {}, oppCharId = 5, decks = DEFAULT_DECKS, p1Char = 5) {
  const [player1, player2] = decks.map((deck, i) => ({ character: { id: i ? oppCharId : p1Char }, deck, unknown: 1 }));
  let state = initializeReplay({ player1, player2, randomSeed: seed, stageId: 14, musicId: 43, postPlayer: 1 }, data, {});
  const step = advanceOptions.owned
    ? replayStepper(state, data, advanceOptions.stats, advanceOptions)
    : (p1, p2) => advance(state, p1, p2, data, advanceOptions);
  for (let i = 0; i < 900 && state.matchState !== fighting; i++) state = step(0, 0);
  if (state.matchState !== fighting) throw new Error('Match did not reach the fighting phase');
  return state;
}
