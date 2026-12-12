export {
  DEFAULT_DECKS,
  MAINSTREAM_YOUMU_DECKS,
  mainstreamDeck,
  verifySnapshotDecks,
  startYoumuDeckMatch,
} from '../scenarios/decks/index.ts';
import { trainingDecks as train, evaluationDecks as evaluate } from '../scenarios/decks/index.ts';
import {
  GENERIC_MACRO_V3_SCHEMA,
  MACRO_V3_ENV_DIM,
  MACRO_V4_ENV_DIM,
  MACRO_V5_ENV_DIM,
} from './features.mjs';

function legacyPolicy(width) {
  return [MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM].includes(width)
    ? 'mainstream'
    : width === 71
      ? 'default'
      : 'god';
}
export function trainingDecks(data, envDim, ...args) {
  return train(data, legacyPolicy(envDim), ...args);
}
export function evaluationDecks(data, policy, config, ...args) {
  const { deck, mode } = config;
  const useDefaults =
    deck === 'default' ||
    (deck === 'auto' &&
      (mode === 'full-match' || policy.arch === 'gru_macro' || policy.featureVersion >= 2));
  return evaluate(
    data,
    {
      charId: policy.charId,
      useDefaults,
      deckPolicy: legacyPolicy(policy.envDim),
      generic: policy.macroSchema === GENERIC_MACRO_V3_SCHEMA,
    },
    config,
    ...args,
  );
}
