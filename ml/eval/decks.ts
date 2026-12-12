import type { BattleData } from '../../battle/types.ts';
import {
  evaluationDecks as evaluate,
  selectDecks,
  youmuMatchScenario,
} from '../../scenarios/decks/index.ts';
import {
  GENERIC_MACRO_V3_SCHEMA,
  MACRO_V3_SCHEMA,
  MACRO_V4_SCHEMA,
  MACRO_V5_SCHEMA,
} from '../../features/frame.ts';
import type { DeckPolicy, ScenarioSpec } from '../../scenarios/decks/index.ts';

export function evaluationDecks(
  data: BattleData,
  policy: {
    charId?: number;
    featureVersion?: number;
    arch?: string;
    deckPolicy?: DeckPolicy;
    macroSchema?: string;
    source?: unknown;
  },
  config: Parameters<typeof evaluate>[2] & { mode?: string; deckPolicy?: DeckPolicy },
  ...args: Parameters<typeof evaluate> extends [unknown, unknown, unknown, ...infer Rest]
    ? Rest
    : never
) {
  const { deck, mode } = config;
  const explicit = config.deckPolicy ?? policy.deckPolicy;
  if (
    (explicit || policy.source) &&
    deck === 'auto' &&
    !args[0] &&
    (policy.charId ?? 5) === 5 &&
    (args[1]?.charId ?? 5) === 5
  ) {
    const chosen = explicit ?? 'mainstream';
    const scenario: ScenarioSpec =
      chosen === 'empty'
        ? { characters: [5, 5] as const, deckPolicy: chosen }
        : youmuMatchScenario(chosen, !!args[1]);
    return selectDecks(data, {
      ...scenario,
      p1Deck: config.p1Deck ?? scenario.p1Deck,
      p2Deck: config.p2Deck ?? scenario.p2Deck,
    });
  }
  const useDefaults =
    deck === 'default' ||
    (deck === 'auto' &&
      (mode === 'full-match' || policy.arch === 'gru_macro' || (policy.featureVersion ?? 0) >= 2));
  return evaluate(
    data,
    {
      charId: policy.charId,
      useDefaults,
      deckPolicy:
        explicit ??
        (policy.source ||
        (policy.featureVersion ?? 0) >= 3 ||
        [MACRO_V3_SCHEMA, MACRO_V4_SCHEMA, MACRO_V5_SCHEMA].includes(policy.macroSchema ?? '')
          ? 'mainstream'
          : 'default'),
      generic: policy.macroSchema === GENERIC_MACRO_V3_SCHEMA,
    },
    config,
    ...args,
  );
}
