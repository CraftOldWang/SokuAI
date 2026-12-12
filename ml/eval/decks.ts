import type { BattleData } from '../../battle/types.ts';
import { evaluationDecks as evaluate } from '../../scenarios/decks/index.ts';
import {
  GENERIC_MACRO_V3_SCHEMA,
  MACRO_V3_ENV_DIM,
  MACRO_V4_ENV_DIM,
  MACRO_V5_ENV_DIM,
} from '../../features/frame.ts';

function legacyPolicy(width: number) {
  return [MACRO_V3_ENV_DIM, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM].includes(width)
    ? 'mainstream'
    : width === 71
      ? 'default'
      : 'god';
}
export function evaluationDecks(
  data: BattleData,
  policy: {
    charId?: number;
    featureVersion?: number;
    arch?: string;
    envDim?: number;
    macroSchema?: string;
    source?: unknown;
  },
  config: Parameters<typeof evaluate>[2] & { mode?: string },
  ...args: Parameters<typeof evaluate> extends [unknown, unknown, unknown, ...infer Rest]
    ? Rest
    : never
) {
  const { deck, mode } = config;
  const useDefaults =
    deck === 'default' ||
    (deck === 'auto' &&
      (mode === 'full-match' || policy.arch === 'gru_macro' || (policy.featureVersion ?? 0) >= 2));
  return evaluate(
    data,
    {
      charId: policy.charId,
      useDefaults,
      deckPolicy: policy.source ? 'mainstream' : legacyPolicy(policy.envDim ?? 0),
      generic: policy.macroSchema === GENERIC_MACRO_V3_SCHEMA,
    },
    config,
    ...args,
  );
}
