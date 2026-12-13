/** Promotion criteria use pooled, unrounded counts. Percentages are for display. */
import contract from '../../contracts/scorecard.json' with { type: 'json' };

type GateKey = keyof typeof contract.gates;
type Counts = { n: number; d: number };
type CoachMetrics = Partial<
  Record<Exclude<GateKey, 'bo3' | 'roundPct' | 'damagePerRound'>, Counts>
>;
type MatchTotals = {
  wins?: number;
  rounds?: number;
  roundWins?: number;
  damageDealt?: number;
};

function gate(key: GateKey, numerator?: number, denominator?: number, scale = 100) {
  const { operator, threshold } = contract.gates[key];
  const counts = {
    operator,
    threshold,
    numerator: numerator ?? null,
    denominator: denominator ?? null,
  };
  if (
    numerator == null ||
    !denominator ||
    denominator < 0 ||
    !Number.isSafeInteger(numerator) ||
    !Number.isSafeInteger(denominator)
  )
    return { ...counts, actual: null, passed: null };
  // The products can exceed the safe integer range even for exact input counts.
  const scaled = BigInt(scale) * BigInt(numerator);
  const bound = BigInt(threshold) * BigInt(denominator);
  return {
    ...counts,
    actual: (scale * numerator) / denominator,
    passed: operator === '≤' ? scaled <= bound : scaled >= bound,
  };
}

export function evaluateScorecard(totals: MatchTotals, metrics: CoachMetrics) {
  const rate = (key: keyof CoachMetrics) => gate(key, metrics[key]?.n, metrics[key]?.d);
  const gates = {
    bo3: gate('bo3', totals.wins, 1, 1),
    roundPct: gate('roundPct', totals.roundWins, totals.rounds),
    damagePerRound: gate('damagePerRound', totals.damageDealt, totals.rounds, 1),
    offenseInitiation: rate('offenseInitiation'),
    multiConversion: rate('multiConversion'),
    passiveInputShare: rate('passiveInputShare'),
    midWhiffs: rate('midWhiffs'),
  } satisfies Record<GateKey, ReturnType<typeof gate>>;
  const checks = Object.values(gates);
  const met = checks.filter((check) => check.passed).length;
  const required = checks.length;
  const result = checks.some((check) => check.passed === null)
    ? 'PENDING'
    : met === required
      ? 'PASS'
      : 'FAIL';
  return { gateVersion: contract.gateVersion, gates, met, required, result };
}
