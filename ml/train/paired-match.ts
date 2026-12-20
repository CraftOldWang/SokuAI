import { loadMatchData } from '../../battle/engine.ts';
import { episodeRng } from '../../env/reset/sampler.ts';
import { Episode } from '../../env/episode.ts';
import { buildFrozenOpponent } from '../../env/opponents.ts';
import { youmuMatchScenario } from '../../scenarios/decks/index.ts';
import { inputPath } from '../../scenarios/snapshots/provenance.ts';
import { matchOutcome } from '../../env/outcome.ts';

// Recreate the same three streams for both seats of a pair.
export function pairedStreams(pair: number) {
  return {
    match: Math.floor(episodeRng(pair, 'admission/match')() * 2 ** 32),
    candidate: episodeRng(pair, 'admission/candidate'),
    target: episodeRng(pair, 'admission/target'),
  };
}

export async function pairedMatches(
  candidate: string,
  target: string,
  char: number,
  seed: number,
  pairs: number,
  planner: 'static' | 'forecast',
  horizon = 65000,
) {
  const data = await loadMatchData([...new Set([char, 5])]);
  const rows = [];
  for (let i = 0; i < pairs; i++)
    for (const side of [0, 1] as const) {
      const streams = pairedStreams(seed + i);
      const options = { opponentPlannerMode: planner, youmuPlannerMode: 'static' as const };
      const a = await buildFrozenOpponent(inputPath(candidate), {
        ...options,
        rng: streams.candidate,
        temperature: 0.6,
      });
      const b = await buildFrozenOpponent(inputPath(target), {
        ...options,
        rng: streams.target,
        temperature: 0.55,
      });
      if (a.charId !== char || b.charId !== 5) throw Error('Unexpected paired actor');
      const env = new Episode({
        data,
        opponent: b.opponent,
        horizon,
        autoReset: false,
        retainFrames: false,
      });
      const scenario = youmuMatchScenario('mainstream', true, side ? char : 5, side ? 5 : char);
      env.reset({ kind: 'match', seed: streams.match, side, scenario });
      a.opponent.reset({ data, side, charId: char, seed: streams.match });
      for (;;) {
        const step = env.step(a.opponent.step(env.view));
        if (!step.finalObservation) continue;
        const p = step.finalObservation.players;
        rows.push({
          seed: seed + i,
          side,
          outcome: matchOutcome(
            step.truncated,
            p[side].roundsWon - p[1 - side].roundsWon,
            p.every((v) => v.hp <= 0),
          ),
        });
        break;
      }
    }
  return rows;
}
if (import.meta.main) {
  const [a, b, id, seed, n, mode] = process.argv.slice(2);
  if (mode !== 'forecast' && mode !== 'static') throw Error('Invalid planner');
  console.log(JSON.stringify(await pairedMatches(a, b, Number(id), Number(seed), Number(n), mode)));
}
