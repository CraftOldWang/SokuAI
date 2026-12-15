/** 加载经换边复测的冻结规则。各对局独立维护行为计数和基底模型的循环状态。 */
import { readFile } from 'node:fs/promises';
import { RuleAgent, readTactic, type Tactic } from '../agents/scripted/rules.ts';
import { decodeMacroModel } from '../agents/neural/loader.ts';
import { inputPath, readJson, sha256 } from '../scenarios/snapshots/provenance.ts';

export type TacticScore = {
  seed: number;
  games: number;
  wins: number;
  winsBySide: [number, number];
  controlWins: number | null;
};
export type FrozenTactic = {
  kind: 'tactic-v1';
  tactic: Tactic;
  hash: string;
  targetHash: string;
  targetTemperature: number;
  unmaskPrimary?: boolean;
  base: { path: string; hash: string } | null;
  development: TacticScore;
  validation: TacticScore;
};

export function checkTactic(doc: FrozenTactic) {
  const spec = readTactic(doc.tactic);
  if (
    doc.kind !== 'tactic-v1' ||
    !spec.rules.length ||
    sha256(JSON.stringify(spec)) !== doc.hash ||
    !/^[0-9a-f]{64}$/.test(doc.targetHash) ||
    !Number.isFinite(doc.targetTemperature) ||
    doc.targetTemperature < 0 ||
    (doc.base !== null &&
      (spec.charId !== 5 ||
        !doc.base?.path?.endsWith('.json') ||
        !/^[0-9a-f]{64}$/.test(doc.base.hash)))
  )
    throw Error('Invalid frozen tactic or digest');
  const { development: d, validation: v } = doc;
  for (const s of [d, v]) {
    if (
      !Number.isSafeInteger(s.seed) ||
      s.seed < 1 ||
      !Number.isSafeInteger(s.games) ||
      s.games < 2 ||
      s.games % 2 ||
      s.seed + s.games / 2 > 0x100000000 ||
      !Array.isArray(s.winsBySide) ||
      s.winsBySide.length !== 2 ||
      !s.winsBySide.every((x) => Number.isInteger(x) && x >= 0 && x <= s.games / 2) ||
      s.wins < 1 ||
      s.wins !== s.winsBySide[0] + s.winsBySide[1] ||
      (doc.base
        ? s.controlWins === null ||
          !Number.isInteger(s.controlWins) ||
          s.controlWins < 0 ||
          s.controlWins > s.wins
        : s.controlWins !== null)
    )
      throw Error('Invalid or unsuccessful paired evaluation');
  }
  if (Math.max(d.seed, v.seed) < Math.min(d.seed + d.games / 2, v.seed + v.games / 2))
    throw Error('Overlapping development and validation seeds');
  if (
    v.games < 4 ||
    v.wins * 2 < v.games ||
    v.winsBySide.includes(0) ||
    (v.controlWins !== null && v.controlWins >= v.wins)
  )
    throw Error(
      'Tactic must win on both sides, win at least half and improve on any control in validation',
    );
  return spec;
}

export async function loadFrozenTactic(path: string) {
  const doc = await readJson<FrozenTactic>(path);
  const spec = checkTactic(doc);
  const bytes = doc.base ? await readFile(inputPath(doc.base.path)) : null;
  if (bytes && sha256(bytes) !== doc.base!.hash) throw Error('Changed tactic base');
  const base = bytes ? decodeMacroModel(JSON.parse(bytes.toString('utf8'))) : null;
  return () => ({ charId: spec.charId, opponent: new RuleAgent(spec, base?.fork(), true) });
}
