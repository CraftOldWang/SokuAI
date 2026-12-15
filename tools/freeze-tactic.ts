/** 对齐同一目标的完整 BO3。用独立种子复测单个候选，混合脚本要超过无干预的基底。 */
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { selectTactics } from '../agents/scripted/rules.ts';
import { inputPath, sha256 } from '../scenarios/snapshots/provenance.ts';
import { checkTactic, type FrozenTactic, type TacticScore } from '../env/tactics.ts';

type Trial = {
  name: string;
  hash: string;
  charId: number;
  rows: { seed: number; side: number; score: number[]; outcome: string }[];
};
type Report = {
  cfg: {
    target: string;
    hash: string;
    base: string | null;
    baseHash: string | null;
    scripts: string;
    scriptHash: string;
    only?: string;
    unmaskPrimary?: boolean;
    characters?: string;
    games: number;
    seed: number;
    temp: number;
    cap: number;
  };
  results: Trial[];
};

function verified(path: string, expected: string | null) {
  const data = readFileSync(inputPath(path));
  if (sha256(data) !== expected) throw Error('Input changed: ' + path);
  return data;
}

function assess(report: Report, name: string, validation: boolean) {
  const { cfg, results } = report;
  const specs = selectTactics(
    JSON.parse(verified(cfg.scripts, cfg.scriptHash).toString('utf8')),
    cfg.only,
    !!cfg.base,
    cfg.characters,
  );
  if (
    !Number.isSafeInteger(cfg.games) ||
    cfg.games < 2 ||
    cfg.games % 2 ||
    !Number.isSafeInteger(cfg.seed) ||
    cfg.seed < 1 ||
    cfg.seed + cfg.games / 2 > 0x100000000 ||
    specs.length !== results.length ||
    (validation && specs.length !== (cfg.base ? 2 : 1)) ||
    new Set(specs.map((x) => x.name)).size !== specs.length ||
    new Set(results.map((x) => x.name)).size !== results.length
  )
    throw Error('Expected a complete paired report and a single validation candidate');
  const score = (label: string) => {
    const row = results.find((x) => x.name === label),
      spec = specs.find((x) => x.name === label);
    if (
      !row ||
      !spec ||
      row.hash !== sha256(JSON.stringify(spec)) ||
      row.charId !== spec.charId ||
      row.rows.length !== cfg.games
    )
      throw Error('Missing or changed trial: ' + label);
    const sides: [number, number] = [0, 0];
    for (const [i, r] of row.rows.entries()) {
      const side = i % 2 === 0 ? 1 : 0,
        win = r.outcome === 'win';
      const complete =
        r.outcome === 'draw'
          ? r.score[0] === 2 && r.score[1] === 2
          : (win || r.outcome === 'loss') &&
            r.score[win ? 0 : 1] === 2 &&
            [0, 1].includes(r.score[win ? 1 : 0]);
      if (
        r.seed !== cfg.seed + Math.floor(i / 2) ||
        r.side !== side ||
        r.score.length !== 2 ||
        !complete
      )
        throw Error('Missing, truncated or unpaired BO3: ' + label);
      if (win) sides[side]++;
    }
    return { spec, hash: row.hash, sides, wins: sides[0] + sides[1] };
  };
  const candidate = score(name);
  const summary: TacticScore = {
    seed: cfg.seed,
    games: cfg.games,
    wins: candidate.wins,
    winsBySide: candidate.sides,
    controlWins: cfg.base ? score('control').wins : null,
  };
  return { candidate, summary };
}

export function qualify(dev: Report, validation: Report, name: string): FrozenTactic {
  const a = assess(dev, name, false),
    b = assess(validation, name, true),
    cfg = dev.cfg;
  if (
    a.candidate.hash !== b.candidate.hash ||
    !!cfg.unmaskPrimary !== !!validation.cfg.unmaskPrimary ||
    (['hash', 'baseHash', 'temp', 'cap'] as const).some((k) => cfg[k] !== validation.cfg[k]) ||
    !!cfg.base !== !!validation.cfg.base ||
    !!cfg.base !== !!cfg.baseHash
  )
    throw Error('Different scripts, targets, fallback or match settings');
  verified(cfg.target, cfg.hash);
  if (cfg.base) verified(cfg.base, cfg.baseHash);
  const doc: FrozenTactic = {
    kind: 'tactic-v1',
    tactic: a.candidate.spec,
    hash: a.candidate.hash,
    targetHash: cfg.hash,
    targetTemperature: cfg.temp,
    ...(cfg.unmaskPrimary ? { unmaskPrimary: true } : {}),
    base: cfg.base ? { path: cfg.base, hash: cfg.baseHash! } : null,
    development: a.summary,
    validation: b.summary,
  };
  checkTactic(doc);
  return doc;
}

if (import.meta.main) {
  const { values: v } = parseArgs({
    options: {
      dev: { type: 'string' },
      validation: { type: 'string' },
      name: { type: 'string' },
      out: { type: 'string' },
    },
  });
  if (!v.dev || !v.validation || !v.name || !v.out?.endsWith('.tactic.json'))
    throw Error(
      'Expected --dev results.json --validation results.json --name NAME --out NAME.tactic.json',
    );
  const read = (path: string): Report => JSON.parse(readFileSync(inputPath(path), 'utf8'));
  const doc = qualify(read(v.dev), read(v.validation), v.name);
  writeFileSync(v.out, JSON.stringify(doc, null, 2) + '\n', { flag: 'wx' });
  console.log(v.name, doc.development, doc.validation);
}
