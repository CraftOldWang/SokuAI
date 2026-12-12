import { createHash } from 'node:crypto';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pack, poolFormat, top10 } from '../../ml/datasets/snapshots/training-snapshot-pool.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { context, setAction } from '../../battle/queries/replay.ts';

export async function workerSnapshots(t) {
  const dir = await mkdtemp(join(tmpdir(), 'th123-worker-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const save = async (name, value) => {
    const path = join(dir, name);
    await writeFile(path, JSON.stringify(value));
    return path;
  };
  const data = await loadMatchData(top10);
  const hash = (value) => createHash('sha256').update(value).digest('hex');
  const bank = { pressure: [], specialist: [], combo: [], rival: [] };
  for (const [index, char] of top10.entries()) {
    for (const side of [0, 1]) {
      const replay = `match-${char}-${side}`;
      const characters = side ? [char, 5] : [5, char];
      const state = startMatch(data, characters[0], 7, 14, characters[1]);
      const key = {
        replay,
        set: replay,
        side,
        opponent: char,
        frame: state.frame,
        round: state.currentRound,
        category: 'mid_guard',
      };
      if (side === index % 2) bank.pressure.push(pack(key, state));
      if (char === 2 && side === 0) {
        for (const category of ['tech_catch', 'guard_crush', 'whiff_punish'])
          bank.specialist.push(pack({ ...key, category }, state));
        bank.rival.push(pack({ ...key, side: 1, opponent: 5 }, state));
      }
      if (char === 6 && side === 0) {
        for (const [category, action, seed] of [
          ['guard_crush_followup', 143, 0],
          ['remilia_22b_defense', 560, 101],
          ['remilia_564_punish', 564, 102],
        ]) {
          setAction(context(state, data, {}), state.players[1], action);
          const id = `v4-3-remilia-seed-${seed}`;
          (seed ? bank.specialist : bank.combo).push(
            pack(
              seed
                ? { ...key, set: id, replay: id, seed, category, sha256: hash(id) }
                : { ...key, category },
              state,
            ),
          );
        }
      }
    }
  }
  const paths = {};
  let rivalSha;
  for (const [kind, snapshots] of Object.entries(bank)) {
    const json = {
      format: poolFormat,
      snapshots,
      ...(kind === 'rival' ? { targetChar: 2, replayManifest: 'manifest.json' } : {}),
    };
    paths[kind] = await save(kind + '.json', json);
    if (kind === 'rival') rivalSha = hash(JSON.stringify(json));
  }
  return { dir, bank, paths, rivalSha };
}
