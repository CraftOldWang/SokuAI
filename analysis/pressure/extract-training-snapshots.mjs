// 链路六 · 从训练分区提取妖梦压制局面，按对手和局面类别生成训练快照池。
import { createHash } from 'node:crypto';
import { writeFile, rename } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  fighting,
  guard,
  zone,
  loadMatchData,
  observer,
  readReplay,
  walk,
} from './pressure-engine.mjs';
import {
  categories,
  defaultPool,
  manifestPath,
  pack,
  poolFormat,
  readPartition,
  top10,
} from './training-snapshot-pool.mjs';

const { persistentMyon, coverShots } = await import('../../ml/myon.mjs');
const { tkTrial } = await import('./tk-exam.mjs');
const rank = (id) =>
  createHash('sha256')
    .update('pressure-training/v1/' + id)
    .digest('hex');

async function extract() {
  const partition = await readPartition();
  const data = await loadMatchData(top10);
  const snapshots = [];
  const counts = {};
  for (const opponent of top10) {
    const count = (counts[opponent] = Object.fromEntries(categories.map((kind) => [kind, 0])));
    const ordered = partition.rows
      .filter((row) => row.oppId === opponent)
      .sort((a, b) => rank(a.id).localeCompare(rank(b.id)));
    // Visit one game per set before taking a second game from any set.
    const sets = [...Map.groupBy(ordered, (r) => r.set).values()];
    const rows = Array.from({ length: Math.max(...sets.map((s) => s.length)) }, (_, i) =>
      sets.flatMap((s) => (s[i] ? [s[i]] : [])),
    ).flat();
    for (const row of rows) {
      const needed = new Set(categories.filter((kind) => count[kind] < 5));
      if (!needed.size) break;
      const replay = await readReplay(resolve(dirname(fileURLToPath(manifestPath)), row.file), row);
      const obs = observer(data);
      let last = -Infinity;
      walk(replay, data, obs, (state) => {
        if (
          state.matchState !== fighting ||
          state.frame - last < 90 ||
          state.players.some((p) => p.hp < 800)
        )
          return;
        for (const side of [0, 1]) {
          const p = state.players[side],
            q = state.players[1 - side];
          if (p.characterId !== 5 || q.characterId !== opponent) continue;
          const history = obs.sides[side],
            contact = history.contacts.at(-1);
          const blocked = contact?.f === state.frame && guard(q.actionId);
          const candidates = [];
          if (blocked && q.actionId >= 159) candidates.push('wrong_block');
          if (
            history.command?.id === 412 &&
            persistentMyon(state, side)?.sequenceId === 5 &&
            coverShots(state, side).length
          )
            candidates.push('myon_2c_cover');
          if (blocked) candidates.push(zone(q.positionX) + '_guard');
          if (
            p.actionId <= 5 &&
            !p.hitstop &&
            !q.hitstop &&
            p.positionY === 0 &&
            q.positionY === 0 &&
            (q.actionId <= 5 || guard(q.actionId)) &&
            Math.abs(p.positionX - q.positionX) <= 90
          )
            candidates.push('tk_setup');
          const category = candidates.find((kind) => needed.has(kind));
          if (!category) continue;
          if (category === 'tk_setup') {
            // Branch without recording speculative contacts in the replay observer.
            globalThis.pressureTap = null;
            let trial;
            try {
              trial = tkTrial(data, { snapshot: state, side, horizon: 12 });
            } finally {
              globalThis.pressureTap = obs.tap;
            }
            // 要求快速低空 j.6A 的候选还要通过实际输入试跑。
            if (!trial.fast) continue;
          }
          const key = {
            opponent,
            set: row.set,
            replay: row.id,
            side,
            frame: state.frame,
            round: state.currentRound,
            category,
          };
          partition.check(key);
          snapshots.push(pack(key, state));
          count[category]++;
          needed.delete(category);
          last = state.frame;
          break;
        }
        return needed.size > 0;
      });
    }
    if (Object.values(count).some((n) => n !== 5))
      throw Error('Insufficient pressure starts: ' + JSON.stringify(count));
    console.log(opponent, count);
  }
  const path = fileURLToPath(defaultPool);
  await writeFile(path + '.partial', JSON.stringify({ format: poolFormat, counts, snapshots }));
  await rename(path + '.partial', path);
  console.log(
    snapshots.length +
      ' snapshots; excluded ' +
      partition.heldIds.size +
      ' replays from ' +
      partition.sets.size +
      ' sets',
  );
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await extract();
