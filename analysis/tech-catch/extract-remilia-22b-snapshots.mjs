// 链路五 · 从模拟种子中筛选蕾米莉亚 22B 专项局面，将可复演的样本加入专项池。
import { inferenceModelPath } from '../../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { advance, loadMatchData } from '../../battle/engine.mjs';
import { Ha as fighting } from '../../battle/game-rules.mjs';
import { encodeReplay, playerMetadata, simulate } from '../../ml/export-replay.mjs';
import { loadModel } from '../../ml/policy-runtime.mjs';
import { evaluationDecks } from '../../ml/youmu-decks.mjs';
import {
  remilia22bOpponent,
  remiliaCategories as categories,
  specialistDrill,
} from '../../ml/specialist-drill.mjs';
import { output, readJson, readSplit, sha256 } from '../combo/split.mjs';
import { unpack, verifyOverlap } from '../combo/extract-combo-snapshots.mjs';
import { pack } from '../pressure/training-snapshot-pool.mjs';

const models = ['youmu_ppo_macro_v4_2_final', 'remilia_ppo_macro_v1_final'];
const paths = models.map((name) => resolve(output, '../..', inferenceModelPath(name)));
const args = {
  mode: 'full-match',
  deck: 'auto',
  maxFrames: 5400,
  temp: 0.7,
  btnTemp: 1,
  oppTemp: 0.5,
  oppBtnTemp: 0.8,
};

export function drillWitness(
  initial,
  category,
  data,
  punishRoutes = ['6C', '236B', '66A', 'dash_jump_A'],
) {
  const defense = category === categories[0];
  const routes = defense ? ['guard'] : punishRoutes;
  for (const route of routes) {
    const drill = specialistDrill(initial, 0, category, { punishBonus: 1 });
    let state = initial,
      contact = false,
      damaged = false,
      started = -1,
      forward;
    const words = [];
    const opts = {
      stats: {
        event(e) {
          drill.event(e);
          contact ||= e.kind === 'blockedContact' && e.side === 0 && e.actionId === 560;
          damaged ||= e.kind === 'comboHit' && e.side === 1 && e.amount > 0;
        },
      },
    };
    for (let tick = 0; tick < 75; tick++) {
      const [p, q] = state.players;
      const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX)
        ? 8
        : 4;
      if (!defense && started < 0 && !p.hitstop && p.actionId < 50) {
        started = tick;
        forward = back ^ 12;
      }
      const age = tick - started;
      let word = back;
      if (started >= 0) {
        if (route === '6C') word = forward | (p.prevWord & 64 ? 0 : 64);
        if (route === '236B') word = [2, 2 | forward, forward | 32][age % 3];
        if (route === '66A') word = forward | (age < 4 ? 128 : p.prevWord & 16 ? 0 : 16);
        if (route === 'dash_jump_A')
          word = age < 3 ? forward | 128 : age < 7 ? forward | 129 : p.prevWord & 16 ? 0 : 16;
      }
      words.push(word);
      const next = advance(state, word, remilia22bOpponent(state, 1), data, opts);
      const reward = drill.tick(state, next);
      state = next;
      if (damaged || state.matchState !== fighting) break;
      // 反击分支以获得练习奖励为成功；防守分支还需从防住后的反弹局面验证后续反击。
      if (!defense && reward) return { route, words };
      if (defense && contact && state.players[1].actionId === 564) {
        const followup = drillWitness(state, categories[1], data, punishRoutes);
        return followup ? { route, words, followup } : null;
      }
      if (state.players[1].actionId !== (defense ? 560 : 564)) break;
    }
  }
  return null;
}

async function collect(seeds) {
  const [youmu, remilia, data] = await Promise.all([
    ...paths.map((path) => loadModel(path)),
    loadMatchData(5, 6),
  ]);
  const decks = evaluationDecks(data, youmu, args, null, remilia);
  const results = [];
  for (const seed of seeds) {
    const replay = {
      player1: playerMetadata(decks[0], 0, 5),
      player2: playerMetadata(decks[1], 1, 6),
      postPlayer: 1,
      stageId: 14,
      musicId: 43,
      randomSeed: seed,
    };
    const samples = [],
      recent = [];
    let hit = false,
      blocked = false,
      lastBlock;
    const { inputPairs, finalFrame, stop } = await simulate(
      {
        ...args,
        seed,
        onEvent(e) {
          hit ||= e.kind === 'comboHit' && e.side === 1 && e.amount > 0 && e.actionId === 560;
          blocked ||= e.kind === 'blockedContact' && e.side === 0 && e.actionId === 560;
        },
        onFrame(before, after) {
          if (after.matchState === fighting) {
            const p = after.players[0],
              q = after.players[1],
              prev = before.players[1];
            if (hit && p.hp < before.players[0].hp) {
              const anchor = recent
                .filter(
                  (s) =>
                    s.currentRound === after.currentRound &&
                    s.players[1].actionId === 560 &&
                    after.frame - s.frame >= 8 &&
                    after.frame - s.frame <= 15 &&
                    s.players[0].hp === before.players[0].hp,
                )
                .at(0);
              if (anchor)
                samples.push({ category: categories[0], state: anchor, contact: after.frame });
            }
            if (blocked) lastBlock = after;
            if (
              prev.actionId === 560 &&
              q.actionId === 564 &&
              lastBlock?.currentRound === after.currentRound &&
              after.frame - lastBlock.frame <= 25 &&
              p.hp === lastBlock.players[0].hp
            ) {
              samples.push({ category: categories[1], state: after, contact: lastBlock.frame });
            }
            if (q.actionId !== 560 || (prev.actionId !== 560 && !blocked)) lastBlock = undefined;
          }
          recent.push(after);
          if (recent.length > 15) recent.shift();
          hit = blocked = false;
        },
      },
      replay,
      data,
      youmu,
      remilia,
    );
    const digest = sha256(encodeReplay(replay, inputPairs, finalFrame));
    const set = `v4-3-remilia-seed-${seed}`;
    const records = samples.map(({ state, category, contact }) => {
      const key = {
        opponent: 6,
        set,
        replay: set,
        side: 0,
        frame: state.frame,
        round: state.currentRound,
        category,
        seed,
        sha256: digest,
      };
      return { record: pack(key, state), meta: { ...key, contact, offset: state.frame - contact } };
    });
    results.push({ seed, stop, frames: finalFrame, sha256: digest, records });
    console.log(
      'Remilia simulation',
      seed,
      stop,
      records.length,
      records.filter((s) => s.meta.category === categories[1]).length,
    );
  }
  return results;
}

function simulatePartition(seeds) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: seeds });
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.once('exit', (code) => {
      if (code) reject(Error(`Remilia simulation exited ${code}`));
    });
  });
}

async function run() {
  const [split, base, ...modelHashes] = await Promise.all([
    readSplit(),
    readJson(resolve(output, 'specialist-train-snapshots-top10.json')),
    ...paths.map(async (path) => sha256(await readFile(path))),
  ]);
  const seeds = Array.from({ length: 60 }, (_, i) => 101 + i);
  const results = (
    await Promise.all(
      Array.from({ length: 6 }, (_, i) => simulatePartition(seeds.filter((_, j) => j % 6 === i))),
    )
  )
    .flat()
    .sort((a, b) => a.seed - b.seed);
  const data = await loadMatchData(5, 6);
  const candidates = results.flatMap((r) => r.records),
    selected = [],
    counts = {};
  for (const category of categories) {
    const rows = candidates.filter((s) => s.meta.category === category);
    const groups = [...Map.groupBy(rows, (s) => s.meta.seed).values()];
    const order = Array.from({ length: Math.max(0, ...groups.map((g) => g.length)) }, (_, i) =>
      groups.flatMap((g) => g[i] ?? []),
    ).flat();
    const picked = [];
    for (const sample of order) {
      const witness = drillWitness(unpack(sample.record).state, category, data);
      if (!witness) continue;
      sample.meta.witness = witness;
      picked.push(sample);
      if (picked.length === 40) break;
    }
    assert.equal(picked.length, 40, `Insufficient playable ${category} snapshots`);
    counts[category] = { selected: picked.length, candidates: rows.length };
    selected.push(...picked);
    base.counts[6][category] = picked.length;
  }
  const overlap = verifyOverlap(base.snapshots, split);
  for (const { meta: s } of selected) {
    assert.ok(
      !split.sets.has(String(s.set)) && !split.ids.has(s.replay) && !split.hashes.has(s.sha256),
    );
  }
  base.snapshots.push(...selected.map((s) => s.record));
  const path = resolve(output, 'specialist-train-snapshots-v4-3-top10.json');
  const json = JSON.stringify(base);
  const audit = {
    heldSets: split.sets.size,
    heldReplays: split.ids.size,
    overlap,
    poolSha256: sha256(json),
    models: Object.fromEntries(models.map((name, i) => [name, modelHashes[i]])),
    counts,
    total: base.snapshots.length,
    simulations: results.map(({ records, ...result }) => ({
      ...result,
      candidates: records.length,
    })),
    snapshots: selected.map((s) => s.meta),
  };
  await writeFile(path + '.partial', json);
  await rename(path + '.partial', path);
  await writeFile(path.replace(/\.json$/, '-audit.json'), JSON.stringify(audit, null, 2) + '\n');
  console.log('Remilia specialist pool', counts, 'total', audit.total);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (isMainThread) await run();
  else parentPort.postMessage(await collect(workerData));
}
