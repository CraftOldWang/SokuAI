// 链路五 · 从录像中提取可受身或可确反的局面，用前向模拟筛选训练及评测快照。
import assert from 'node:assert/strict';
import { writeFile, rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  readReplay,
  walk,
  fighting,
  guard,
  loadMatchData,
  advance,
  stepper,
} from '../pressure/pressure-engine.mjs';
import { top10, poolFormat, pack } from '../pressure/training-snapshot-pool.mjs';
import { highRoot, readSplit, output, sha256 } from '../combo/split.mjs';
import { verifyOverlap } from '../combo/extract-combo-snapshots.mjs';
import {
  techCandidate,
  techDefense,
  inAirTech,
  replaySpecialistProfiles,
} from '../../ml/specialist-drill.mjs';

export const poolPath = resolve(output, 'specialist-train-snapshots-top10.json');
const categories = Object.keys(replaySpecialistProfiles);
const { W: timeStop, y: readShort } = await import('../../battle/game-rules.mjs');

export function whiffRecovery(state, side, data) {
  const p = state.players[side],
    q = state.players[1 - side];
  if (
    p.actionId > 5 ||
    p.positionY > 0 ||
    p.hitstop ||
    q.hitstop ||
    q.collisionType !== 0 ||
    readShort(q, timeStop) > 0 ||
    q.actionId < 300 ||
    q.actionId >= 400 ||
    Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY) > 260
  )
    return false;
  const poses = data.actionSequences(q.characterId, q.actionId).sequences[q.sequenceId]?.poses;
  const i = q.framePoseId ?? q.poseId;
  return (
    !!poses &&
    poses.slice(0, i).some((pose) => pose.hitBoxes.length) &&
    poses.slice(i).every((pose) => !pose.hitBoxes.length)
  );
}

// Demonstrate a clean Youmu normal before the whiff ends, against a defender
// holding back. A projectile already on screen cannot satisfy this probe.
export function canPunish(state, side, data) {
  const original = state.players[1 - side].actionId;
  const forward = state.players[side].direction === 1 ? 8 : 4;
  for (const dir of [0, forward, 2, forward | 2]) {
    const branch = structuredClone(state),
      p = branch.players[side],
      q = branch.players[1 - side];
    let contact = false,
      meleeDamage = false,
      taken = false,
      guarded = false;
    const step = stepper(branch, data, {
      event(e) {
        if (e.side === side && e.kind === 'hit' && e.actionId === original) contact = true;
        if (
          e.side === side &&
          e.kind === 'comboHit' &&
          !e.object &&
          e.amount > 0 &&
          e.actionId >= 300 &&
          e.actionId < 400
        )
          meleeDamage = true;
        if (e.side !== side && e.kind === 'comboHit' && e.amount > 0) taken = true;
        if (e.kind === 'spiritBlocked' || e.kind === 'wrongblock') guarded = true;
      },
    });
    for (let f = 0; f < 35; f++) {
      const word = dir | (p.prevWord & 16 ? 0 : 16);
      const back = (p.positionX === q.positionX ? q.direction < 0 : q.positionX > p.positionX)
        ? 8
        : 4;
      const anim = q.currentFrame;
      step(side ? back : word, side ? word : back);
      if (taken || guarded) break;
      if (contact && meleeDamage) return true;
      if (
        contact ||
        q.actionId !== original ||
        q.currentFrame < anim ||
        branch.matchState !== fighting
      )
        break;
    }
  }
  return false;
}

// Reject knockdowns that land, hit limit or otherwise cannot actually tech.
// Probe a private branch with neutral Youmu and the same defender as the exam.
export function reachesTech(state, side, data) {
  const respond = techDefense({ response: 'tech_guard', rng: () => 0 });
  let branch = state;
  for (let t = 0; t < 16; t++) {
    const word = respond(branch, 1 - side);
    branch = advance(branch, side ? word : 0, side ? 0 : word, data, {});
    const q = branch.players[1 - side];
    if (inAirTech(q)) return true;
    if (!techCandidate(q) || branch.matchState !== fighting) break;
  }
  return false;
}

export async function collect(split, data, benchmark = false) {
  const records = [],
    counts = {};
  for (const opponent of top10) {
    const wanted = benchmark ? ['tech_catch'] : categories,
      quota = benchmark ? 4 : 8;
    const cells = Object.fromEntries(wanted.map((k) => [k, []]));
    const games = (benchmark ? split.benchmark : split.train)
      .filter((r) => r.oppId === opponent)
      .toSorted((a, b) => sha256(a.id).localeCompare(sha256(b.id), 'en'));
    for (const row of games) {
      assert.equal(split.overlaps(row), benchmark);
      const sides = [0, 1].filter(
        (s) => row.characters[s] === 5 && row.characters[1 - s] === opponent,
      );
      const local = Object.fromEntries(wanted.map((k) => [k, []]));
      const nextProbe = [0, 0];
      const replay = await readReplay(resolve(highRoot, row.file), row);
      const obs = { sides: [{}, {}], setState() {}, finalizeFrame() {} };
      walk(replay, data, obs, (state) => {
        if (state.matchState !== fighting || state.players.some((p) => p.hp <= 0)) return;
        for (const side of sides) {
          const q = state.players[1 - side];
          for (const k of wanted) {
            const bucket = local[k];
            if (
              bucket.length >= (benchmark ? quota : 2) ||
              (!benchmark && cells[k].length >= quota) ||
              state.frame - (bucket.at(-1)?.frame ?? -Infinity) < 90
            )
              continue;
            const eligible =
              k === 'guard_crush'
                ? guard(q.actionId) && q.actionId !== 158 && q.positionY <= 0 && q.spirit <= 450
                : k === 'tech_catch'
                  ? techCandidate(q) && reachesTech(state, side, data)
                  : whiffRecovery(state, side, data);
            if (!eligible) continue;
            if (k === 'whiff_punish') {
              if (state.frame < nextProbe[side]) continue;
              nextProbe[side] = state.frame + 4;
              // 发现挥空硬直后还要试跑反击，验证此时确有命中机会。
              if (!canPunish(state, side, data)) continue;
            }
            const key = {
              opponent,
              set: row.set,
              replay: row.id,
              side,
              frame: state.frame,
              round: state.currentRound,
              category: k,
            };
            bucket.push(pack(key, state));
          }
        }
        if (
          wanted.every(
            (k) =>
              local[k].length >= (benchmark ? quota : 2) ||
              (!benchmark && cells[k].length >= quota),
          )
        )
          return false;
      });
      for (const k of wanted) cells[k].push(...local[k]);
      if (!benchmark && wanted.every((k) => cells[k].length >= quota)) break;
    }
    counts[opponent] = {};
    for (const k of wanted) {
      // Round-robin across games in the held set before taking a second anchor.
      const groups = [...Map.groupBy(cells[k], (s) => s.replay).values()];
      const selected = Array.from({ length: quota }, (_, i) => groups.flatMap((g) => g[i] ?? []))
        .flat()
        .slice(0, quota);
      assert.ok(
        selected.length >= (benchmark ? 3 : quota),
        'Insufficient ' + k + ' for ' + opponent + ': ' + selected.length,
      );
      counts[opponent][k] = selected.length;
      records.push(...selected);
    }
    console.log(benchmark ? 'Benchmark' : 'Train', opponent, counts[opponent]);
  }
  return { format: poolFormat, counts, snapshots: records };
}
export async function run() {
  const [split, data] = await Promise.all([readSplit(), loadMatchData(top10)]);
  assert.equal(split.train.length, 973);
  const pool = await collect(split, data);
  assert.equal(pool.snapshots.length, 240);
  console.log('Held-out overlap', verifyOverlap(pool.snapshots, split));
  await writeFile(poolPath + '.partial', JSON.stringify(pool));
  await rename(poolPath + '.partial', poolPath);
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await run();
