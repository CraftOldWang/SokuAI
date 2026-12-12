// 链路五 · 从录像中重建对手防住妖梦 623C 的窗口，在同一局面试跑策略并保存反击结果。
import { inferenceModelPath } from '../../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { advance, fighting, guard, initialize, stepper } from '../pressure/pressure-engine.mjs';

const { playerMetadata } = await import('../../ml/export-replay.mjs');
const { createAgent, loadModel, makeRng } = await import('../../ml/policy-runtime.mjs');
const { dataFor } = await import('../forensic-v4-3.mjs');
const root = resolve(import.meta.dirname, '../..');
const out = join(root, 'output/analysis/v3-4-normal-rivals');
const chars = { reimu: 0, sakuya: 2, remilia: 6, yuyuko: 7, iku: 13 };
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const read = async (path) => JSON.parse(await readFile(path, 'utf8'));
const eligible = (event) =>
  event.defender === 1 && !['cancelled', 'censored'].includes(event.outcome);
const trialCount = 4;
const horizon = 240;

function branch(start, data, bytes, policy, seed) {
  const agent = createAgent(policy, { side: 1, rng: makeRng(seed), temp: 0.6, btnTemp: 0.6, data });
  const priorObjects = new Set(start.objectManagers[1].order);
  let state = start;
  let hits = 0,
    damage = 0,
    hitFrame = null,
    ended = false,
    ticks = 0;
  const moves = new Set();
  for (
    ;
    ticks < horizon && state.matchState === fighting && state.inputIndex < bytes.length / 4;
    ticks++
  ) {
    if (ended || (!hits && state.players[0].actionId !== 521)) break;
    const frame = state.frame + 1;
    let victim = null;
    const stats = {
      event(e) {
        if (e.side !== 1) return;
        if (e.kind === 'hit') victim = e.actionId;
        if (e.kind === 'comboReset' && hits) ended = true;
        if (ended || e.kind !== 'comboHit' || !(e.amount > 0)) return;
        if (!hits && (victim !== 521 || priorObjects.has(e.object?.handle))) return;
        hitFrame ??= frame;
        hits += e.hits;
        damage += e.amount;
        moves.add(e.object?.actionId ?? e.actionId);
      },
    };
    const originalYoumuInput = bytes.readUInt16LE(state.inputIndex * 4);
    state = advance(state, originalYoumuInput, agent.word(state, ticks), data, { stats });
  }
  return {
    seed,
    hitFrame,
    hits,
    damage,
    distinctDamageActions: moves.size,
    ticks,
    chainCapped: Boolean(hits && !ended && ticks === horizon),
  };
}

async function cell(name, cohort, version, rows) {
  const modelName = `${name}_ppo_macro_v3_${version}_normal_final.json`;
  const path = join(root, inferenceModelPath(modelName));
  const policyHash = sha(await readFile(path));
  const policy = await loadModel(path);
  assert.equal(policy.charId, chars[name]);
  const data = await dataFor([5, chars[name]]);
  const windows = [],
    skipped = [];
  for (const row of rows) {
    assert.deepEqual(row.chars, [5, chars[name]]);
    const events = row.block623.filter(eligible);
    if (!events.length) continue;
    const tapeBytes = await readFile(resolve(root, row.tape));
    assert.equal(sha(tapeBytes), row.tapeSha256);
    const tape = JSON.parse(tapeBytes),
      bytes = Buffer.from(tape.input, 'base64');
    assert.equal(bytes.length % 4, 0);
    assert.deepEqual(
      [tape.key.seed, tape.key.hashes, tape.key.chars],
      [row.seed, row.hashes, row.chars],
    );
    if (version === '3') assert.equal(row.hashes[1], policyHash);
    const replay = {
      stageId: 14,
      musicId: 43,
      postPlayer: 1,
      randomSeed: row.seed,
      frameCount: bytes.length / 4,
    };
    for (let i = 0; i < 2; i++)
      replay['player' + (i + 1)] = playerMetadata(tape.key.decks[i], i, row.chars[i]);
    const state = initialize(replay, data, {}),
      step = stepper(state, data);
    const tapeHash = sha(tapeBytes);
    for (const event of events.toSorted((a, b) => a.castFrame - b.castFrame)) {
      const key = {
        suite: row.suite,
        name,
        seed: row.seed,
        castFrame: event.castFrame,
        guardExit: event.guardExit,
      };
      if (!event.guardExit) {
        skipped.push({ ...key, reason: 'no guard exit before cast ended' });
        continue;
      }
      // 从离开防御的前一帧接手，先核对回合、妖梦动作和防守方姿态。
      const startFrame = event.guardExit - 1;
      while (state.frame < startFrame) {
        const offset = state.inputIndex * 4;
        step(bytes.readUInt16LE(offset), bytes.readUInt16LE(offset + 2));
      }
      assert.equal(state.frame, startFrame);
      assert.equal(state.currentRound, event.round);
      if (state.players[0].actionId !== 521 || !guard(state.players[1].actionId)) {
        skipped.push({ ...key, reason: 'no 521 versus blockstun at recorded transition' });
        continue;
      }
      const original = advance(
        state,
        bytes.readUInt16LE(state.inputIndex * 4),
        bytes.readUInt16LE(state.inputIndex * 4 + 2),
        data,
        {},
      );
      if (guard(original.players[1].actionId)) {
        skipped.push({ ...key, reason: 'guard persisted through recorded transition' });
        continue;
      }
      const trials = Array.from({ length: trialCount }, (_, i) => {
        const cue = `${row.suite}/${name}/${row.seed}/${event.castFrame}/${i}`;
        const seed = createHash('sha256').update(cue).digest().readUInt32LE();
        return branch(state, data, bytes, policy, seed);
      });
      windows.push({
        ...key,
        tapeSha256: tapeHash,
        startFrame,
        inputIndex: state.inputIndex,
        blockAction: state.players[1].actionId,
        originalExitAction: original.players[1].actionId,
        trials,
      });
    }
  }
  return {
    name,
    cohort,
    version: 'V3.' + version,
    model: modelName,
    policyHash,
    matches: rows.length,
    windows,
    skipped,
  };
}

const [cohort, version, name] = process.argv.slice(2);
const cohorts = ['original', 'fresh'];
const parts = join(out, 'controlled-probe');
await mkdir(parts, { recursive: true });
async function save(file, body) {
  await writeFile(file + '.partial', JSON.stringify(body, null, 2) + '\n');
  await rename(file + '.partial', file);
}
if (cohort === 'report') {
  const cells = [];
  for (const group of cohorts)
    for (const char of Object.keys(chars)) {
      const [old, current] = await Promise.all(
        ['3', '4'].map((v) => read(join(parts, `${group}-${char}-3${v}.json`))),
      );
      function fixtures(c) {
        return c.windows.map(({ trials, ...w }) => ({ ...w, seeds: trials.map((t) => t.seed) }));
      }
      assert.deepEqual(fixtures(old), fixtures(current));
      assert.deepEqual(old.skipped, current.skipped);
      cells.push(old, current);
    }
  const totals = cohorts.flatMap((group) =>
    ['V3.3', 'V3.4'].map((gen) => {
      const selected = cells.filter((c) => c.cohort === group && c.version === gen);
      const windows = selected.flatMap((c) => c.windows),
        trials = windows.flatMap((w) => w.trials);
      return {
        cohort: group,
        version: gen,
        windows: windows.length,
        skipped: selected.flatMap((c) => c.skipped).length,
        trials: trials.length,
        punished: trials.filter((t) => t.hits > 0).length,
        multihit: trials.filter((t) => t.hits >= 2).length,
        multiAction: trials.filter((t) => t.distinctDamageActions >= 2).length,
        chainCapped: trials.filter((t) => t.chainCapped).length,
      };
    }),
  );
  await save(join(out, 'controlled-623c-probe.json'), {
    method:
      'Matched engine state at the final recorded guard frame; recurrent policy reset on both branches, recorded opponent inputs, four common random seeds per window, temperature 0.6, 240-frame cap. First positive damage must hit this 521, excluding preexisting defender projectiles. Multi-hit counts only the same combo. Repeated draws share a window.',
    totals,
    cells,
  });
  console.table(totals);
} else {
  assert.ok(cohorts.includes(cohort) && ['3', '4'].includes(version) && Object.hasOwn(chars, name));
  const doc = await read(join(out, `probe-${cohort}-v33.json`));
  const rows = Object.values(doc)
    .flat()
    .filter((r) => r.name === name);
  assert.equal(rows.length, cohort === 'original' ? 20 : 6);
  const result = await cell(name, cohort, version, rows);
  await save(join(parts, `${cohort}-${name}-3${version}.json`), result);
  console.log(
    name,
    cohort,
    result.version,
    result.windows.length,
    'windows;',
    result.skipped.length,
    'excluded',
  );
}
