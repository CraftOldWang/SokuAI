// 链路五 · 用历史或当前宏实现重标妖梦防守录像，比较实际动作、可用掩码和反推标签。
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { setPriority, constants } from 'node:os';
import { readFile, writeFile } from 'node:fs/promises';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { safeRead, loadFence, out } from './coach/replay-selection.mjs';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { Ha as fighting, Ma as initialize } from '../battle/game-rules.mjs';
import { inverse, tapeFor, forcedSpan } from '../ml/macro-replay-labeler.mjs';
import { parseReplayBinary } from '../ml/replay-io.mjs';
const revision = '778b54dc22e5b929a369afc520e160582b624d91';
async function modules(variant) {
  if (variant === 'after')
    return Promise.all([import('../ml/macros.mjs'), import('../ml/export-macro-dataset.mjs')]);
  async function historical(file) {
    const src = execFileSync('git', ['show', revision + ':ml/' + file], { encoding: 'utf8' });
    return import(
      'data:text/javascript;base64,' +
        Buffer.from(
          src.replace(
            /(['"])(\.\.?\/[^'"]+\.mjs)\1/g,
            (_, quote, path) => quote + new URL('../ml/' + path, import.meta.url).href + quote,
          ),
        ).toString('base64')
    );
  }
  return Promise.all([historical('macros.mjs'), historical('export-macro-dataset.mjs')]);
}
async function audit(rows, variant) {
  const [macros, exporter] = await modules(variant),
    fence = await loadFence();
  const data = await loadMatchData([...new Set([5, ...rows.map((r) => r.opponent)])]),
    results = [];
  for (const row of rows) {
    const { bytes } = await safeRead(row, fence),
      rep = parseReplayBinary(bytes),
      side = row.side;
    const options = {
      data,
      actionable: true,
      v3: true,
      v4: true,
      v5: true,
      exactHold: true,
      myonDeliveryGate: true,
      executor: macros.createMacroExecutor,
      labelEvent: (old, p) => exporter.realizedEvent(old, p, true, true),
    };
    const choice = (s) =>
      macros.hasMacroDecision(s, side, macros.extractMacroMasks(s, side, options));
    let state = initialize(rep, data, {});
    const stats = {
      replay: row.sha256,
      steps: 0,
      valid: 0,
      be: 0,
      guardHJ: 0,
      declare: 0,
      violations: 0,
      observedBE: 0,
      observedGuardHJ: 0,
      observedDeclare: 0,
      delayedGuardHJ: 0,
      singleFrameBE: 0,
    };
    while (state.matchState !== 5 && state.inputIndex < rep.frameCount) {
      assert.ok(state.frame < rep.frameCount + 10000);
      if (state.matchState !== fighting) {
        state = advance(
          state,
          rep.player1.inputWords[state.inputIndex],
          rep.player2.inputWords[state.inputIndex],
          data,
          {},
        );
        continue;
      }
      const tape = tapeFor(state, rep, data, side, true, options);
      do {
        const masks = macros.extractMacroMasks(state, side, options);
        // 无常规决策时仍检查宏 52 的下一帧事件，避免把这个防守机会标成等待。
        const forced =
          !macros.hasMacroDecision(state, side, masks) &&
          !(masks.macroMask[52] && tape.get(1).event?.macro === 52);
        const label = forced
          ? { macro: 0, bucket: 0, ...forcedSpan(tape, side, choice) }
          : inverse(tape, side, data, masks, true);
        const { valid, flags } = exporter.encodeMacroStep(label, masks);
        stats.steps++;
        stats.valid += Number(valid);
        stats.violations += Number(!(flags & 2) && masks.delayMask.some((bits) => bits >= 2));
        if (valid) {
          const m = label.macro,
            id = state.players[side].actionId;
          if (m >= 21 && m <= 24) {
            stats.be++;
            stats.singleFrameBE += Number(label.dt === 1);
          }
          if (m >= 8 && m <= 10 && id >= 150 && id <= 166) {
            stats.guardHJ++;
            stats.delayedGuardHJ += Number(label.bucket > 0);
          }
          if (m === 54) stats.declare++;
        }
        for (let i = 1; i <= label.dt; i++) {
          const old = tape.get(i - 1).state.players[side].actionId;
          const p = tape.get(i).state.players[side];
          if (old === p.actionId) continue;
          if ([220, 222, 223, 224, 225, 226].includes(p.actionId)) stats.observedBE++;
          if (old >= 150 && old <= 166 && p.actionId >= 208 && p.actionId <= 212)
            stats.observedGuardHJ++;
          if (p.actionId === 690) stats.observedDeclare++;
        }
        state = tape.get(label.dt).state;
        tape.consume(label.dt);
      } while (!tape.end(state));
    }
    results.push(stats);
  }
  return results;
}
if (!isMainThread) parentPort.postMessage(await audit(workerData.rows, workerData.variant));
else {
  const variant = process.argv[2];
  assert.ok(['before', 'after'].includes(variant));
  setPriority(0, constants.priority.PRIORITY_BELOW_NORMAL);
  const rows = JSON.parse(await readFile('benchmarks/baselines/human-pro-baseline.json'))
    .audit.provenance[5].filter((r) => r.source === 'classic')
    .slice(0, 15);
  assert.equal(rows.length, 15);
  const workers = [];
  try {
    const results = (
      await Promise.all(
        Array.from(
          { length: 5 },
          (_, i) =>
            new Promise((ok, fail) => {
              const w = new Worker(new URL(import.meta.url), {
                workerData: { variant, rows: rows.filter((_, j) => j % 5 === i) },
              });
              workers.push(w);
              w.once('message', ok);
              w.once('error', fail);
            }),
        ),
      )
    ).flat();
    const totals = Object.fromEntries(
      Object.keys(results[0])
        .filter((k) => k !== 'replay')
        .map((k) => [k, results.reduce((n, r) => n + r[k], 0)]),
    );
    await writeFile(
      out + '/v5-2-defense-' + variant + '.json',
      JSON.stringify({ revision, variant, results, totals }, null, 2),
    );
    console.log(totals);
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
