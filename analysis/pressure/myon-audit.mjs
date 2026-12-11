// 链路六 · 用固定输入测量妖梦半灵从接令到归位的帧数，并比较后续指令的掩码与执行结果。
import { startMatch, live, advance } from './pressure-engine.mjs';
const words = { '2C': [66], '6C': [72], '5C': [64], '22B': [2, 0, 34], '22C': [2, 0, 66] };
const actions = { '2C': 412, '6C': 411, '5C': 410, '22B': 560, '22C': 561 };
const seq = { '2C': 5, '6C': 3, '5C': 2, '22B': 8, '22C': 8 };
export async function auditLock(data) {
  const { extractMacroMasks, MACRO_NAMES } = await import('../../ml/macros.mjs');
  const seed = startMatch(data, 5, 7, 14, 0);
  const handle = seed.objectManagers[0].slots.find(
    (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
  ).handle;
  function run(state, name, length) {
    const initialFrame = state.frame,
      trace = [];
    let actionFrame = null,
      releaseFrame = null,
      receiptFrame = null,
      returnFrame = null,
      spiritCost = 0;
    const tape = words[name],
      stats = {
        event(e) {
          if (e.side === 0 && e.kind === 'spiritSpent' && e.actionId === actions[name]) {
            releaseFrame = state.frame + 1 - initialFrame;
            spiritCost += e.amount;
          }
        },
      };
    for (let t = 1; t <= length; t++) {
      const before = live(state, 0, handle),
        old = before.sequenceId,
        prior = state.players[0];
      state = advance(state, tape[t - 1] ?? 0, 0, data, { stats });
      const p = state.players[0],
        m = live(state, 0, handle);
      if (
        actionFrame === null &&
        p.actionId === actions[name] &&
        (prior.actionId !== p.actionId ||
          (p.sequenceId === 0 && p.currentFrame === 0 && prior.currentFrame > 0))
      )
        actionFrame = t;
      // 消耗灵力的同一帧还必须观察到半灵进入目标序列，才算接令。
      if (old === 0 && m.sequenceId === seq[name] && releaseFrame === t) receiptFrame = t;
      if (receiptFrame !== null && returnFrame === null && old !== 0 && m.sequenceId === 0)
        returnFrame = t;
      if (old !== m.sequenceId || t === releaseFrame || (trace.at(-1)?.busy ?? 0) !== p.mem[2257])
        trace.push({
          tick: t,
          seq: m.sequenceId,
          objectFrame: m.currentFrame,
          busy: p.mem[2257],
          mailbox: p.mem[2258] | (p.mem[2259] << 8),
        });
    }
    return { actionFrame, releaseFrame, spiritCost, receiptFrame, returnFrame, trace };
  }
  const baselines = Object.fromEntries(Object.keys(words).map((k) => [k, run(seed, k, 150)]));
  const cases = [];
  for (const source of Object.keys(words)) {
    const snapshots = [seed],
      b = baselines[source];
    for (let t = 1; t <= b.returnFrame + 1; t++)
      snapshots.push(advance(snapshots.at(-1), words[source][t - 1] ?? 0, 0, data, {}));
    for (const next of Object.keys(words)) {
      // Sweep both sides of the exact mailbox-read boundary. Also probe the first neutral frame.
      const release = baselines[next].releaseFrame;
      const firstFree = snapshots.findIndex(
        (s, i) => i > b.receiptFrame && s.players[0].actionId <= 5,
      );
      const offsets = new Set([
        firstFree,
        b.returnFrame - release - 1,
        b.returnFrame - release,
        b.returnFrame - release + 1,
        b.returnFrame,
      ]);
      for (const at of [...offsets]
        .filter((i) => i >= 0 && i < snapshots.length)
        .sort((a, b) => a - b)) {
        const s = snapshots[at],
          m = live(s, 0, handle);
        const macro = MACRO_NAMES.indexOf(next === '5C' ? 'C' : next);
        const mask = extractMacroMasks(s, 0, { data }).delayMask[macro];
        const actionableMask = extractMacroMasks(s, 0, { data, actionable: true }).delayMask[macro];
        cases.push({
          source,
          next,
          at,
          owner: s.players[0].actionId,
          seq: m.sequenceId,
          objectFrame: m.currentFrame,
          busy: s.players[0].mem[2257],
          mask,
          actionableMask,
          ...run(s, next, release + 5),
        });
      }
    }
  }
  return { seed: 7, handle, baselines, cases };
}
