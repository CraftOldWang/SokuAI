// 链路六 · 从同一局面分支试跑反击和脱压输入，返回实际动作、命中或脱离帧及输入记录。
import { fighting, guard, stepper } from './pressure-engine.mjs';
import { normalEscapeAction } from '../coach/normal-play.mjs';
const { cloneForecastFrame } = await import('../../ml/generic-macro-timeline.mjs');

// Keep both controllers' literal inputs so a successful branch can be replayed.
function fork(seed, data, side, opponentWord) {
  const state = cloneForecastFrame(seed),
    p = state.players[side],
    q = state.players[1 - side];
  const events = [],
    inputs = [];
  const advance = stepper(state, data, {
    event(e) {
      events.push(e);
    },
  });
  return {
    state,
    p,
    q,
    events,
    inputs,
    step(word) {
      const other = opponentWord(state);
      const pair = side ? [other, word] : [word, other];
      inputs.push(pair);
      events.length = 0;
      advance(...pair);
    },
  };
}
function isolated(run) {
  const original = globalThis.pressureTap;
  globalThis.pressureTap = null;
  try {
    return run();
  } finally {
    globalThis.pressureTap = original;
  }
}
const attack = (id) => id >= 300 && id < 690;
const starters = [
  '5A',
  '2A',
  'dash5A',
  '6A',
  '5B',
  '6C',
  '5C',
  'jump5A',
  '236B',
  '236C',
  'dash5B',
  '3A',
];
function attackWord(move, p, t) {
  const forward = p.direction === 1 ? 8 : 4;
  switch (move) {
    case 'dash5A':
    case 'dash5B':
      return t < 5
        ? forward | (t === 0 ? 128 : 0)
        : forward | (t % 2 === 1 ? (move === 'dash5A' ? 16 : 32) : 0);
    case 'jump5A':
      return t < 3 ? 1 | forward : t % 2 === 1 ? 16 : 0;
    case '236B':
    case '236C':
      return [2, 2 | forward, forward | (move === '236B' ? 32 : 64), 0][t % 4];
    case '6A':
      return forward | (t % 2 === 0 ? 16 : 0);
    case '6C':
      return forward | (t % 2 === 0 ? 64 : 0);
    case '3A':
      return forward | 2 | (t % 2 === 0 ? 16 : 0);
    case '2A':
      return 2 | (t % 2 === 0 ? 16 : 0);
    case '5B':
      return t % 2 === 0 ? 32 : 0;
    case '5C':
      return t % 2 === 0 ? 64 : 0;
    default:
      return t % 2 === 0 ? 16 : 0;
  }
}
// 反击必须产生正伤害；分支开始前已经存在的攻击对象不计入新命中。
function newHit(e, side, oldObjects) {
  return (
    e.kind === 'comboHit' &&
    e.side === side &&
    e.amount > 0 &&
    (!e.object || !oldObjects.has(e.object.handle))
  );
}
function hitAt(state, e) {
  return { frame: state.frame, action: e.actionId, hits: e.hits, damage: e.amount };
}
export function provePunish(seed, data, side, opponentWord = () => 0) {
  const foe = seed.players[1 - side];
  if (seed.matchState !== fighting || foe.characterId !== 5 || foe.actionId !== 521) return null;
  return isolated(() => {
    const oldObjects = new Set(seed.objectManagers[side].order);
    for (const starter of starters) {
      const branch = fork(seed, data, side, opponentWord);
      let started = false;
      for (
        let t = 0;
        t < 120 && branch.state.matchState === fighting && branch.q.actionId === 521;
        t++
      ) {
        const old = branch.p.actionId;
        branch.step(attackWord(starter, branch.p, t));
        started ||=
          attack(branch.p.actionId) && (branch.p.actionId !== old || branch.p.currentFrame === 0);
        if (branch.events.some((e) => e.kind === 'comboHit' && e.side !== side && e.amount > 0))
          break;
        const index = branch.events.findIndex(
          (e) => e.side === side && e.kind === 'hit' && e.actionId === 521,
        );
        if (!started || index < 0) continue;
        const contact = branch.events.slice(index + 1).find((e) => newHit(e, side, oldObjects));
        if (!contact) break;
        const first = hitAt(branch.state, contact);
        const receipt = { starter, victimAction: 521, first, anchor: seed.frame };
        if (first.hits >= 2) return { ...receipt, hits: first.hits, inputs: branch.inputs };
        for (const follow of new Set([
          starter,
          '5A',
          '5B',
          '5C',
          '6A',
          '6C',
          '236B',
          '236C',
          'jump5A',
        ])) {
          const next = fork(branch.state, data, side, opponentWord);
          for (let j = 0; j < 100 && next.state.matchState === fighting; j++) {
            next.step(attackWord(follow, next.p, j));
            for (const e of next.events) {
              if (
                (e.kind === 'comboReset' && e.side === side) ||
                (e.kind === 'comboHit' && e.side !== side && e.amount > 0)
              )
                break;
              if (newHit(e, side, oldObjects)) {
                return {
                  ...receipt,
                  follow,
                  second: hitAt(next.state, e),
                  hits: first.hits + e.hits,
                  inputs: [...branch.inputs, ...next.inputs],
                };
              }
            }
            if (
              next.events.some(
                (e) =>
                  (e.kind === 'comboReset' && e.side === side) ||
                  (e.kind === 'comboHit' && e.side !== side && e.amount > 0),
              )
            )
              break;
          }
        }
        break;
      }
    }
    return null;
  });
}

export function proveEscape(seed, data, side, kind, opponentWord = () => 0) {
  if (
    !['2dd', '28'].includes(kind) ||
    seed.matchState !== fighting ||
    (kind === '2dd' && !guard(seed.players[side].actionId))
  )
    return null;
  return isolated(() => {
    const branch = fork(seed, data, side, opponentWord);
    const { state, p, events, inputs } = branch;
    let receipt = null,
      clearedAt = null,
      counterAttack = null,
      returnHit = null;
    let word = 0,
      previous = 0;
    globalThis.pressureTap = {
      action(context, player, id) {
        if (
          !receipt &&
          kind === '28' &&
          player.id === side &&
          player.actionId !== id &&
          normalEscapeAction(
            id,
            word,
            player.direction,
            player.inputData.movementCombination,
            previous,
          ) === '28'
        )
          receipt = {
            frame: state.frame + 1,
            action: id,
            movement: player.inputData.movementCombination,
          };
      },
      spawn() {},
      block() {},
      sequence() {},
      dispatch() {},
    };
    const preexisting = new Set(state.objectManagers[side].order);
    for (let t = 0; t < 52 && state.matchState === fighting; t++) {
      const old = p.actionId;
      previous = p.prevWord;
      word = receipt
        ? t % 2 === 0
          ? 16
          : 0
        : kind === '2dd'
          ? 2 | (t % 2 === 0 ? 128 : 0)
          : [0, 2, 1, 1, 1, 1][t % 6];
      branch.step(word);
      const interrupted = events.some(
        (e) =>
          (e.kind === 'blockedContact' && e.side === side) ||
          (e.kind === 'comboHit' && e.side !== side && e.amount > 0),
      );
      if (interrupted) break;
      if (
        !receipt &&
        kind === '2dd' &&
        events.some((e) => e.kind === 'borderEscape' && e.side === side) &&
        p.actionId === 220 &&
        p.inputData.keyInput.horizontalAxis === 0
      ) {
        receipt = { frame: state.frame, action: p.actionId };
      }
      if (!receipt && t >= 15) break;
      if (!receipt) continue;
      if (state.frame > receipt.frame && attack(p.actionId) && p.actionId !== old)
        counterAttack ??= { frame: state.frame, action: p.actionId };
      const hit = counterAttack && events.find((e) => newHit(e, side, preexisting));
      if (hit) {
        returnHit = hitAt(state, hit);
        clearedAt ??= state.frame;
        break;
      }
      if (state.frame - receipt.frame >= 8) clearedAt ??= state.frame;
    }
    return clearedAt === null
      ? null
      : { kind, anchor: seed.frame, receipt, clearedAt, counterAttack, returnHit, inputs };
  });
}
