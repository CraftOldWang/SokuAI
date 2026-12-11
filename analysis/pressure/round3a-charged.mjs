// 链路六 · 在妖梦蓄力普通技的受控分支中寻找无掩护的应对机会，返回快照与接触、脱压证据。
import { fighting, guard, stepper } from './pressure-engine.mjs';
import { proveEscape } from './round3a-branches.mjs';
const { hasCoverShot } = await import('../../ml/myon.mjs');

function guardedContact(anchor, data, side, id) {
  const s = structuredClone(anchor),
    q = s.players[1 - side],
    p = s.players[side],
    inputs = [];
  let contact = null;
  const step = stepper(s, data, {
    event(e) {
      if (e.kind === 'blockedContact' && e.side === side && e.actionId === id)
        contact = s.frame + 1;
    },
  });
  while (q.actionId === id && s.matchState === fighting && inputs.length < 100 && !contact) {
    const attack = 16 | (q.direction === 1 ? 8 : 4) | (id === 304 ? 2 : 0),
      back = p.direction === 1 ? 4 : 8;
    const pair = side ? [attack, back] : [back, attack];
    inputs.push(pair);
    step(...pair);
  }
  return contact ? { frame: contact, action: id, inputs } : null;
}

function pressureAttempt(opening, data, side, id, delay) {
  const state = structuredClone(opening),
    foe = 1 - side,
    p = state.players[side],
    q = state.players[foe];
  const inputs = [];
  let lastBlock = null,
    chargeStart = null,
    covered = false,
    prep = null;
  const step = stepper(state, data, {
    event(e) {
      if (e.side === side && e.kind === 'blockedContact')
        lastBlock = { frame: state.frame + 1, action: e.actionId };
    },
  });
  for (let t = 0; t < 800 && state.matchState === fighting; t++) {
    const forward = q.direction === 1 ? 8 : 4,
      back = p.direction === 1 ? 4 : 8;
    const nearWall = Math.min(p.positionX - 40, 1240 - p.positionX) < 5;
    const charge = (id === 304 ? 2 : 0) | forward | 16;
    let attack = forward;
    if (
      prep === null &&
      q.actionId <= 5 &&
      p.actionId <= 5 &&
      nearWall &&
      Math.abs(q.positionX - p.positionX) < 50
    )
      prep = t;
    if (prep !== null) {
      attack =
        lastBlock === null
          ? t % 2 === 0
            ? 16
            : 0
          : state.frame - lastBlock.frame >= delay
            ? charge
            : 0;
    }
    // Continuous guard from before the opener supports either facing after a side switch.
    const pair = side ? [attack, back] : [back, attack],
      old = q.actionId;
    const before = hasCoverShot(state, foe);
    step(...pair);
    inputs.push(pair);
    if (q.actionId === id && old !== id) {
      chargeStart = state.frame;
      covered = before;
    }
    if (q.actionId === id) covered ||= hasCoverShot(state, foe);
    if (
      !lastBlock ||
      lastBlock.action === id ||
      chargeStart === null ||
      q.actionId !== id ||
      q.sequenceId !== 1 ||
      covered ||
      state.frame - lastBlock.frame > 100
    )
      continue;
    const kind = guard(p.actionId) ? '2dd' : '28';
    const keepCharging = (s) =>
      16 | (s.players[foe].direction === 1 ? 8 : 4) | (id === 304 ? 2 : 0);
    const branch = proveEscape(state, data, side, kind, keepCharging);
    if (!branch) continue;
    const referenceContact = guardedContact(state, data, side, id);
    if (
      referenceContact &&
      (state.frame + branch.inputs.length > referenceContact.frame || branch.returnHit)
    )
      return {
        state,
        receipt: {
          baseFrame: opening.frame,
          inputPrefix: inputs,
          lastBlock: lastBlock.frame,
          blockAction: lastBlock.action,
          charged: id,
          chargeStart,
          sequence: 1,
          coverAtStart: false,
          coverAtCommit: false,
          verifiedFrame: state.frame,
          referenceContact,
          branch,
        },
      };
  }
  return null;
}

export function controlledCharge(opening, data, side, id) {
  if (
    ![302, 304].includes(id) ||
    opening.matchState !== fighting ||
    opening.players[1 - side].characterId !== 5
  )
    return null;
  const oldTap = globalThis.pressureTap;
  globalThis.pressureTap = null;
  try {
    // 从同一开局尝试不同出招延迟，保留首个通过验证的分支。
    for (const delay of [4, 10, 20, 28, 35]) {
      const result = pressureAttempt(opening, data, side, id, delay);
      if (result) return result;
    }
    return null;
  } finally {
    globalThis.pressureTap = oldTap;
  }
}
