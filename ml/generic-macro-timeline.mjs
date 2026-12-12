import { ForecastSession } from '../battle/forecast/index.ts';
import { getTimeStopFrames, isFighting } from '../battle/queries/index.ts';

export { cloneForecastFrame, genericAdvanceOptions } from '../battle/forecast/index.ts';

// Guard waits use back or down-back through hitstop and stop at the first
// change of guard action. The command itself may dispatch on the recovery tick.
export function guardEscapeWaits(timeline, side, word) {
  const initial = timeline.root.state;
  const action = initial.players[side].actionId;
  const waits = [{ node: timeline.root, wall: 0 }];
  return function at(active) {
    while (waits.length <= active) {
      let { node, wall } = waits.at(-1);
      let frozen;
      do {
        const { state } = node;
        const p = state.players[side];
        if (
          !isFighting(state) ||
          state.currentRound !== initial.currentRound ||
          p.actionId !== action ||
          wall >= 180
        )
          return null;
        frozen = p.hitstop > 0 || getTimeStopFrames(state.players[1 - side]) > 0;
        node = timeline.child(node, word);
        wall++;
      } while (frozen);
      waits.push({ node, wall });
    }
    const wait = waits[active];
    return wait.node.state.players[side].actionId === action ? wait : null;
  };
}

export function forecastTimeline(state, side, data, metadata) {
  const session = new ForecastSession(state, side, data, metadata, Boolean(metadata));
  return {
    root: session.root,
    child: (parent, word) => session.fork(parent, word),
    waitNode: (state) => session.waitNode(state),
    receipt: (parent, word) => session.legacyReceipt(parent, word),
    terminal(parent, word, macro, ids) {
      if (macro >= 5 && macro <= 10) return session.projectAction(parent, word, 'jump');
      if (!ids || macro < 28 || macro > 39) return;
      return session.projectAction(parent, word, macro < 34 ? 'a' : macro < 37 ? 'b' : 'c');
    },
  };
}
