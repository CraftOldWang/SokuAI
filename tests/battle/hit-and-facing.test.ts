import assert from 'node:assert/strict';
import test from 'node:test';
import { ACTION_ID, DIRECTION, INPUT_BITS } from '../../battle/constants/common.ts';
import { advance, loadMatchData, replayStepper, startMatch } from '../../battle/engine.ts';
import { setForecastAction } from '../../battle/forecast/index.ts';
import { hitAndFacing, readActorInt16 } from '../../battle/queries/index.ts';
import { cloneBattleState } from '../../battle/state.ts';

const { A, D, LEFT, RIGHT, UP } = INPUT_BITS;
const data = await loadMatchData();

function matchAt(opponentX: number) {
  const state = startMatch(data);
  state.players[0].positionX = 600;
  state.players[1].positionX = opponentX;
  return state;
}

test('Youmu crosses up in Flight 214 and turns on release at the engine timer threshold', () => {
  const state = matchAt(690);
  const self = state.players[0];
  const step = replayStepper(state, data);
  for (let tick = 0; tick <= 29; tick++) step(tick === 0 ? UP : tick >= 10 ? RIGHT | D : 0, 0);
  assert.equal(self.actionId, ACTION_ID.FLY);
  assert.equal(self.sequenceId, 2);
  assert.equal(readActorInt16(self, 0x7d6), 7);
  const early = hitAndFacing(state, 0, data);
  assert.equal(early.isOpponentBehind, true);
  assert.equal(early.flightTurnOnRelease, true);
  assert.equal(early.flightReleaseReady, false);
  assert.equal(early.airTurnAvailableNextTick, false);
  assert.equal(early.framesUntilTurnWindow, 4 / 24);
  assert.equal(advance(state, 0, 0, data).players[0].direction, DIRECTION.RIGHT);

  // Spirit depletion also ends Flight while D is held, before the release timer is ready.
  const depleted = cloneBattleState(state);
  depleted.players[0].spirit = 0;
  assert.equal(hitAndFacing(depleted, 0, data).flightReleaseReady, true);
  assert.equal(advance(depleted, RIGHT | D, 0, data).players[0].direction, DIRECTION.LEFT);

  for (let i = 0; i < 3; i++) step(RIGHT | D, 0);
  assert.equal(readActorInt16(self, 0x7d6), 10);
  const soon = hitAndFacing(state, 0, data);
  assert.equal(soon.flightReleaseReady, false);
  assert.equal(soon.airTurnAvailableNextTick, true);
  assert.equal(advance(state, 0, 0, data).players[0].direction, DIRECTION.LEFT);

  step(RIGHT | D, 0);
  assert.equal(self.direction, DIRECTION.RIGHT);
  assert.equal(readActorInt16(self, 0x7d6), 11);
  const ready = hitAndFacing(state, 0, data);
  assert.equal(ready.flightReleaseReady, true);
  assert.equal(ready.airTurnAvailableNextTick, true);
  assert.equal(ready.framesUntilTurnWindow, 1 / 24);

  step(0, 0);
  assert.equal(self.actionId, ACTION_ID.FLY);
  assert.equal(self.sequenceId, 6);
  assert.equal(self.direction, DIRECTION.LEFT);
  const released = hitAndFacing(state, 0, data);
  assert.equal(released.isOpponentBehind, false);
  assert.equal(released.flightTurnOnRelease, false);
  assert.equal(released.flightReleaseReady, false);
  assert.equal(released.framesUntilTurnWindow, -1);
});

for (const [name, direction, actionId, opponentX, tapTick, dashStart, turnTick] of [
  ['j66', RIGHT, ACTION_ID.AIR_DASH_FORWARD, 690, 10, 13, 39],
  ['j44', LEFT, ACTION_ID.AIR_DASH_BACKWARD, 665, 17, 19, 34],
] as const) {
  test(`Youmu ${name} turns on entry to sequence 2`, () => {
    const state = matchAt(opponentX);
    const self = state.players[0];
    const step = replayStepper(state, data);
    const opponentWord = (tick: number) =>
      name === 'j44' && (tick === 10 || tick >= 12) ? LEFT : 0;
    for (let tick = 0; tick < turnTick; tick++) {
      step(
        tick === 0 ? UP : tick === tapTick || tick === tapTick + 2 ? direction : 0,
        opponentWord(tick),
      );
      if (tick < dashStart) continue;
      const facing = hitAndFacing(state, 0, data);
      assert.equal(self.actionId, actionId);
      assert.ok(self.sequenceId < 2);
      assert.equal(self.direction, DIRECTION.RIGHT);
      assert.equal(facing.airDashTurnPending, true);
      assert.equal(facing.airTurnAvailableNextTick, tick === turnTick - 1);
      assert.equal(facing.framesUntilTurnWindow, Math.min((turnTick - tick) / 24, 1));
    }
    assert.equal(hitAndFacing(state, 0, data).isOpponentBehind, true);

    const frozen = cloneBattleState(state);
    frozen.players[0].hitstop = 2;
    const stepFrozen = replayStepper(frozen, data);
    assert.equal(hitAndFacing(frozen, 0, data).framesUntilTurnWindow, 3 / 24);
    assert.equal(hitAndFacing(frozen, 0, data).airTurnAvailableNextTick, false);
    stepFrozen(0, opponentWord(turnTick));
    stepFrozen(0, opponentWord(turnTick + 1));
    assert.equal(frozen.players[0].sequenceId, 1);
    assert.equal(hitAndFacing(frozen, 0, data).airTurnAvailableNextTick, true);

    step(0, opponentWord(turnTick));
    assert.equal(self.sequenceId, 2);
    assert.equal(self.direction, DIRECTION.LEFT);
    const turned = hitAndFacing(state, 0, data);
    assert.equal(turned.airDashTurnPending, false);
    assert.equal(turned.airTurnAvailableNextTick, false);
    assert.equal(turned.framesUntilTurnWindow, -1);
  });
}

test('Opponent reaction flags match sourced actions and air-tech input follows the engine gate', () => {
  const state = matchAt(720);
  const actionsByFlag = {
    wallBouncePending: [74, 75],
    wallBounceActive: [76, 78],
    groundBouncePending: [88],
    groundBounceActive: [89],
    knockdownActive: [97, 98],
  } as const;
  assert.equal(hitAndFacing(state, 0, data).reactionKnown, false);
  for (const [actionId, flag] of Object.entries(actionsByFlag).flatMap(([flag, ids]) =>
    ids.map((id) => [id, flag] as const),
  )) {
    setForecastAction(state, data, 1, actionId);
    const reaction = hitAndFacing(state, 0, data);
    assert.equal(reaction.reactionKnown, true);
    for (const key of Object.keys(actionsByFlag) as (keyof typeof actionsByFlag)[])
      assert.equal(reaction[key], key === flag);
  }
  const airState = matchAt(720);
  const opp = airState.players[1];
  opp.positionY = 180;
  setForecastAction(airState, data, 1, ACTION_ID.HITSTUN_AIR_MEDIUM);
  opp.untech = 1;
  const step = replayStepper(airState, data);
  assert.equal(hitAndFacing(airState, 0, data).airTechAvailable, false);
  step(0, LEFT | A);
  assert.equal(opp.actionId, ACTION_ID.HITSTUN_AIR_MEDIUM);
  assert.equal(hitAndFacing(airState, 0, data).airTechAvailable, true);
  step(0, LEFT | A);
  assert.equal(opp.actionId, ACTION_ID.AIR_TECH_FORWARD);
  assert.equal(hitAndFacing(airState, 0, data).airTechAvailable, false);
});
