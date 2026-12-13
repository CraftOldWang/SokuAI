import assert from 'node:assert/strict';
import test from 'node:test';
import { INPUT_BITS } from '../../battle/constants/common.ts';
import { loadMatchData, startMatch } from '../../battle/engine.ts';
import { hasCounterProration, hitHistory } from '../../battle/queries/hit-history.ts';
import { isOnGround } from '../../battle/queries/index.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';

const data = await loadMatchData();
const { A, B, C, RIGHT, UP } = INPUT_BITS;

test('real counter starter, normal follow-up and combo reset use separate lifetimes', () => {
  const state = startMatch(data);
  state.players[0].positionX = 1185;
  state.players[1].positionX = 1225;
  const runtime = new LocalSimulatorRuntime(state, data);
  let history = hitHistory(state);
  const initial = history;
  const counterFlags = () => [history[0].lastHitWasCounter, history[0].comboStartedOnCounter];

  for (let tick = 0; tick <= 170; tick++) {
    const input =
      tick === 0
        ? RIGHT | A
        : tick === 16
          ? RIGHT | C
          : tick >= 125 && tick < 151
            ? RIGHT
            : tick === 160
              ? A
              : 0;
    const { events } = runtime.step(input, tick === 0 ? B : 0);
    history = hitHistory(state, history, events);
    const hits = events.filter((event) => event.kind === 'hit_landed');

    if (tick === 15) {
      assert.deepEqual(
        hits.map((event) => [event.attacker, event.isCounter]),
        [[0, true]],
      );
      assert.deepEqual(counterFlags(), [true, true]);
      assert.equal(history[1].lastHitWasCounter, false);
      assert.equal(hasCounterProration(state.players[0]), true);
      // Restoration in mid-combo has the modifier but no observed contact.
      assert.equal(hitHistory(state)[0].lastHitWasCounter, false);
      assert.equal(hitHistory(state)[0].comboStartedOnCounter, false);
    } else if (tick === 16) {
      assert.deepEqual(hits, []);
      assert.deepEqual(counterFlags(), [true, true]);
    } else if (tick === 52) {
      assert.deepEqual(
        hits.map((event) => [event.attacker, event.isCounter]),
        [[0, false]],
      );
      assert.equal(state.players[0].comboCount, 2);
      assert.equal(hasCounterProration(state.players[0]), true);
      assert.deepEqual(counterFlags(), [false, true]);
    } else if (tick === 130) {
      assert.deepEqual(counterFlags(), [false, false]);
      assert.equal(hasCounterProration(state.players[0]), true);
    } else if (tick === 170) {
      assert.ok(events.some((event) => event.kind === 'combo_reset' && event.attacker === 0));
      assert.deepEqual(
        hits.map((event) => [event.attacker, event.isCounter]),
        [[0, false]],
      );
      assert.equal(state.players[0].comboCount, 1);
      assert.equal(hasCounterProration(state.players[0]), false);
      assert.deepEqual(counterFlags(), [false, false]);
    }
  }

  assert.equal(initial[0].lastHitWasCounter, false);
  assert.equal(initial[0].comboStartedOnCounter, false);
});

test('a real airborne crossing latches through the jump and clears on landing', () => {
  const state = startMatch(data);
  state.players[0].positionX = 600;
  state.players[1].positionX = 642;
  const runtime = new LocalSimulatorRuntime(state, data);
  let history = hitHistory(state);
  let airborne = false;
  let crossed = false;
  let landed = false;
  for (let tick = 0; tick < 90; tick++) {
    const { events } = runtime.step(tick === 0 ? UP | RIGHT : RIGHT, 0);
    history = hitHistory(state, history, events);
    const [self, opponent] = state.players;
    if (!isOnGround({ state, data }, self)) {
      airborne = true;
      crossed ||= self.positionX > opponent.positionX;
      assert.equal(history[0].crossedDuringAirMove, crossed);
      assert.equal(history[1].crossedDuringAirMove, false);
    } else {
      assert.equal(history[0].crossedDuringAirMove, false);
      if (airborne) {
        landed = true;
        break;
      }
    }
  }
  assert.ok(airborne && crossed && landed);
});
