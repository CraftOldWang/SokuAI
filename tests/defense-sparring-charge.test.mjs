import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, sa as setAction } from '../battle/game-rules.mjs';
import { createDefenseSparringAgent } from '../ml/defense-sparring.mjs';
import { hasCoverShot } from '../ml/myon.mjs';

const data = await loadMatchData([5, 7]);
const profiles = [
  ['iron_turtle', 'iron_turtle'],
  ['defense-sparring', { mash: 0, punish: 0, escape: 1 }],
];

function start() {
  const state = startMatch(data, 5, 7, 14, 7);
  state.players[0].positionX = 500;
  state.players[1].positionX = 555;
  return state;
}

function agent(profile) {
  return createDefenseSparringAgent({ side: 1, charId: 7, data, rng: () => 0.5, profile });
}

function activeHitbox(object) {
  const poses = data.actionSequences(5, object.actionId).sequences[object.sequenceId]?.poses;
  return !!poses?.[object.framePoseId ?? object.poseId]?.hitBoxes.length;
}

for (const [name, input, actionId] of [
  ['6A', 24, 302],
  ['3A', 26, 304],
]) {
  for (const [profileName, profile] of profiles) {
    test(`${profileName} interrupts naked charged ${name} before the active hitbox`, () => {
      const bot = agent(profile);
      let state = start();
      const counters = [];
      const stats = {
        event(e) {
          if (e.kind === 'counterHit') counters.push([e.side, e.actionId]);
        },
      };
      for (let frame = 0; frame < 20 && !counters.length; frame++) {
        assert.equal(activeHitbox(state.players[0]), false);
        state = advance(state, input, bot.word(state), data, { stats });
      }
      assert.deepEqual(counters, [[1, actionId]]);
    });

    test(`${profileName} guards charged ${name} under live 2C cover at low spirit`, () => {
      let state = start();
      for (let frame = 0; frame < 31; frame++) {
        state = advance(state, frame === 0 ? 66 : 0, 0, data, {});
      }
      // Isolate the pressure decision while the engine's 2C bullets are still live.
      setAction(context(state, data, {}), state.players[0], 0);
      for (let frame = 0; frame < 2; frame++) state = advance(state, input, 8, data, {});
      const [attacker, defender] = state.players;
      defender.spirit = 200;
      assert.equal(attacker.actionId, actionId);
      assert.equal(attacker.mem[2036], 1);
      assert.equal(activeHitbox(attacker), false);
      assert.ok(defender.actionId <= 5);
      assert.ok(
        state.objectManagers[0].slots.some(
          (object) =>
            object?.actionId === 801 &&
            object.sequenceId === 0 &&
            object.collisionLimit > 0 &&
            object.collisionType === 0 &&
            activeHitbox(object) &&
            Math.abs(object.positionX - defender.positionX) <= 155 &&
            Math.abs(object.positionY - defender.positionY) <= 150,
        ),
      );
      assert.equal(agent(profile).word(state) & ~2, 8);
    });
  }
}

test('iron_turtle high jumps away from a naked charge at low spirit', () => {
  let state = start();
  for (let frame = 0; frame < 2; frame++) state = advance(state, 24, 0, data, {});
  state.players[1].spirit = 200;
  const bot = agent('iron_turtle');
  assert.equal(bot.word(state), 2);
  state = advance(state, 24, 2, data, {});
  state = advance(state, 24, bot.word(state), data, {});
  assert.equal(state.players[1].actionId, 208);
});

test('iron_turtle uses down border escape against a naked charge in guardstun', () => {
  let state = start();
  for (let frame = 0; frame < 20 && state.players[1].actionId < 150; frame++) {
    state = advance(state, frame === 0 ? 18 : 0, 10, data, {});
  }
  while (state.players[0].hitstop || state.players[1].hitstop) {
    state = advance(state, 0, 10, data, {});
  }
  setAction(context(state, data, {}), state.players[0], 0);
  for (let frame = 0; frame < 2; frame++) state = advance(state, 26, 8, data, {});
  assert.equal(state.players[0].actionId, 304);
  assert.equal(state.players[1].actionId, 154);
  const bot = agent('iron_turtle');
  for (const expected of [130, 2, 130]) {
    const word = bot.word(state);
    assert.equal(word, expected);
    state = advance(state, 26, word, data, {});
  }
  assert.equal(state.players[1].actionId, 220);
});

for (const [input, actionId, correction] of [
  [26, 304, 10],
  [24, 302, 8],
]) {
  test(`covered charge ${actionId} corrects an initial bad read and blocks for zero spirit damage`, () => {
    let state = start();
    for (let tick = 0; tick < 31; tick++) state = advance(state, tick === 0 ? 66 : 0, 8, data, {});
    setAction(context(state, data, {}), state.players[0], 0);
    assert.ok(hasCoverShot(state, 0));
    const bot = agent({ accuracy: 0, mash: 0, escape: 0 });
    let earlyRead = false,
      reacted = false,
      blocked = false,
      spiritDamage = 0;
    for (let tick = 0; tick < 75 && !blocked; tick++) {
      const word = bot.word(state);
      const p = state.players[0];
      if (
        tick >= 12 &&
        tick < 18 &&
        p.actionId === actionId &&
        p.sequenceId === 1 &&
        hasCoverShot(state, 0)
      ) {
        earlyRead ||= word !== correction;
      }
      if (tick >= 19 && p.actionId === actionId && p.sequenceId === 1 && hasCoverShot(state, 0)) {
        reacted = true;
        assert.equal(word, correction);
      }
      state = advance(state, input, word, data, {
        stats: {
          event(e) {
            bot.event(e);
            if (e.side === 1 && e.actionId === actionId) {
              blocked ||= e.kind === 'blockedContact';
              if (e.kind === 'spiritBlocked') spiritDamage += e.amount;
            }
          },
        },
      });
    }
    assert.ok(earlyRead && reacted && blocked);
    assert.equal(spiritDamage, 0);
  });
}
