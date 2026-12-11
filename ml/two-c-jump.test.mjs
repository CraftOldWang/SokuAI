import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData } from '../battle/engine.mjs';
import { decodeEgoAction } from './features.mjs';
import { createTwoCController } from './two-c-jump.mjs';
import { startYoumuDeckMatch } from './youmu-decks.mjs';

const data = await loadMatchData(5, 5);
test('2C controller realizes the three relative jumps at the requested frame on both sides', () => {
  for (const side of [0, 1]) {
    for (const age of [25, 29]) {
      for (const jump of [208, 209, 210]) {
        const step = (s, word) =>
          advance(s, side === 0 ? word : 0, side === 1 ? word : 0, data, {});
        let s = step(startYoumuDeckMatch(data, 1), 66);
        assert.equal(s.players[side].actionId, 412);
        const entered = s.frame;
        const model = {
          scale: Array(5).fill(1),
          bandwidth: 1,
          examples: [[Array(5).fill(0), jump, age]],
        };
        const control = createTwoCController(model, () => 0.5);
        while (s.players[side].actionId === 412 && s.frame - entered < 60) {
          const command = { dir9: 5, buttons6: 63 };
          control(s, side, Array(6).fill(0), Array(4).fill(0), command);
          s = step(s, decodeEgoAction(command.dir9, command.buttons6, s.players[side].direction));
        }
        assert.equal(s.players[side].actionId, jump);
        assert.equal(s.frame - entered, age);
      }
    }
  }
});
