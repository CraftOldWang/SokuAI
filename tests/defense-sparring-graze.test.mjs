import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, sa as setAction } from '../battle/game-rules.mjs';
import { createDefenseSparringAgent } from '../ml/defense-sparring.mjs';

const data = await loadMatchData(5, 5);
const agent = () =>
  createDefenseSparringAgent({
    side: 1,
    charId: 5,
    data,
    rng: () => 0.5,
    profile: { mash: 0, punish: 0, graze: 1, escape: 0, accuracy: 1 },
  });

test('sparring blocks j.6A, dashes through a gapped j.6C and jabs recovery', () => {
  let state = startMatch(data);
  state.players[0].positionX = 500;
  state.players[0].positionY = 65;
  state.players[0].speedY = -2;
  state.players[1].positionX = 630;
  setAction(context(state, data, {}), state.players[0], 307);
  const bot = agent(),
    contacts = [];
  const stats = {
    event(e) {
      contacts.push(e);
    },
  };
  let canceled = false,
    dashed = false,
    jabbed = false;
  for (let i = 0; i < 80; i++) {
    const attacker = state.players[0];
    const cancel = !canceled && attacker.actionId === 307 && attacker.collisionType !== 0;
    canceled ||= cancel;
    state = advance(state, cancel ? 72 : 0, bot.word(state), data, { stats });
    dashed ||= state.players[0].actionId === 415 && state.players[1].actionId === 200;
    jabbed ||= dashed && state.players[1].actionId === 300;
    if (contacts.some((e) => e.kind === 'hit' && e.side === 1 && e.actionId === 415)) break;
  }
  assert.ok(canceled && dashed && jabbed);
  const block = contacts.findIndex(
    (e) => e.kind === 'blockedContact' && e.side === 1 && e.actionId === 307,
  );
  const graze = contacts.findIndex(
    (e) => e.kind === 'projectileGrazed' && e.side === 1 && e.actionId === 899,
  );
  const punish = contacts.findIndex((e) => e.kind === 'hit' && e.side === 1 && e.actionId === 415);
  assert.ok(block >= 0 && block < graze && graze < punish);
  assert.equal(state.players[1].hp, 10000);
});

test('sparring guards an immediately overlapping 2C projectile during j.6C startup', () => {
  let state = startMatch(data);
  state.players[0].positionX = 500;
  state.players[1].positionX = 800;
  for (let i = 0; i < 39; i++) state = advance(state, i === 0 ? 66 : 0, 0, data, {});
  // Move the defender into the path of a real 2C bullet to isolate its cover.
  Object.assign(state.players[0], { positionY: 65, direction: -1 });
  Object.assign(state.players[1], { positionX: 407, direction: 1 });
  setAction(context(state, data, {}), state.players[0], 415);
  assert.equal(state.players[1].actionId, 0);
  const bot = agent(),
    contacts = [];
  const stats = {
    event(e) {
      if (e.kind === 'projectileBlocked') contacts.push(e);
    },
  };
  for (let i = 0; i < 8; i++) {
    const word = bot.word(state);
    assert.equal(word, 4);
    state = advance(state, 0, word, data, { stats });
  }
  assert.ok(contacts.some((e) => e.side === 1 && e.actionId === 801));
});
