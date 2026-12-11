import test from 'node:test';
import assert from 'node:assert/strict';
import {
  advance,
  loadMatchData,
  startMatch,
  observer,
  stepper,
  live,
  guard,
  zone,
} from './pressure-engine.mjs';
import { gapBin, netGap, minePerspective } from './pressure-mining.mjs';

test('stage walls, inclusive boundaries, and guard recovery on the contact tick', () => {
  assert.deepEqual([200, 201, 1079, 1080].map(zone), ['corner', 'mid', 'mid', 'corner']);
  assert.deepEqual([-2, 0, 1, 3, 4, 8, 9, 20, 21, null].map(gapBin), [
    '<=0',
    '<=0',
    '1..3',
    '1..3',
    '4..8',
    '4..8',
    '9..20',
    '9..20',
    '>20',
    'unmeasured',
  ]);
  assert.equal(netGap({ f: 10, recovery: 22 }, 27, [{ f: 25, id: 0 }]), 2);
  assert.equal(netGap({ f: 10, recovery: 22 }, 18, []), -4);
});

test('same-ID cancels, cover contacts and STOP are distinct observations', () => {
  const empty = () => ({ actions: [], contacts: [], events: [], exits: [], coverage: [] });
  const self = empty(),
    opp = empty();
  self.actions = [
    { f: 1, id: 303, round: 0, from: 2 },
    { f: 21, id: 303, round: 0, from: 303, delay: 2 },
  ];
  self.contacts = [
    { f: 8, start: 1 },
    { f: 28, start: 21 },
  ].map((c) => ({
    ...c,
    a: 303,
    guard: 150,
    round: 0,
    source: 303,
    handle: null,
    zone: 'mid',
    distance: 180,
    cover: false,
    recovery: c.f + 15,
  }));
  opp.exits = [
    { f: 23, id: 0 },
    { f: 43, id: 0 },
  ];
  self.coverage = [[24, 26]];
  const r = minePerspective(
    { sides: [self, opp], rounds: [{ first: 1, last: 125 }], inputs: 125 },
    0,
    { oppId: 5 },
  );
  assert.equal(r.episodes.length, 1);
  assert.equal(r.episodes[0].end, 88);
  const [a, b] = r.transitions;
  assert.equal(a.b, 303);
  assert.equal(a.delay, 2);
  assert.equal(a.gap, 5);
  assert.equal(a.intervalCover, true);
  assert.equal(a.myon, 'near');
  assert.equal(b.b, 'STOP/RESET');
});

test('22B accepted by both masks can lose its mailbox on 2C return tick', async () => {
  const data = await loadMatchData([5, 0]);
  const { extractMacroMasks } = await import('../../ml/macros.mjs');
  let state = startMatch(data, 5, 7, 14, 0);
  const h = state.objectManagers[0].slots.find(
    (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
  ).handle;
  for (let f = 1; f <= 85; f++) {
    state = advance(state, f === 1 ? 66 : 0, 0, data, {});
    if (f < 84) continue;
    let branch = state,
      spent = 0,
      sawStartup = false;
    for (const actionable of [true, false])
      assert.ok(extractMacroMasks(branch, 0, { data, actionable }).delayMask[49] & 1);
    for (let i = 0; i < 18; i++) {
      branch = advance(branch, [2, 0, 34][i] ?? 0, 0, data, {
        stats: {
          event: (e) => {
            if (e.kind === 'spiritSpent' && e.actionId === 560) spent += e.amount;
          },
        },
      });
      sawStartup ||= branch.players[0].actionId === 560;
    }
    assert.equal(sawStartup, true);
    assert.equal(spent, 200);
    assert.equal(live(branch, 0, h).sequenceId, f === 84 ? 0 : 8);
  }
});

test('observed in-place playback matches independent immutable steps through a live guard and Myon command', async () => {
  const data = await loadMatchData([5, 0]);
  let normal = startMatch(data, 5, 7, 14, 0);
  normal.players[0].positionX = 580;
  normal.players[1].positionX = 625;
  const fast = structuredClone(normal),
    obs = observer(data),
    step = stepper(fast, data, obs.stats);
  obs.sides[0].follower = fast.objectManagers[0].slots.find(
    (o) => o?.actionId === 899 && o.sequenceId === 0 && o.layer === -1,
  ).handle;
  const first = fast.frame;
  for (let t = 0; t < 140; t++) {
    const w = t === 0 ? 18 : t === 40 ? 66 : 0;
    globalThis.pressureTap = null;
    normal = advance(normal, w, 8, data, {});
    globalThis.pressureTap = obs.tap;
    obs.setState(fast);
    step(w, 8);
    obs.finalizeFrame(fast);
    if (t % 19 === 0) assert.deepEqual(fast, normal);
  }
  globalThis.pressureTap = null;
  assert.deepEqual(fast, normal);
  const c = obs.sides[0].contacts[0];
  assert.equal(c.a, 303);
  assert.ok(guard(c.guard));
  assert.equal(c.recovery, obs.sides[1].exits[0].f);
  const cmd = obs.sides[0].actions.find((x) => x.id === 412);
  assert.ok(cmd.firstProjectile > cmd.accepted && cmd.accepted > first);
});
