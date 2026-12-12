// 验证双方视角、手牌、弹幕和受身状态能正确编码为模型观测。
import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../../battle/engine.mjs';
import {
  Ga as intro,
  D as writePlayerI16,
  $ as grazeOffset,
  _K as managedObjects,
  Ip as objectAnimation,
  Eb as context,
  sa as setAction,
  ba as weatherOffset,
  ua as drawCard,
  y as readPlayerI16,
  eB as remainingCollisions,
} from '../../battle/game-rules.mjs';
import {
  A,
  C,
  ENV_DIM_V2,
  SELF_DIM_V2,
  extractActionMaskV2,
  extractButtonSupervisionMaskV2,
  extractEnvFeaturesV2,
  extractSelfFeaturesV2,
  macroEnvFeatures,
  B,
  D,
  RIGHT,
  CARD_EMBED_VOCAB,
  HAND_SLOTS,
  MACRO_V3_SELF_DIM,
  MACRO_V3_ENV_DIM,
  MACRO_V4_SELF_DIM,
  MACRO_V4_ENV_DIM,
  canScheduleCardCycle,
  extractHandCardTokens,
  BC,
  MACRO_V5_ENV_DIM,
  MACRO_V5_SELF_DIM,
} from '../../ml/features.mjs';
import { extractMacroExtraFeatures } from '../../ml/macros.mjs';

{
  const data = await loadMatchData(5, 5);

  test('V2 allows a new press and supervises a buffered input during hitstop', () => {
    let state = advance(startMatch(data), A, 0, data);
    state.players[0].hitstop = 3;

    assert.equal(extractActionMaskV2(state, 0).btnMask, 0b111111);
    assert.equal(extractButtonSupervisionMaskV2(state, 0) & 0b000100, 0);

    state = advance(state, C, 0, data);
    state = advance(state, 0, 0, data);
    assert.equal(state.players[0].inputData.keyInput.c, 0);
    assert.equal(state.players[0].inputData.bufferedKeyInput.c, 1);
    assert.equal(extractButtonSupervisionMaskV2(state, 0) & 0b000100, 0b000100);

    state.matchState = intro;
    assert.equal(extractActionMaskV2(state, 0).btnMask, 0);
  });

  test('V2 observes both hands and differentiates contacts and timed defense', () => {
    const state = startMatch(data);
    const [self, enemy] = state.players;
    self.hand.cards.push({ id: 0, cost: 1 }, { id: 111, cost: 1 });
    enemy.hand.cards.push({ id: 212, cost: 5 });
    self.collisionType = 1;
    enemy.collisionType = 2;
    writePlayerI16(enemy, grazeOffset, 30);

    const selfFeatures = extractSelfFeaturesV2(state, 0);
    const envFeatures = extractEnvFeaturesV2(state, 0);
    assert.equal(selfFeatures.length, SELF_DIM_V2);
    assert.equal(envFeatures.length, ENV_DIM_V2);
    assert.deepEqual(Array.from(selfFeatures.subarray(35, 41)), [
      1,
      0,
      Math.fround(1 / 5),
      1,
      Math.fround(111 / 255),
      Math.fround(1 / 5),
    ]);
    assert.deepEqual(Array.from(envFeatures.subarray(45, 48)), [1, Math.fround(212 / 255), 1]);
    assert.deepEqual(Array.from(selfFeatures.subarray(50, 52)), [1, 0]);
    assert.deepEqual(Array.from(envFeatures.subarray(60, 65)), [0, 1, 0, 0, 0.5]);

    // A supplied previous input cannot leak into V2 observations.
    assert.deepEqual(extractSelfFeaturesV2(state, 0, 0x3ff), selfFeatures);
  });

  test('macro observations append the opposing character in either perspective', async () => {
    const state = startMatch(await loadMatchData(5, 19), 5, 7, 14, 19);
    for (const side of [0, 1]) {
      const legacy = macroEnvFeatures(state, side, 71);
      const extended = macroEnvFeatures(state, side, 91);
      assert.deepEqual(extended.slice(0, 71), legacy);
      assert.deepEqual(
        [...extended.slice(71)],
        Array.from({ length: 20 }, (_, i) => Number(i === (side ? 5 : 19))),
      );
    }
  });
}

{
  const YOUMU = 5,
    SAKUYA = 2,
    REIMU = 0;
  const data = await loadMatchData([YOUMU, SAKUYA, REIMU]);
  const match = (opponent) => startMatch(data, YOUMU, 7, 14, opponent);
  const tick = (state, p1 = 0, p2 = 0) => advance(state, p1, p2, data, {});
  const envV4 = (state, side = 0) => macroEnvFeatures(state, side, MACRO_V4_ENV_DIM, data);
  const ownStart = MACRO_V3_ENV_DIM + 6 * 12;
  const countFeature = (count) => Math.fround(Math.log1p(count) / Math.log1p(24));

  test('V4 preserves feature prefixes and encodes ordered hand slots and readiness', () => {
    const state = match(SAKUYA);
    const player = state.players[0];
    player.hand.cards = [
      { id: 0, cost: 1 },
      { id: 100, cost: 1 },
      { id: 203, cost: 5 },
      { id: 202, cost: 4 },
    ];
    state.players[1].hand.cards = [null, { id: 255 }, { id: 256 }, { id: -1 }, { id: 100.5 }];
    const { selfCards, oppCards } = extractHandCardTokens(state, 0);
    assert.equal(CARD_EMBED_VOCAB, 257);
    assert.equal(HAND_SLOTS, 5);
    assert.deepEqual(selfCards, new Uint16Array([1, 101, 204, 203, 0]));
    assert.deepEqual(oppCards, new Uint16Array([0, 256, 0, 0, 0]));
    assert.deepEqual(extractHandCardTokens(state, 1), { selfCards: oppCards, oppCards: selfCards });

    const selfV3 = [
      ...extractSelfFeaturesV2(state, 0),
      ...extractMacroExtraFeatures(state, 0, { v3: true, data }),
    ];
    const selfV4 = () => [
      ...extractSelfFeaturesV2(state, 0),
      ...extractMacroExtraFeatures(state, 0, { v4: true, data }),
    ];
    const self = selfV4();
    assert.equal(self.length, MACRO_V4_SELF_DIM);
    assert.equal(self.length, 138);
    assert.deepEqual(self.slice(0, MACRO_V3_SELF_DIM), selfV3);
    assert.ok(self.every(Number.isFinite));
    assert.deepEqual(self.slice(100, 107), [1, Math.fround(0.2), 1, 0, 0, 1, 0]);
    assert.deepEqual(self.slice(107, 114), [1, Math.fround(0.2), 1, 0, 1, 0, 0.25]);
    assert.deepEqual(self.slice(114, 121), [1, 1, 0, 1, 0, 0, 0.5]);
    assert.deepEqual(self.slice(128, 135), [0, 0, 0, 0, 0, 0, 1]);
    assert.deepEqual(self.slice(135), [0, Math.fround(0.6), 1]);
    writePlayerI16(player, weatherOffset, 2);
    assert.deepEqual(selfV4().slice(135), [0, Math.fround(0.4), 1]);
    player.hitstop = 3;
    assert.ok(canScheduleCardCycle(state, 0));
    assert.equal(selfV4()[137], 0);
    player.mem[2102] = 1;
    assert.equal(canScheduleCardCycle(state, 0), false);

    const env = envV4(state);
    assert.equal(env.length, 190);
    assert.ok(env.every(Number.isFinite));
    assert.deepEqual(
      env.slice(0, MACRO_V3_ENV_DIM),
      macroEnvFeatures(state, 0, MACRO_V3_ENV_DIM, data),
    );
  });

  test('live Sakuya needles group by action and leave a slot for the higher priority C shots', () => {
    let state = match(SAKUYA);
    state.players[0].positionX = 100;
    state.players[1].positionX = 1180;
    for (let frame = 1; frame <= 79; frame++) {
      // Sakuya releases five waves of B needles, then starts 5C after recovery.
      state = tick(state, 0, frame === 1 ? B : frame >= 37 && frame % 2 === 1 ? C : 0);
    }
    const env = envV4(state);
    const cShot = env.slice(102, 114),
      bNeedles = env.slice(114, 126);
    assert.equal(cShot[0], 1);
    assert.equal(bNeedles[0], 1);
    assert.equal(cShot[1], countFeature(7));
    assert.equal(bNeedles[1], countFeature(12));
    assert.ok(bNeedles[2] < cShot[2]);
    assert.ok(bNeedles[4] < 0 && bNeedles[10] > 0);
    assert.ok(bNeedles[6] > 0);
    assert.equal(cShot[7], (20 + 1) / 32);
    assert.equal(bNeedles[7], (10 + 1) / 32);
    assert.equal(bNeedles[8], 0);
    assert.equal(bNeedles[9], Math.fround(100 / 1000));
    assert.ok(env.slice(126, ownStart).every((value) => value === 0));
    assert.ok(env.slice(ownStart).every((value) => value === 0));

    const own = envV4(state, 1).slice(ownStart);
    assert.equal(own[1], cShot[1]);
    assert.equal(own[9], bNeedles[1]);
    assert.equal(own[2], -cShot[2]);
    assert.equal(own[4], -cShot[4]);
    assert.equal(own[7], 1);
    assert.equal(own[15], 1);
  });

  test('spent needles disappear from V4 clusters on the frame they clash or are grazed', () => {
    for (const { word, frame, type, before, after } of [
      { word: B, frame: 35, type: 8, before: 15, after: 14 },
      { word: D | RIGHT, frame: 20, type: 6, before: 3, after: 0 },
    ]) {
      let state = match(SAKUYA);
      for (let i = 1; i < frame; i++)
        state = tick(state, i === 1 || type === 6 ? word : 0, i === 1 ? B : 0);
      assert.equal(envV4(state)[103], countFeature(before));
      state = tick(state, type === 6 ? word : 0);
      const spent = managedObjects(state.objectManagers[1]).filter(
        (o) => o.actionId === 800 && o.collisionType === type,
      );
      assert.equal(spent.length, before - after);
      assert.equal(envV4(state)[103], countFeature(after));
    }
  });

  test('ungrazeable projectile clusters read the currently active engine pose', () => {
    let state = match(REIMU);
    setAction(context(state, data, {}), state.players[1], 571);
    for (let i = 0; i < 38; i++) state = tick(state);
    const attack = managedObjects(state.objectManagers[1]).find((o) => o.actionId === 827);
    const { frame } = objectAnimation({ state, data }, attack);
    assert.ok(frame.attackBoxes.length > 0);
    assert.equal(frame.attackFlags.grazable, false);
    const env = envV4(state);
    assert.equal(env[102], 1);
    assert.equal(env[109], attack.collisionLimit / 32);
    assert.equal(env[110], 1);
    assert.equal(env[111], Math.fround(frame.traits.damage / 1000));
  });
}

{
  const data = await loadMatchData([0, 2, 5, 6]);
  const tick = (s, word = 0) => advance(s, word, 0, data, {});
  const env = (s, side = 0) => macroEnvFeatures(s, side, MACRO_V5_ENV_DIM, data);
  function match(opponent = 5) {
    const state = startMatch(data, 5, 7, 14, opponent);
    state.players[0].positionX = 100;
    state.players[1].positionX = 1180;
    return state;
  }

  for (const [spell, duration, cost, locked] of [
    [602, 240, 2, 1],
    [605, 600, 5, 0],
  ]) {
    test(`V5 reads the full live clone countdown for spell ${spell}`, () => {
      let state = match();
      const p = state.players[0];
      p.deck = [spell - 400, ...Array(19).fill(0)];
      for (let i = 0; i < cost; i++) assert.ok(drawCard(context(state, data, {}), p));
      const countdown = [];
      let cast = false;
      for (let i = 0; i < duration + 90; i++) {
        state = tick(state, i === 0 ? BC : 0);
        const self = state.players[0],
          timer = readPlayerI16(self, 2262);
        cast ||= self.actionId === spell;
        const base = extractSelfFeaturesV2(state, 0);
        const v5 = [...base, ...extractMacroExtraFeatures(state, 0, { data, v5: true })];
        assert.equal(v5.length, MACRO_V5_SELF_DIM);
        assert.deepEqual(v5.slice(0, 138), [
          ...base,
          ...extractMacroExtraFeatures(state, 0, { data, v4: true }),
        ]);
        assert.deepEqual(v5.slice(138), [
          +(timer > 0),
          Math.fround(timer / 600),
          timer > 0 ? locked : 0,
          +(timer > 0 || !!self.mem[2257]),
        ]);
        if (timer > 0) countdown.push(timer);
      }
      assert.ok(cast);
      assert.deepEqual(
        countdown,
        Array.from({ length: duration }, (_, i) => duration - i),
      );
      state.players[0].mem[2257] = 1;
      assert.deepEqual(
        [...extractMacroExtraFeatures(state, 0, { data, v5: true }).slice(-4)],
        [0, 0, 0, 1],
      );
    });
  }

  test('V5 separates live projectile durability and priority on both sides', () => {
    for (const [opponent, action, shot, count, hits, priority] of [
      [0, 571, 827, 1, 4, 0],
      [2, 410, 803, 7, 1, 20],
    ]) {
      let state = match(opponent);
      setAction(context(state, data, {}), state.players[1], action);
      for (let i = 0; i < 38; i++) state = tick(state);
      const shots = managedObjects(state.objectManagers[1]).filter(
        (obj) =>
          obj.actionId === shot &&
          obj.collisionType === 0 &&
          objectAnimation({ state, data }, obj)?.frame.attackBoxes.length,
      );
      assert.equal(shots.length, count);
      for (const obj of shots) {
        assert.equal(remainingCollisions(obj), hits);
        const { sequence } = objectAnimation({ state, data }, obj);
        assert.equal(((sequence.actionLock || sequence.moveLock) << 16) >> 16, priority);
      }
      for (const side of [0, 1]) {
        const obs = env(state, side),
          old = macroEnvFeatures(state, side, MACRO_V4_ENV_DIM, data);
        assert.equal(obs.length, 215);
        assert.deepEqual(obs.slice(0, 102), old.slice(0, 102));
        for (let i = 0; i < 6; i++)
          assert.deepEqual(
            obs.slice(102 + i * 15, 114 + i * 15),
            old.slice(102 + i * 12, 114 + i * 12),
          );
        for (let i = 0; i < 2; i++)
          assert.deepEqual(
            obs.slice(192 + i * 10, 200 + i * 10),
            old.slice(174 + i * 8, 182 + i * 8),
          );
        const tier = Math.min(1, priority / 16);
        if (side === 0)
          assert.deepEqual(
            [...obs.slice(114, 117)],
            [hits / 16, Math.fround(Math.log1p(hits * count) / Math.log1p(64)), tier],
          );
        else assert.deepEqual([...obs.slice(200, 202)], [hits / 16, tier]);
      }
    }
  });

  test('V5 tracks ground bounce through wakeup, hit limit and uncancellable recovery', () => {
    let state = match(6);
    setAction(context(state, data, {}), state.players[1], 89);
    const seen = new Set();
    for (let i = 0; i < 240; i++) {
      const id = state.players[1].actionId;
      seen.add(id);
      assert.equal(env(state)[213], +(id !== 0), 'action ' + id);
      if (id === 0) break;
      state = tick(state);
    }
    for (const id of [89, 97, 98, 199, 0]) assert.ok(seen.has(id), 'missing action ' + id);
    const opp = state.players[1];
    for (const [id, limit, expected] of [
      [50, 99, [0, 0, 0]],
      [50, 100, [1, 0, 0]],
      [98, 100, [1, 1, 0]],
      [197, 100, [0, 1, 0]],
      [198, 100, [0, 1, 0]],
      [99, 100, [1, 0, 0]],
      [564, 0, [0, 0, 1]],
    ]) {
      setAction(context(state, data, {}), opp, id);
      opp.realLimit = limit;
      assert.deepEqual([...env(state).slice(212)], expected, 'action ' + id);
    }
    opp.poseCancellable = true;
    assert.equal(env(state)[214], 0);
    opp.poseCancellable = false;
    opp.collisionType = 1;
    assert.equal(env(state)[214], 0);
  });
}
