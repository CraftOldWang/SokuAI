/** ccb8181 的确定性回放。仅去掉计时，直接校验二进制协议中的观测、掩码和转移。 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { loadMatchData, startMatch, replayStepper } from '../../battle/engine.ts';
import { createLayout } from '../../features/index.ts';
import {
  buildOpponent,
  MacroEnv,
  WorkerRuntime,
  makeHello,
  encodePacket,
  decodePacket,
} from '../../env/index.ts';
import { createYoumuDecisionPlans, extractYoumuMacroMasks } from '../../macro/index.ts';
import { rewardFromRecipe } from '../../ml/train/rewards/index.ts';

const data = await loadMatchData(5, 5);
const layout = createLayout([
  'self',
  'environment',
  'actions',
  'cards',
  'projectiles',
  'myon',
  'macro-context',
  'combat-state',
  'move-timing',
  'projectile-threats',
]);

test('both seats retain all 55 macro/delay masks and accepted command bytes', () => {
  const hash = createHash('sha256');
  const state = startMatch(data, 5, 221, 14, 5);
  state.players[0].positionX = 585;
  state.players[1].positionX = 645;
  const tick = replayStepper(state, data);
  const decisionPlans = createYoumuDecisionPlans();
  for (let frame = 0; frame < 480; frame++) {
    for (const side of [0, 1] as const) {
      const masks = extractYoumuMacroMasks(state, side, { data, v5: true, decisionPlans });
      assert.equal(masks.macroMask.length, 55);
      assert.equal(masks.delayMask.length, 55);
      hash.update(masks.macroMask).update(masks.delayMask);
      for (const [i, row] of decisionPlans.rows.entries()) {
        if (!masks.macroMask[i] || !row.legal) continue;
        for (let b = 0; b < 6; b++) {
          if (!(masks.delayMask[i] & (1 << b))) continue;
          hash.update(
            new Int16Array([
              i,
              b,
              row.accepted[b],
              row.expected[b],
              row.lengths[b],
              Number(row.instant),
            ]),
          );
          hash.update(row.planWords.subarray(b * 5, b * 5 + row.lengths[b]));
        }
      }
    }
    tick(
      [2, 10, 40, 0, 8, 16, 0, 16, 0, 64][frame % 40] ?? 0,
      frame % 19 === 0 ? 16 : frame % 7 === 0 ? 4 : 0,
    );
  }
  assert.equal(
    hash.digest('hex'),
    'e9cc8bbeaec300da4370b3263b06ed0a89f18e69f6e4558d29c6138943d32f55',
  );
});

for (const observeForcedSpan of [false, true]) {
  test('ten-block worker transition bytes, observeForcedSpan=' + observeForcedSpan, async () => {
    const hash = createHash('sha256');
    const semantics = { resetOnRound: true, observeForcedSpan };
    let legacySpeed = 0,
      egoSpeed = 0;
    const env = new MacroEnv({
      observers: [
        {
          onFrame({ after }) {
            const [self, opp] = after.state.players;
            legacySpeed = Math.fround((opp.speedX * self.direction) / 20);
            egoSpeed = Math.fround((opp.speedX * opp.direction * self.direction) / 20);
          },
        },
      ],
      data,
      layout,
      semantics,
      horizon: 600,
      gamma: 0.997,
      retainFrames: false,
      emitForced: true,
      autoReset: false,
      opponent: await buildOpponent({ type: 'scripted', profile: 'masher' }),
      rewards: [rewardFromRecipe({ rewardTerms: ['winLoss', 'damage'] })],
    });
    const initial = startMatch(data, 5, 221, 14, 5);
    initial.players[0].positionX = 590;
    initial.players[1].positionX = 630;
    const first = env.reset({ kind: 'drill', initial, seed: 221 });
    let { macroMask, delayMask } = first.masks;
    const worker = new WorkerRuntime(0, new Map([[0, env]]), layout, semantics);
    await worker.request(
      encodePacket(
        { type: 'hello', hello: makeHello(layout, semantics), workerId: 0, requestId: 1 },
        layout,
      ),
    );
    let forced = 0,
      rewards = 0,
      longest = 0;
    for (let i = 0; i < 600; i++) {
      const preferred = [28, 1, 11, 30, 34, 32, 2, 6, 0][i % 9];
      const macroId = macroMask[preferred] ? preferred : macroMask.indexOf(1);
      const delayBucket = 31 - Math.clz32(delayMask[macroId]);
      const actions = [{ envId: 0, macroId, delayBucket }];
      const packet = decodePacket(
        await worker.request(
          encodePacket({ type: 'step', workerId: 0, requestId: i + 2, actions }, layout),
        ),
        layout,
      );
      assert.ok(packet.type === 'stepResult');
      const t = packet.transitions[0];
      const { dense, tokens, validityMask } = t.observation;
      assert.deepEqual(
        [dense.length, tokens.length, validityMask.length, t.macroMask.length, t.delayMask.length],
        [453, 32, 16, 55, 55],
      );
      // Verify the new D31 separately, then reconstruct the original packet for the pinned hash.
      for (const obs of [t.observation, t.finalObservation]) {
        if (!obs) continue;
        assert.equal(obs.dense[31], egoSpeed);
        obs.dense[31] = legacySpeed;
      }
      const legacy = encodePacket(
        { ...packet, telemetry: { ...packet.telemetry, simMs: 0 } },
        layout,
      );
      assert.equal(legacy.readUInt16LE(0), 7);
      legacy.writeUInt16LE(6, 0);
      if (t.terminated || t.truncated) {
        assert.ok(t.outcome);
        legacy.writeUInt32LE(legacy.readUInt32LE(12) - 1, 12);
      }
      hash.update(t.terminated || t.truncated ? legacy.subarray(0, -1) : legacy);
      forced += Number(t.forced && !t.terminated && !t.truncated);
      rewards += Number(t.reward !== 0);
      longest = Math.max(longest, t.durationFrames);
      if (t.terminated || t.truncated) break;
      macroMask = t.macroMask;
      delayMask = t.delayMask;
    }
    assert.ok(rewards > 0);
    assert.ok(observeForcedSpan ? forced > 0 : forced === 0 && longest > 1);
    assert.equal(
      hash.digest('hex'),
      observeForcedSpan
        ? 'c5a4adb447a5250c3f5235626e8cf28467de37fc7e55f3a9916e73ad9ffcd5db'
        : '5844c24729ab38398ec29eebc88080c1275aa2571be1daeb36752a4f65274311',
    );
  });
}
