import type { BattleState, PlayerState, BattleData } from '../../../battle/types.ts';
import assert from 'node:assert/strict';
import { fighting, stepper } from '../../analyzers/replay.ts';
import { pack, restoreSnapshot } from './training-snapshot-pool.ts';

const stamp = (state: BattleState) => [
  state.frame,
  state.inputIndex,
  state.matchState,
  state.currentRound,
  ...state.players.flatMap((p: PlayerState) => [
    p.characterId,
    p.actionId,
    p.sequenceId,
    p.poseId,
    p.currentFrame,
    p.positionX,
    p.positionY,
    p.hp,
    p.spirit,
    p.comboCount,
    p.realLimit,
  ]),
];

function envelope(
  char: number,
  source: { side: 0 | 1; id: string; sha256: string; set: string | number },
  state: BattleState,
  tag: string,
) {
  assert.equal(state.matchState, fighting);
  return {
    targetChar: char,
    opponent: state.players[1 - source.side].characterId,
    side: source.side,
    round: state.currentRound,
    frame: state.frame,
    category: 'punish',
    tag,
    replay: source.id,
    sha256: source.sha256,
    set: source.set,
    origin: 'controlled',
  };
}

function restore(row: import('../../../scenarios/snapshots/types.ts').LegacyRow) {
  const { packed, ...key } = row;
  return restoreSnapshot(Buffer.from(packed, 'base64'), key, row.targetChar).state;
}

export function controlled(
  source: { side: 0 | 1; id: string; sha256: string; set: string | number },
  seedState: BattleState,
  data: BattleData,
  char: number,
  tag: string,
) {
  const state = structuredClone(seedState),
    side = source.side,
    other = 1 - side;
  const q = state.players[other],
    p = state.players[side],
    tape = [],
    receipts: [number, number][] = [];
  let stage = 0,
    tick = 0,
    from = 0,
    blocks: Record<string, any>[] = [],
    cast = false,
    release = false,
    receivedHit = false;
  const step = stepper(state, data, {
    event(e) {
      if (e.kind === 'blockedContact' && e.side === side)
        blocks.push({ frame: state.frame + 1, id: e.actionId });
      if (e.kind === 'comboHit' && e.side === other && e.amount > 0) receivedHit = true;
    },
  });
  globalThis.pressureTap = {
    spawn() {},
    dispatch() {},
    sequence(n: any, obj: Record<string, any>, id: number) {
      if (obj.owner === other && obj.actionId === 899 && id === 8) release = true;
    },
    block() {},
    action(n: any, a: Record<string, any>, id: number) {
      if (a.id === other && id >= 300 && id < 690) receipts.push([state.frame + 1, id]);
    },
  };
  let record, at;
  try {
    for (; tick < 800 && state.matchState === fighting; tick++) {
      const forward = q.direction === 1 ? 8 : 4,
        back = p.direction === 1 ? 4 : 8;
      const dx = Math.abs(p.positionX - q.positionX);
      let attacker = 0,
        defender = back;
      if (stage === 0) {
        attacker = forward;
        if (
          dx < 50 &&
          Math.min(p.positionX - 40, 1240 - p.positionX) < 5 &&
          q.actionId <= 5 &&
          p.actionId <= 5
        ) {
          stage = 1;
          from = tick;
        }
      } else if (tag === 'blocked_623c') {
        attacker = [forward, 2, forward | 2 | 64][tick - from - 1] ?? 0;
      } else if (stage === 1) {
        defender = back | 2;
        attacker = tick === from + 1 ? 18 : 2;
      } else if (stage === 2) {
        defender = back;
        attacker = q.actionId <= 5 ? 16 : 0;
      } else if (stage === 3) {
        attacker = [2, 0, 34, 0][(tick - from - 1) % 4];
        defender = back | 2;
      }
      const words: [number, number] = side === 0 ? [defender, attacker] : [attacker, defender];
      tape.push(words);
      step(...words);
      if (tag === 'blocked_623c' && blocks.at(-1)?.id === 521 && q.actionId === 521) {
        // Choose landing commitment following the final blocked hit.
        // 623C 被防后取落地阶段，练习从可反击的位置开始。
        if (q.sequenceId >= 2 && !receivedHit) {
          if (!record) {
            at = tape.length;
            record = pack(
              { ...envelope(char, source, state, tag), baseFrame: seedState.frame },
              state,
            );
          }
          if (q.actionId === 521 && q.sequenceId === 3) {
            cast = true;
            break;
          }
        }
      } else if (tag === 'loop_escape') {
        if (stage === 1 && [303, 311].includes(blocks.at(-1)?.id)) {
          stage = 2;
          from = tick;
        } else if (stage === 2 && [300, 301].includes(blocks.at(-1)?.id)) {
          stage = 3;
          from = tick;
        } else if (stage === 3 && q.actionId === 560 && !record) {
          record = pack(
            { ...envelope(char, source, state, tag), baseFrame: seedState.frame },
            state,
          );
          at = tape.length;
        }
        if (record && release) {
          cast = true;
          break;
        }
      }
    }
  } finally {
    globalThis.pressureTap = null;
  }
  if (tag === 'loop_escape' && cast) {
    const ids = receipts.map(([, id]) => id);
    cast =
      ids.length === 3 &&
      [303, 311].includes(ids[0]) &&
      [300, 301].includes(ids[1]) &&
      ids[2] === 560 &&
      receipts[1][0] - receipts[0][0] <= 45 &&
      receipts[2][0] - receipts[1][0] <= 45;
  }
  if (!cast || !record) {
    if (process.env.NORMAL_BANK_DEBUG)
      console.log(
        tag,
        'stage',
        stage,
        'elapsed',
        tick,
        'positions',
        p.positionX,
        q.positionX,
        'actions',
        p.actionId,
        q.actionId,
        blocks.slice(-4),
        receipts.slice(-6),
      );
    return null;
  }
  const branch = structuredClone(seedState),
    replay = stepper(branch, data, { event() {} });
  for (const words of tape.slice(0, at)) replay(...words);
  assert.deepEqual(
    stamp(restore(record)),
    stamp(branch),
    'Controlled restore differs from replayed input prefix',
  );
  return {
    record,
    witness: {
      sourceFrame: seedState.frame,
      verifiedFrame: record.frame,
      blocks,
      attacks: receipts,
      myon22bAccepted: release,
      prefixLength: at,
      branchInputs: tape,
    },
  };
}
