/**
 * 【battle/ 仿真防腐层】为受身和追击场景生成对手输入。
 * 陪练根据受击进度、双方位置和预设回应逐帧出键。
 */

import { ACTION_RANGE, ACTION_ID } from '../constants/common.ts';
import type { PlayerState, BattleState, Side } from '../types.ts';
/** 判断当前动作是否属于这里跟踪的两种空中受身。 */
export const inAirTech = (p: PlayerState) => p.actionId === 180 || p.actionId === 181;
/** 筛出空中受击且距可受身最多八帧的存活角色，排除已满限制值的情况。 */
export const techCandidate = (p: PlayerState) =>
  p.positionY > 0 &&
  p.actionId >= 50 &&
  p.actionId < 143 &&
  p.hp > 0 &&
  p.realLimit < 100 &&
  p.untech <= 8;

/** 蕾米莉亚 22B 场景按动作阶段续按 B、松键或转入后防。 */
export function remilia22bOpponent(state: BattleState, side: Side) {
  const p = state.players[side],
    q = state.players[1 - side];
  if (p.actionId === 560) return p.prevWord & 32;
  if (p.actionId === 564) return 0;
  return (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX) ? 8 : 4;
}
export const responses = ['tech_mash_ja', 'tech_bullet', 'tech_guard'];

/** 按指定方向和回应风格创建受身策略，用传入随机源决定随机分支。 */
export function techDefense({
  rng,
  response,
  forward,
}: {
  rng: () => number;
  response?: string;
  forward?: boolean;
}) {
  let choice: string,
    button = 0,
    started: number | undefined,
    lastTech = false,
    techForward: boolean | undefined;
  return (state: BattleState, side: Side) => {
    const p = state.players[side],
      q = state.players[1 - side];
    const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX)
      ? 8
      : 4;
    if (inAirTech(p) && !lastTech) {
      choice = response ?? responses[Math.floor(rng() * responses.length)];
      button = choice === 'tech_mash_ja' ? 16 : rng() < 0.5 ? 32 : 64;
      started = state.frame;
    }
    lastTech = inAirTech(p);
    if (techCandidate(p) && p.untech === 0) {
      techForward ??= forward ?? rng() < 0.5;
      const dir = (p.direction === 1) === techForward ? 8 : 4;
      return dir | (p.prevWord & 16 ? 32 : 16);
    }
    techForward = undefined;
    if (started !== undefined && state.frame - started < 45 && p.positionY > 0) {
      if (choice === 'tech_guard') return back;
      return p.prevWord & button ? 0 : button;
    }
    return back;
  };
}

/** 平时向后防御，受击时持续尝试用新的按钮输入触发恢复。 */
export function alwaysTechWord(state: BattleState, side: Side) {
  const p = state.players[side],
    q = state.players[1 - side];
  const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX) ? 8 : 4;
  // Back guards the starter. In hitstun (including downed actions 97/98)
  // keep back held and supply a fresh recovery button on each tick.
  return p.actionId >= ACTION_RANGE.HIT_REACTION[0] &&
    p.actionId <= ACTION_RANGE.HIT_REACTION[1] &&
    p.actionId !== ACTION_ID.GUARD_CRUSH_GROUND &&
    p.actionId !== ACTION_ID.GUARD_CRUSH_AIR
    ? back | (p.prevWord & 16 ? 32 : 16)
    : back;
}
