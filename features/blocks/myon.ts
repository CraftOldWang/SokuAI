/**
 * 【features/ 观测编码层】为妖梦策略补充半灵、掩护弹和分身状态。
 * 从场上物件与本方计时器提取信息，写入妖梦专用观测区。
 */

import type {
  BattleState,
  BattleData,
  PlayerState,
  Side,
  BattleObject,
} from '../../battle/types.ts';
import type { FeatureBlock } from '../types.ts';
import { boundFeature } from './range.ts';
import { hasMyonFlag, hasMyonTimer, hasCloneFlag } from '../../battle/queries/index.ts';
import {
  persistentMyon,
  nearestCoverShot,
  myonBusyFrames,
  myonBusyFramesStatic,
  cloneTimer,
} from '../../macro/mechanics/myon.ts';

// 23 维按相对槽位写入：0–6 为本体存在、相对敌我位置和速度，7–14 为序列标志、动作帧与剩余忙碌时间。
// 15–16 为半灵状态标志；17 是掩护弹数，18–21 是距对手最近的掩护弹相对位置与速度。
// 22 为调用方跟踪的可取消接触经过时间除以 30。
export const MYON_FEATURES = 23;
/** 从 at 起写半灵和最近掩护弹的相对运动，cancelContactAge 以帧传入。 */
export function writeMyonFeatures(
  out: Float32Array,
  at: number,
  state: BattleState,
  side: Side,
  data: BattleData,
  cancelContactAge: number,
  mode: 'forecast' | 'static' = 'forecast',
  range: 'recipe' | 'legacy' = 'recipe',
) {
  const p = state.players[side],
    q = state.players[1 - side],
    m = persistentMyon(state, side);
  const scale = range === 'legacy' ? (value: number) => value : boundFeature;
  const relative = (obj: BattleObject, ref: PlayerState) => [
    scale(((obj.positionX - ref.positionX) * p.direction) / 1280),
    scale((obj.positionY - ref.positionY) / 600),
  ];
  const velocity = (obj: BattleObject) => [
    scale((obj.speedX * obj.direction * p.direction) / 20),
    scale(obj.speedY / 20),
  ];
  if (m) {
    const s = m.sequenceId;
    const busy = mode === 'static' ? myonBusyFramesStatic : myonBusyFrames;
    out.set(
      [
        1,
        ...relative(m, q),
        ...relative(m, p),
        ...velocity(m),
        +(s === 0),
        +(s === 2),
        +(s === 3),
        +(s === 5),
        +[8, 9, 10].includes(s),
        +(s === 6),
        scale(m.currentFrame / 90, 0, 2),
        scale(busy(state, side, data, m) / 90, 0, 2),
      ],
      at,
    );
  }
  out[at + 15] = +hasMyonFlag(p);
  out[at + 16] = +hasMyonTimer(p);
  const { count, nearest } = nearestCoverShot(state, side);
  out[at + 17] = scale(count / 4, 0);
  if (nearest) out.set([...relative(nearest, q), ...velocity(nearest)], at + 18);
  out[at + 22] = scale(cancelContactAge / 30, 0);
}

/** 从 offset 起写分身是否开启、剩余时间和相关标志。 */
export function writeCloneFeatures(out: Float32Array, offset: number, p: PlayerState) {
  const timer = cloneTimer(p),
    active = timer > 0;
  out[offset] = +active;
  out[offset + 1] = Math.max(0, Math.min(1, timer / 600));
  out[offset + 2] = +(active && hasCloneFlag(p));
  out[offset + 3] = +(active || hasMyonFlag(p));
}
export const myon: FeatureBlock = {
  id: 'myon',
  /** 妖梦席位依次写半灵和分身信息，其他角色保留预先清零的槽位。 */
  write({ state, side, data, cancelContactAge = 0, youmuPlannerMode }, { dense }) {
    if (state.players[side].characterId !== 5) return;
    writeMyonFeatures(dense, 0, state, side, data, cancelContactAge, youmuPlannerMode);
    writeCloneFeatures(dense, MYON_FEATURES, state.players[side]);
  },
};
