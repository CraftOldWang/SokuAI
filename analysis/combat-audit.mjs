// 链路五 · 从相邻两帧的角色状态累计普通技、蓄力、低空 j.6A、轮卡和符卡启动次数。
import { didCycleHand } from '../ml/macros.mjs';

export const newAudit = () => ({
  normals: { 302: 0, 303: 0, 304: 0, 311: 0, 330: 0 },
  charged: { 302: 0, 304: 0 },
  j6A: 0,
  lowRisingJ6A: 0,
  handCycles: 0,
  spellStarts: {},
});

export function auditStep(audit, old, player) {
  const { actionId: id, sequenceId: seq } = player;
  // 同一动作回到序列零且动作帧回绕也算再次启动，持续姿势只计一次。
  if (id !== old.actionId || (player.currentFrame < old.currentFrame && seq === 0)) {
    if (Object.hasOwn(audit.normals, id)) audit.normals[id]++;
    if (id === 307) {
      audit.j6A++;
      if (player.positionY <= 40 && player.speedY > 0) audit.lowRisingJ6A++;
    }
    if (id >= 600 && id < 690) audit.spellStarts[id] = (audit.spellStarts[id] ?? 0) + 1;
  }
  if (
    Object.hasOwn(audit.charged, id) &&
    old.actionId === id &&
    old.sequenceId === 0 &&
    seq === 1
  ) {
    audit.charged[id]++;
  }
  if (didCycleHand(old, player)) audit.handCycles++;
}
