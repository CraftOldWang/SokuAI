// 链路 1 旧示例：P1 按距离选择 2C 或 623C，并逐帧发送指令。
// 通过实际 actionId 确认起招，转身、中断或超时会结束本次请求。
import { moveInputs } from './move-inputs.mjs';

const ACTION = { '2C': 412, '623C': 521 };
const MOTION_WINDOW = 15;

export function createDistanceBot({ nearDistance = 150, onEvent = () => {} } = {}) {
  let request = null;
  let active = null;
  let lastDirection;
  let retryAfter = 0;

  function finish(status, frame) {
    onEvent({ status, move: request.move, frame, requestedAt: request.frame });
    request = null;
  }

  return function chooseInput(observation) {
    const {
      frame,
      players: [me, opponent],
      inputs,
    } = observation;
    const forcedAction = me.actionId >= 50 && me.actionId < 200;
    const turned = lastDirection !== undefined && me.direction !== lastDirection;
    lastDirection = me.direction;
    if (request) {
      if (me.actionId === ACTION[request.move] && request.sentAt !== null) {
        active = { move: request.move, frame, triedCancel: false };
        finish('started', frame);
      } else if (turned && request.move === '623C') {
        // The engine can reinterpret a button already sent with the old direction.
        if (request.sentAt !== null) retryAfter = request.sentAt + MOTION_WINDOW;
        finish('facing-changed', frame);
      } else if (forcedAction) {
        finish('interrupted', frame);
      } else if (request.sentAt !== null && frame - request.sentAt >= MOTION_WINDOW) {
        finish('expired', frame);
      }
    }
    if (active && me.actionId !== ACTION[active.move]) {
      if (forcedAction) onEvent({ status: 'move-interrupted', move: active.move, frame });
      active = null;
    }
    if (me.hp <= 0 || me.hitstop || forcedAction || frame < retryAfter) return 0;

    if (!request) {
      const near = Math.abs(me.positionX - opponent.positionX) <= nearDistance;
      const idle = me.positionY === 0 && me.actionId >= 0 && me.actionId <= 10;
      // Confirmed for an uninterrupted, uncharged 2C in this simulator.
      const tryCancel =
        near && active?.move === '2C' && !active.triedCancel && frame - active.frame >= 24;
      if (!idle && !tryCancel) return 0;
      const move = near ? '623C' : '2C';
      request = {
        move,
        frame,
        sentAt: null,
        words: moveInputs(move, me.direction, inputs?.[0]),
      };
      if (tryCancel) active.triedCancel = true;
      onEvent({ status: 'requested', move, frame, from: idle ? 'neutral' : '2C' });
    }
    if (request.sentAt !== null) return 0;
    const word = request.words.shift();
    if (request.words.length === 0) request.sentAt = frame;
    return word;
  };
}
