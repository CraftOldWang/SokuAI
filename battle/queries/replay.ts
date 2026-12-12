/**
 * 【battle/ 仿真防腐层】为回放复建和受控开局提供具名引擎操作。
 * 分析器和场景工具据此初始化战局、设置动作和读取物件。
 */

// Replay reconstruction and controlled-state fixtures.
export {
  Ha as fighting,
  Ma as initialize,
  Eb as context,
  ua as drawCard,
  sa as setAction,
  W as timeStop,
  y as readShort,
  Hm as signedLimit,
  Ip as animation,
  ba as weatherOffset,
  Ga as intro,
  Ca as grounded,
  D as writePlayerI16,
  _K as managedObjects,
  eB as remainingCollisions,
  $ as grazeOffset,
} from '../core/game-rules.mjs';
