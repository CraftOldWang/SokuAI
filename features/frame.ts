/**
 * 【features/ 观测编码层】在引擎帧、相对按键和各版本模型向量之间转换。
 * 训练编码与在线推理复用同一套战斗查询、掩码和特征块。
 */

import type { BattleState, Side, PlayerState, BattleData } from '../battle/types.ts';
// 链路 3｜把对局状态编码为训练和 JS 推理共用的己方、环境特征。以下索引从 0 起，区间含两端。
// 妖梦宏 v2 的 self 为 77 维，env 在镜像模式为 71 维、全角色模式为 91 维；v3 为 100+102，v4 为 138+190，v5 为 142+215。
import {
  isOnGround as onGround,
  getLegacyNearestObjects,
  getNextMatchPhase as nextMatchPhase,
  getGrazeFrames,
  getMeleeInvulnerabilityFrames,
  getProjectileInvulnerabilityFrames,
  getGrabInvulnerabilityFrames,
  getTimeStopFrames,
  getPlayerWeather,
  getLegacyWeatherWord,
  getSpiritRegenDelayFrames,
  isBorderEscapeLocked,
  getNearestWallDistance,
  isCombatKnockdownOrWakeup,
  isUncontactedLockedSpecial,
  writeLegacyProjectileClusters as writeProjectileClusters,
} from '../battle/queries/index.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { writeSelfFeatures as writeSelfCore, sequenceProgress } from './blocks/self-core.ts';
import { writeOpponent } from './blocks/opp-core.ts';
export { canScheduleCardCycle, canCycleCardNow } from '../macro/mechanics/cards.ts';
import { HAND_SLOTS, MACRO_V4_CARD_DIM } from './blocks/cards.ts';
export {
  HAND_SLOTS,
  MACRO_V4_CARD_DIM,
  CARD_EMBED_VOCAB,
  extractHandCardTokens,
  writeMacroV4CardFeatures,
} from './blocks/cards.ts';
const fighting = MATCH_PHASE.FIGHTING;
import { MACRO_EXTRA_DIM } from '../macro/vocabulary.ts';
import { fromEgoWord, toEgoWord } from '../battle/queries/input.ts';

export { fromEgoWord, toEgoWord };

export const SELF_DIM = 29;
export const ENV_DIM = 37;
export const SELF_DIM_V2 = 61;
export const ENV_DIM_V2 = 71;
export const OPP_CHAR_COUNT = 20;
export const HISTORY_OFFSETS = [0, 4, 8, 16];
export const DEFAULT_DELAY_FRAMES = 20;

export const UP = 1 << 0;
export const DOWN = 1 << 1;
export const LEFT = 1 << 2;
export const RIGHT = 1 << 3;
export const A = 1 << 4;
export const B = 1 << 5;
export const C = 1 << 6;
export const D = 1 << 7;
export const AB = 1 << 8;
export const BC = 1 << 9;

export const BUTTON_NAMES = ['A', 'B', 'C', 'D', 'AB', 'BC'];
export const DIR9_NAMES = ['N', 'F', 'B', 'U', 'D', 'UF', 'UB', 'DF', 'DB'];

const DIR_TABLE = [
  // v = -1 (D), 0 (N), +1 (U); h = -1 (B), 0 (N), +1 (F)
  // indexed by (v + 1) * 3 + (h + 1)
  8, // (-1, -1) DB
  4, // (-1,  0) D
  7, // (-1, +1) DF
  2, // ( 0, -1) B
  0, // ( 0,  0) N
  1, // ( 0, +1) F
  6, // (+1, -1) UB
  3, // (+1,  0) U
  5, // (+1, +1) UF
];

const DIR9_TO_EGO_BITS = [
  0, // 0: N
  RIGHT, // 1: F
  LEFT, // 2: B
  UP, // 3: U
  DOWN, // 4: D
  UP | RIGHT, // 5: UF
  UP | LEFT, // 6: UB
  DOWN | RIGHT, // 7: DF
  DOWN | LEFT, // 8: DB
];

/** 按朝向把屏幕输入拆成相对九方向、六个按钮位和完整 egoWord。 */
export function encodeEgoAction(rawWord: number, direction: 1 | -1) {
  const egoWord = toEgoWord(rawWord, direction);
  const u = (egoWord & UP) !== 0;
  const d = (egoWord & DOWN) !== 0;
  const b = (egoWord & LEFT) !== 0;
  const f = (egoWord & RIGHT) !== 0;
  const v = u && !d ? 1 : d && !u ? -1 : 0;
  const h = f && !b ? 1 : b && !f ? -1 : 0;
  const dir9 = DIR_TABLE[(v + 1) * 3 + (h + 1)];
  const buttons6 = (egoWord >> 4) & 0x3f;
  return { dir9, buttons6, egoWord };
}

/** 将相对方向和按钮重新组合，按执行时朝向还原世界输入。 */
export function decodeEgoAction(dir9: number, buttons6: number, direction: 1 | -1) {
  const dirBits = DIR9_TO_EGO_BITS[dir9] ?? 0;
  const egoWord = dirBits | ((buttons6 & 0x3f) << 4);
  return fromEgoWord(egoWord, direction);
}

function writeSelfFeatures(state: BattleState, side: Side, out: Float32Array, data?: BattleData) {
  const self = state.players[side];
  writeSelfCore(self, out, data ? !onGround({ state, data }, self) : self.positionY > 0, 'legacy');
  const cards = self.hand?.cards ?? [];
  out[17] = cards.length / 5;
  out[18] = (cards[0]?.cost ?? 0) / 5;
}

/** 编码旧版本方状态，prevEgoWord 应传上一帧已转成相对方向的按键。 */
export function extractSelfFeatures(
  state: BattleState,
  side: Side,
  prevEgoWord = 0,
  data?: BattleData,
) {
  const out = new Float32Array(SELF_DIM);
  writeSelfFeatures(state, side, out, data);
  for (let bit = 0; bit < 10; bit++) {
    out[19 + bit] = (prevEgoWord & (1 << bit)) !== 0 ? 1 : 0;
  }
  return out;
}

/** 按本方席位编码旧版对手、天气与场上物件信息。 */
export function extractEnvFeatures(state: BattleState, side: Side, data?: BattleData) {
  const self = state.players[side];
  const opp = state.players[1 - side];
  const dir = self.direction === -1 ? -1 : 1;

  const out = new Float32Array(ENV_DIM);
  writeOpponent(state, side, out, data, 'legacy');
  out[13] = (opp.hand?.cards?.length ?? 0) / 5;

  const projectiles = getLegacyNearestObjects(state, side);
  for (let i = 0; i < projectiles.length; i++) {
    const o = projectiles[i];
    const base = 17 + i * 5;
    out[base] = 1;
    out[base + 1] = ((o.positionX - self.positionX) * dir) / 1280;
    out[base + 2] = (o.positionY - self.positionY) / 600;
    out[base + 3] = (o.speedX * dir) / 20;
    out[base + 4] = o.speedY / 20;
  }
  return out;
}

/** 按本方、对方顺序返回招式 actionId，招内动画分支另由 sequenceId 表示。 */
export function extractActionIds(state: BattleState, side: Side) {
  return [state.players[side].actionId | 0, state.players[1 - side].actionId | 0];
}

function isGuard(act: number) {
  return act >= 150 && act < 200;
}

function isHitKnock(act: number) {
  return act >= 50 && act < 150;
}

function isGuardV2(act: number) {
  return act >= 150 && act < 168;
}

function topCardUsable(cards: PlayerState['hand']['cards']) {
  return cards.length > 0 && cards.length >= (cards[0].cost || 1);
}

/** 计算旧版可选按钮位，同时标记纯受击硬直。 */
export function extractActionMask(state: BattleState, side: Side) {
  const self = state.players[side];
  const act = self.actionId;
  const cards = self.hand?.cards ?? [];
  const untech = self.untech ?? 0;
  const changeCard = cards.length >= 2 ? 0b010000 : 0;
  const isPureHitstun = isHitKnock(act) && untech > 0;
  let btnMask = changeCard;
  if (act < 50 || (act >= 200 && act < 300) || (act >= 300 && self.poseCancellable)) {
    btnMask |= 0b001111 | (topCardUsable(cards) ? 0b100000 : 0);
  } else if (
    (act >= 300 && self.poseHighJumpCancellable) ||
    isGuard(act) ||
    (isHitKnock(act) && untech === 0)
  ) {
    btnMask |= 0b001000;
  }
  return { btnMask, isPureHitstun };
}

/** 低六位存按钮掩码，位 6 单独记录纯受击硬直。 */
export function encodeActionMaskByte(state: BattleState, side: Side) {
  const { btnMask, isPureHitstun } = extractActionMask(state, side);
  return btnMask | (isPureHitstun ? 0b1000000 : 0);
}

const ALL_BUTTONS = 0b111111;
const NON_ATTACK_BUTTONS = 0b111000;
const ATTACK_BUTTON_FIELDS = ['a', 'b', 'c'] as const;

/** 按输入是否仍会被引擎接收判断按钮可用性，命中停顿中仍可预输入。 */
export function extractActionMaskV2(state: BattleState, side: Side) {
  const self = state.players[side];
  // Even frozen inputs update the input manager and command history when a
  // phase consumes words. Fresh presses can also buffer through hitstop.
  const btnMask = nextMatchPhase(state).takesWord ? ALL_BUTTONS : 0;
  const isPureHitstun = isHitKnock(self.actionId) && self.untech > 0;
  return { btnMask, isPureHitstun };
}

/** 将新版按钮可用位和纯硬直标志合并到一个字节。 */
export function encodeActionMaskByteV2(state: BattleState, side: Side) {
  const { btnMask, isPureHitstun } = extractActionMaskV2(state, side);
  return btnMask | (isPureHitstun ? 0b1000000 : 0);
}

// Set bits mark channels with full supervision weight. Other channels can
// still learn buffered presses and releases under a lower, state-only weight.
/** 置位的按钮通道按完整权重监督，其余通道仍可低权重学习预输入。 */
export function extractButtonSupervisionMaskV2(state: BattleState, side: Side) {
  const { btnMask } = extractActionMaskV2(state, side);
  if (!btnMask) return 0;

  const self = state.players[side];
  const opponent = state.players[1 - side];
  if (self.poseCancellable && !self.hitstop && !getTimeStopFrames(opponent)) return btnMask;

  let mask = NON_ATTACK_BUTTONS;
  const input = self.inputData;
  for (const [bit, field] of ATTACK_BUTTON_FIELDS.entries()) {
    // An existing hold or buffer makes the next input relevant even during a
    // locked pose. A new press may replace the previous buffered press.
    if (
      input?.keyInput?.[field] > 0 ||
      (input?.bufferTimer > 0 && input.bufferedKeyInput?.[field] > 0)
    ) {
      mask |= 1 << bit;
    }
  }
  return mask;
}

function writeHandAndCombat(out: Float32Array, offset: number, player: PlayerState) {
  const cards = player.hand?.cards ?? [];
  for (let slot = 0; slot < 5; slot++) {
    const card = cards[slot];
    const base = offset + slot * 3;
    if (card) {
      out[base] = 1;
      out[base + 1] = card.id / 255;
      out[base + 2] = card.cost / 5;
    } else out[base] = out[base + 1] = out[base + 2] = 0;
  }

  const base = offset + 15;
  out[base] = player.collisionType === 1 ? 1 : 0;
  out[base + 1] = player.collisionType === 2 ? 1 : 0;
  out[base + 2] = player.collisionType === 6 ? 1 : 0;
  out[base + 3] = player.collisionType === 7 ? 1 : 0;
  out[base + 4] = Math.max(0, getGrazeFrames(player)) / 60;
  out[base + 5] = Math.max(0, getMeleeInvulnerabilityFrames(player)) / 60;
  out[base + 6] = Math.max(0, getProjectileInvulnerabilityFrames(player)) / 60;
  out[base + 7] = Math.max(0, getGrabInvulnerabilityFrames(player)) / 60;
  out[base + 8] = Math.max(0, getTimeStopFrames(player)) / 60;
  out[base + 9] = player.poseHighJumpCancellable ? 1 : 0;
  out[base + 10] = player.collisionType === 3 ? 1 : 0;
}

function topCardUsableV2(player: PlayerState, state: BattleState) {
  const cards = player.hand?.cards ?? [];
  if (!cards[0]) return false;
  const weather = getPlayerWeather(player) ?? state.weather?.active;
  return (
    weather === 11 || cards.length >= Math.max(1, (cards[0].cost || 1) - (weather === 2 ? 1 : 0))
  );
}

// 旧版只清零非有限值，保留训练时的完整数值范围。
function finiteFeatures(out: Float32Array) {
  for (let i = 0; i < out.length; i++) {
    if (!Number.isFinite(out[i])) out[i] = 0;
  }
  return out;
}

/** 为当前本方分配并填充独立的第二版观测向量。 */
export function extractSelfFeaturesV2(state: BattleState, side: Side, data?: BattleData) {
  return writeSelfFeaturesV2(state, side, new Float32Array(SELF_DIM_V2), data);
}

// self[0–18] 为运动、资源和当前动作，19–28 为取消、动作进度与连段，29–34 为卡牌和防御受击状态。
// 35–49 是五张手牌各三个值，50–60 为碰撞、无敌计时及高跳取消。宏编码器从 61 起续写。
/** 把本方特征写入预分配数组，宏布局可从下标 61 继续写。 */
export function writeSelfFeaturesV2(
  state: BattleState,
  side: Side,
  out: Float32Array,
  data?: BattleData,
) {
  const self = state.players[side];
  const cards = self.hand?.cards ?? [];
  const topCardId = cards[0]?.id;
  writeSelfFeatures(state, side, out, typeof data === 'object' ? data : undefined);
  out[19] = self.poseCancellable ? 1 : 0;
  out[20] = self.poseHighJumpCancellable ? 1 : 0;
  out[21] = self.collisionType === 1 || self.collisionType === 7 ? 1 : 0;
  out[22] = self.poseDuration > 0 ? Math.min(2, self.poseFrame / self.poseDuration) : 0;
  out[23] = sequenceProgress(self);
  out[24] = Number.isFinite(self.comboRate) ? self.comboRate : 1;
  out[25] = (self.comboDamage ?? 0) / 5000;
  out[26] = (self.realLimit ?? 0) / 100;
  out[27] = self.damageLimited ? 1 : 0;
  out[28] = (self.collisionType ?? 0) / 10;
  out[29] = topCardUsableV2(self, state) ? 1 : 0;
  out[30] = topCardId >= 100 && topCardId < 200 ? 1 : 0;
  out[31] = topCardId >= 200 ? 1 : 0;
  out[32] = (self.deck?.length ?? 0) / 20;
  out[33] = isGuardV2(self.actionId) ? 1 : 0;
  out[34] = isHitKnock(self.actionId) ? 1 : 0;
  writeHandAndCombat(out, 35, self);
  return finiteFeatures(out);
}

// env[0–13] 为对手相对状态，14–16 为天气，17–36 为最近四个敌方对象；37–44 为对手动作、防御和资源。
// 45–59 为对手手牌，60–70 为碰撞、计时和取消状态；全角色布局在 71–90 写对手角色独热编码。
/** 汇总第二版对手、手牌、物件和计时信息并检查数值。 */
export function extractEnvFeaturesV2(state: BattleState, side: Side, data?: BattleData) {
  const opp = state.players[1 - side];
  const out = new Float32Array(ENV_DIM_V2);
  out.set(extractEnvFeatures(state, side, data));
  out[37] = opp.poseCancellable ? 1 : 0;
  out[38] = opp.collisionType === 1 || opp.collisionType === 7 ? 1 : 0;
  out[39] = sequenceProgress(opp);
  out[40] = (opp.collisionType ?? 0) / 10;
  out[41] = isGuardV2(opp.actionId) ? 1 : 0;
  out[42] = isHitKnock(opp.actionId) ? 1 : 0;
  out[43] = topCardUsableV2(opp, state) ? 1 : 0;
  out[44] = (opp.realLimit ?? 0) / 100;
  writeHandAndCombat(out, 45, opp);
  return finiteFeatures(out);
}

// 各宏布局的 self[61–76] 为技能变体和等级、空冲余量、飞行、蓄力、取消与输入时序等。
// 妖梦 v3 起，77–99 为半灵；v4 起，100–134 为五张牌各七项，135–137 为轮牌摘要。
// v5 的 138–141 为分身开启、剩余时间及相关标志。
// 通用 generic-macro-v3（115+91）将五张牌及轮牌摘要直接放在 77–111、112–114。
export const MACRO_V3_SCHEMA = 'youmu-allchar-macro-v3';
export const MACRO_V3_SELF_DIM = 100,
  MACRO_V3_ENV_DIM = 102;
export const MACRO_V4_SCHEMA = 'youmu-allchar-macro-v4';
export const MACRO_V4_SELF_DIM = MACRO_V3_SELF_DIM + MACRO_V4_CARD_DIM;
export const GENERIC_MACRO_V2_SCHEMA = 'generic-macro-v2';
export const GENERIC_MACRO_V3_SCHEMA = 'generic-macro-v3';
export const GENERIC_MACRO_V3_SELF_DIM = SELF_DIM_V2 + MACRO_EXTRA_DIM + MACRO_V4_CARD_DIM;
export const GENERIC_MACRO_ENV_DIM = ENV_DIM_V2 + OPP_CHAR_COUNT;
export const CARD_EMBED_DIM = 8;

const OPP_PROJECTILE_CLUSTERS = 6,
  OPP_CLUSTER_DIM = 12;
const OWN_PROJECTILE_CLUSTERS = 2,
  OWN_CLUSTER_DIM = 8;
export const MACRO_V4_ENV_DIM =
  MACRO_V3_ENV_DIM +
  OPP_PROJECTILE_CLUSTERS * OPP_CLUSTER_DIM +
  OWN_PROJECTILE_CLUSTERS * OWN_CLUSTER_DIM;

export const MACRO_V5_SCHEMA = 'youmu-allchar-macro-v5';
export const MACRO_V5_SELF_DIM = MACRO_V4_SELF_DIM + 4;
const V5_OPP_CLUSTER_DIM = 15,
  V5_OWN_CLUSTER_DIM = 10;
const V5_OWN_START = MACRO_V3_ENV_DIM + OPP_PROJECTILE_CLUSTERS * V5_OPP_CLUSTER_DIM;
const V5_COMBAT_START = V5_OWN_START + OWN_PROJECTILE_CLUSTERS * V5_OWN_CLUSTER_DIM;
export const MACRO_V5_ENV_DIM = V5_COMBAT_START + 3;

export const YOUMU_MACRO_LAYOUTS = Object.freeze({
  [MACRO_V3_SCHEMA]: { selfDim: MACRO_V3_SELF_DIM, envDim: MACRO_V3_ENV_DIM, featureVersion: 3 },
  [MACRO_V4_SCHEMA]: { selfDim: MACRO_V4_SELF_DIM, envDim: MACRO_V4_ENV_DIM, featureVersion: 4 },
  [MACRO_V5_SCHEMA]: { selfDim: MACRO_V5_SELF_DIM, envDim: MACRO_V5_ENV_DIM, featureVersion: 5 },
});

/** 从当前姿势到序列末尾累加时长，扣除当前姿势已走过的帧。 */
export function remainingPoseTicks(data: BattleData, p: PlayerState) {
  const group = data.actionSequences(p.characterId, p.actionId);
  if (group.kind !== 'ok') return 0;
  const ring = group.sequences;
  const poses = ring[p.sequenceId % ring.length].poses;
  return poses.slice(p.poseId).reduce((sum, pose) => sum + pose.duration, -p.poseFrame);
}

// 妖梦 v3 起 env[91–101] 为对手墙距、防御姿态、剩余防御时间及相关条件。
// v4 的 102–173、174–189 分别容纳六个敌簇和两个己簇；v5 扩为 102–191、192–211。
// v5 的 212–214 依次标记受击且达到连段上限、倒地或起身、指定技能或符卡动作尚不可取消且无碰撞。
/** 按模型要求的宽度补入对手状态、弹幕分组和版本专属字段。 */
export function macroEnvFeatures(state: BattleState, side: Side, width: number, data: BattleData) {
  const base = extractEnvFeaturesV2(state, side, data);
  if (width === ENV_DIM_V2) return base;
  const v5 = width === MACRO_V5_ENV_DIM;
  const v4 = width === MACRO_V4_ENV_DIM;
  const v3 = width === MACRO_V3_ENV_DIM;
  if (width !== ENV_DIM_V2 + OPP_CHAR_COUNT && !v3 && !v4 && !v5)
    throw new RangeError('Unsupported macro environment width');
  const id = state.players[1 - side].characterId;
  if (!Number.isInteger(id) || id < 0 || id >= OPP_CHAR_COUNT)
    throw new RangeError('Invalid opponent character');
  const features = new Float32Array(width);
  features.set(base);
  features[ENV_DIM_V2 + id] = 1;
  if (v3 || v4 || v5) {
    const q = state.players[1 - side],
      a = q.actionId;
    const wall = getNearestWallDistance(q);
    const ground = onGround({ state, data }, q);
    const guard = a >= 150 && a <= 166;
    features.set(
      [
        wall / 1280,
        +(wall <= 160),
        +(a >= 150 && a <= 153),
        +(a >= 154 && a <= 157),
        +(a === 158),
        +(a >= 159 && a <= 162),
        +(a >= 163 && a <= 166),
        +(a === 143 || a === 145),
        guard ? (remainingPoseTicks(data, q) + q.hitstop) / 40 : 0,
        +(
          (ground ? a >= 150 && a <= 157 : a === 158) &&
          (q.maxSpirit >= 200 || getLegacyWeatherWord(q) === 0) &&
          !isBorderEscapeLocked(q)
        ),
        getSpiritRegenDelayFrames(q) / 120,
      ],
      91,
    );
  }
  if (v5) {
    writeProjectileClusters(features, MACRO_V3_ENV_DIM, state, side, data, false, true);
    writeProjectileClusters(features, V5_OWN_START, state, side, data, true, true);
    const opp = state.players[1 - side],
      action = opp.actionId;
    features.set(
      [
        +(isHitKnock(action) && (opp.realLimit ?? 0) >= 100),
        +isCombatKnockdownOrWakeup(action),
        +isUncontactedLockedSpecial(opp),
      ],
      V5_COMBAT_START,
    );
  } else if (v4) {
    writeProjectileClusters(features, MACRO_V3_ENV_DIM, state, side, data, false);
    writeProjectileClusters(
      features,
      MACRO_V3_ENV_DIM + OPP_PROJECTILE_CLUSTERS * OPP_CLUSTER_DIM,
      state,
      side,
      data,
      true,
    );
  }
  return v4 || v5 ? finiteFeatures(features) : features;
}
