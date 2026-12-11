// 链路 3｜把对局状态编码为训练和 JS 推理共用的己方、环境特征。以下索引从 0 起，区间含两端。
// 妖梦宏 v2 的 self 为 77 维，env 在镜像模式为 71 维、全角色模式为 91 维；v3 为 100+102，v4 为 138+190，v5 为 142+215。
import {
  Ca as onGround,
  _K as managedObjects,
  rK as nextMatchPhase,
  y as readPlayerI16,
  z as readPlayerI32,
  W as timeStopOffset,
  Z as meleeInvulOffset,
  _ as projectileInvulOffset,
  $ as grazeOffset,
  ba as playerWeatherOffset,
  Ha as fighting,
  Ip as objectAnimation,
  eB as remainingCollisions,
  $Z as collisionHurtBoxes,
} from '../battle/game-rules.mjs';
import { MACRO_EXTRA_DIM } from './macro-vocabulary.mjs';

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

const STAGE_MIN_X = 40;
const STAGE_MAX_X = 1240;

// In ego coordinates: bit 2 (4) = BACK, bit 3 (8) = FWD.
export function toEgoWord(rawWord, direction) {
  const dir = direction === -1 ? -1 : 1;
  if (dir === 1) return rawWord & 0x3ff;
  const base = rawWord & ~(LEFT | RIGHT) & 0x3ff;
  const hasLeft = (rawWord & LEFT) !== 0;
  const hasRight = (rawWord & RIGHT) !== 0;
  return base | (hasLeft ? RIGHT : 0) | (hasRight ? LEFT : 0);
}

export function fromEgoWord(egoWord, direction) {
  return toEgoWord(egoWord, direction);
}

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

export function encodeEgoAction(rawWord, direction) {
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

export function decodeEgoAction(dir9, buttons6, direction) {
  const dirBits = DIR9_TO_EGO_BITS[dir9] ?? 0;
  const egoWord = dirBits | ((buttons6 & 0x3f) << 4);
  return fromEgoWord(egoWord, direction);
}

export function extractSelfFeatures(state, side, prevEgoWord = 0) {
  const out = new Float32Array(SELF_DIM);
  writeSelfFeatures(state.players[side], out);
  for (let bit = 0; bit < 10; bit++) {
    out[19 + bit] = (prevEgoWord & (1 << bit)) !== 0 ? 1 : 0;
  }
  return out;
}

function writeSelfFeatures(self, out) {
  const dir = self.direction === -1 ? -1 : 1;
  const distFrontWall = dir === 1 ? STAGE_MAX_X - self.positionX : self.positionX - STAGE_MIN_X;
  const distBackWall = dir === 1 ? self.positionX - STAGE_MIN_X : STAGE_MAX_X - self.positionX;
  const handCards = self.hand?.cards ?? [];

  out[0] = self.positionY / 600;
  out[1] = (self.speedX * dir) / 20;
  out[2] = self.speedY / 20;
  out[3] = self.airborne ? 1 : 0;
  out[4] = distFrontWall / 1280;
  out[5] = distBackWall / 1280;
  out[6] = self.hp / 10000;
  out[7] = self.spirit / 1000;
  out[8] = (self.maxSpirit || 1000) / 1000;
  out[9] = self.hitstop / 20;
  out[10] = self.airDashCount / 3;
  out[11] = self.groundDashCount / 3;
  out[12] = self.comboCount / 20;
  out[13] = self.comboLimit / 100;
  out[14] = self.untech / 60;
  out[15] = self.poseFrame / 30;
  out[16] = self.currentFrame / 60;
  out[17] = handCards.length / 5;
  out[18] = (handCards[0]?.cost ?? 0) / 5;
}

export function extractEnvFeatures(state, side) {
  const self = state.players[side];
  const opp = state.players[1 - side];
  const dir = self.direction === -1 ? -1 : 1;
  const oppDir = opp.direction === -1 ? -1 : 1;
  const oppCards = opp.hand?.cards ?? [];

  const out = new Float32Array(ENV_DIM);
  out[0] = ((opp.positionX - self.positionX) * dir) / 1280;
  out[1] = (opp.positionY - self.positionY) / 600;
  out[2] = (opp.speedX * dir) / 20;
  out[3] = opp.speedY / 20;
  out[4] = opp.airborne ? 1 : 0;
  out[5] = oppDir * dir;
  out[6] = opp.hp / 10000;
  out[7] = opp.spirit / 1000;
  out[8] = opp.hitstop / 20;
  out[9] = opp.comboCount / 20;
  out[10] = opp.untech / 60;
  out[11] = opp.poseFrame / 30;
  out[12] = opp.currentFrame / 60;
  out[13] = oppCards.length / 5;

  out[14] = (state.weather?.active ?? 21) / 21;
  out[15] = (state.weather?.displayed ?? 21) / 21;
  out[16] = (state.weather?.timer ?? 0) / 999;

  const projectiles = [];
  const oppMgr = state.objectManagers?.[1 - side];
  if (oppMgr) {
    for (const obj of managedObjects(oppMgr)) {
      if (!obj) continue;
      const dx = obj.positionX - self.positionX;
      const dy = obj.positionY - self.positionY;
      projectiles.push({ d2: dx * dx + dy * dy, obj });
    }
  }
  projectiles.sort((a, b) => a.d2 - b.d2);

  const maxProj = Math.min(4, projectiles.length);
  for (let i = 0; i < maxProj; i++) {
    const o = projectiles[i].obj;
    const base = 17 + i * 5;
    out[base] = 1;
    out[base + 1] = ((o.positionX - self.positionX) * dir) / 1280;
    out[base + 2] = (o.positionY - self.positionY) / 600;
    out[base + 3] = (o.speedX * dir) / 20;
    out[base + 4] = o.speedY / 20;
  }
  return out;
}

export function extractActionIds(state, side) {
  return [state.players[side].actionId | 0, state.players[1 - side].actionId | 0];
}

function isGuard(act) {
  return act >= 150 && act < 200;
}

function isHitKnock(act) {
  return act >= 50 && act < 150;
}

function isGuardV2(act) {
  return act >= 150 && act < 168;
}

function topCardUsable(cards) {
  return cards.length > 0 && cards.length >= (cards[0].cost || 1);
}

export function extractActionMask(state, side) {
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

export function encodeActionMaskByte(state, side) {
  const { btnMask, isPureHitstun } = extractActionMask(state, side);
  return btnMask | (isPureHitstun ? 0b1000000 : 0);
}

const ALL_BUTTONS = 0b111111;
const NON_ATTACK_BUTTONS = 0b111000;
const ATTACK_BUTTON_FIELDS = ['a', 'b', 'c'];
// 战斗计时读取 i16：1192 时停，1308 近战无敌，1310 投技无敌，1312 弹幕无敌，1314 擦弹。
const GRAB_INVUL_OFFSET = 1310;

function playerTimer(player, offset) {
  return player.mem ? readPlayerI16(player, offset) : 0;
}

export function extractActionMaskV2(state, side) {
  const self = state.players[side];
  // Even frozen inputs update the input manager and command history when a
  // phase consumes words. Fresh presses can also buffer through hitstop.
  const btnMask = nextMatchPhase(state).takesWord ? ALL_BUTTONS : 0;
  const isPureHitstun = isHitKnock(self.actionId) && self.untech > 0;
  return { btnMask, isPureHitstun };
}

export function encodeActionMaskByteV2(state, side) {
  const { btnMask, isPureHitstun } = extractActionMaskV2(state, side);
  return btnMask | (isPureHitstun ? 0b1000000 : 0);
}

// Set bits mark channels with full supervision weight. Other channels can
// still learn buffered presses and releases under a lower, state-only weight.
export function extractButtonSupervisionMaskV2(state, side) {
  const { btnMask } = extractActionMaskV2(state, side);
  if (!btnMask) return 0;

  const self = state.players[side];
  const opponent = state.players[1 - side];
  if (self.poseCancellable && !self.hitstop && !playerTimer(opponent, timeStopOffset))
    return btnMask;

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

function finiteFeatures(out) {
  for (let i = 0; i < out.length; i++) {
    if (!Number.isFinite(out[i])) out[i] = 0;
  }
  return out;
}

function sequenceProgress(player) {
  // The engine stores sequenceLength in poses and currentFrame in frames.
  if (!(player.sequenceLength > 0)) return 0;
  const poseProgress = player.poseDuration > 0 ? player.poseFrame / player.poseDuration : 0;
  return Math.max(0, Math.min(1, (player.poseId + poseProgress) / player.sequenceLength));
}

function writeHandAndCombat(out, offset, player) {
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
  out[base + 4] = Math.max(0, playerTimer(player, grazeOffset)) / 60;
  out[base + 5] = Math.max(0, playerTimer(player, meleeInvulOffset)) / 60;
  out[base + 6] = Math.max(0, playerTimer(player, projectileInvulOffset)) / 60;
  out[base + 7] = Math.max(0, playerTimer(player, GRAB_INVUL_OFFSET)) / 60;
  out[base + 8] = Math.max(0, playerTimer(player, timeStopOffset)) / 60;
  out[base + 9] = player.poseHighJumpCancellable ? 1 : 0;
  out[base + 10] = player.collisionType === 3 ? 1 : 0;
}

function topCardUsableV2(player, state) {
  const cards = player.hand?.cards ?? [];
  if (!cards[0]) return false;
  const weather = player.mem ? readPlayerI32(player, playerWeatherOffset) : state.weather?.active;
  return (
    weather === 11 || cards.length >= Math.max(1, (cards[0].cost || 1) - (weather === 2 ? 1 : 0))
  );
}

export function extractSelfFeaturesV2(state, side) {
  return writeSelfFeaturesV2(state, side, new Float32Array(SELF_DIM_V2));
}

// self[0–18] 为运动、资源和当前动作，19–28 为取消、动作进度与连段，29–34 为卡牌和防御受击状态。
// 35–49 是五张手牌各三个值，50–60 为碰撞、无敌计时及高跳取消。宏编码器从 61 起续写。
export function writeSelfFeaturesV2(state, side, out) {
  const self = state.players[side];
  const cards = self.hand?.cards ?? [];
  const topCardId = cards[0]?.id;
  writeSelfFeatures(self, out);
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
export function extractEnvFeaturesV2(state, side) {
  const opp = state.players[1 - side];
  const out = new Float32Array(ENV_DIM_V2);
  out.set(extractEnvFeatures(state, side));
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
// v5 的 138–141 为分身开启、剩余时间及相关标志，读取 mem 的 2262（i16）、2264 和 2257（字节）。
// 通用 generic-macro-v3（115+91）将五张牌及轮牌摘要直接放在 77–111、112–114。
export const MACRO_V3_SCHEMA = 'youmu-allchar-macro-v3';
export const MACRO_V3_SELF_DIM = 100,
  MACRO_V3_ENV_DIM = 102;
export const MACRO_V4_SCHEMA = 'youmu-allchar-macro-v4';
export const HAND_SLOTS = 5;
export const CARD_EMBED_VOCAB = 257;
export const MACRO_V4_CARD_DIM = HAND_SLOTS * 7 + 3;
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

// Ground-slam approach/bounce, ground knockdown and the three get-ups.
// The round-loss branch (99) has no combat wakeup choice.
const KNOCKDOWN_OR_WAKEUP = new Set([88, 89, 96, 97, 98, 197, 198, 199]);

// 以下为角色 mem 的字节偏移。2102 是轮牌锁，1228 是天气 11 的洗牌标志；天气从 1324 读取。
const CARD_LOCK_OFFSET = 2102;
const VAPOR_SHUFFLED_OFFSET = 1228;
const MAX_CLUSTER_LOG_COUNT = Math.log1p(24);
const GRAZABLE = 0x400000,
  GRAZE_DISABLED = 0x800000;

// 双方手牌各五槽独立编码：合法原始 ID 0–255 加一得 1–256，空槽或无效 ID 为 0，供嵌入层填充。
function cardToken(card) {
  const id = card?.id;
  return Number.isInteger(id) && id >= 0 && id <= 255 ? id + 1 : 0;
}

export function extractHandCardTokens(state, side) {
  const selfCards = new Uint16Array(HAND_SLOTS);
  const oppCards = new Uint16Array(HAND_SLOTS);
  const selfHand = state.players[side].hand?.cards;
  const oppHand = state.players[1 - side].hand?.cards;
  for (let slot = 0; slot < HAND_SLOTS; slot++) {
    selfCards[slot] = cardToken(selfHand?.[slot]);
    oppCards[slot] = cardToken(oppHand?.[slot]);
  }
  return { selfCards, oppCards };
}

function cardWeather(state, player) {
  return player.mem ? playerTimer(player, playerWeatherOffset) : state.weather?.active;
}

export function canScheduleCardCycle(state, side) {
  const player = state.players[side];
  return (
    state.matchState === fighting &&
    player.hp > 0 &&
    player.actionId <= 599 &&
    (player.hand?.cards?.length ?? 0) >= 2 &&
    !player.mem?.[CARD_LOCK_OFFSET] &&
    (cardWeather(state, player) !== 11 || !!player.mem?.[VAPOR_SHUFFLED_OFFSET])
  );
}

export function canCycleCardNow(state, side) {
  const player = state.players[side];
  return (
    canScheduleCardCycle(state, side) &&
    !player.hitstop &&
    !playerTimer(state.players[1 - side], timeStopOffset) &&
    !player.inputManager?.changeCard
  );
}

export function writeMacroV4CardFeatures(out, offset, state, side) {
  const player = state.players[side];
  const cards = player.hand?.cards ?? [];
  const weather = cardWeather(state, player);
  let firstAffordableSpell = HAND_SLOTS;
  for (let slot = 0; slot < HAND_SLOTS; slot++) {
    const card = cards[slot];
    const token = cardToken(card);
    const id = token - 1;
    const cost = Number.isFinite(card?.cost) ? card.cost : 0;
    const affordable =
      token > 0 && (weather === 11 || cards.length >= Math.max(1, cost - (weather === 2 ? 1 : 0)));
    const spell = id >= 200;
    if (affordable && spell && firstAffordableSpell === HAND_SLOTS) firstAffordableSpell = slot;
    out.set(
      [
        +!!card,
        cost / 5,
        +affordable,
        +spell,
        +(id >= 100 && id < 200),
        +(id >= 0 && id < 100),
        slot / (HAND_SLOTS - 1),
      ],
      offset + slot * 7,
    );
  }
  // A full rotation is the sentinel when no slot can pay for a spell.
  out.set(
    [
      +(firstAffordableSpell === 0),
      firstAffordableSpell / HAND_SLOTS,
      +canCycleCardNow(state, side),
    ],
    offset + HAND_SLOTS * 7,
  );
}

function projectileClusters(state, side, data, own, v5) {
  const owner = own ? side : 1 - side;
  const manager = state.objectManagers?.[owner];
  if (!manager) return [];
  const self = state.players[side];
  const target = state.players[1 - owner];
  const facing = self.direction === -1 ? -1 : 1;
  const ctx = { state, data };
  const groups = new Map();
  for (const obj of managedObjects(manager)) {
    const durability = remainingCollisions(obj);
    if (obj.lifetime === 0 || obj.collisionType !== 0 || durability <= 0 || obj.ally !== owner)
      continue;
    // Use the same frame lookup as combat, including attached object poses.
    const anim = objectAnimation(ctx, obj);
    if (!anim) continue;
    const { frame, sequence } = anim;
    const active = frame.attackBoxes.length > 0 || obj.customRect != null;
    if (!active && (!own || !collisionHurtBoxes(frame).length)) continue;

    const dx = (obj.positionX - target.positionX) * facing;
    const dy = obj.positionY - target.positionY;
    const distance = Math.hypot(dx, dy);
    const vx = obj.speedX * obj.direction * facing;
    const vy = obj.speedY;
    // Clash resolution compares signed sequence locks and consumes collisionLimit.
    const priority = ((sequence.actionLock || sequence.moveLock) << 16) >> 16;
    const clash = Math.max(0, priority) + durability;
    // Combat allows grazing only when the grazable bit is set without the override.
    const ungrazeable =
      active && (frame.attackFlags.value & (GRAZABLE | GRAZE_DISABLED)) !== GRAZABLE;
    const approaching = distance > 0 ? -(dx * vx + dy * vy) / distance : 0;
    let group = groups.get(obj.actionId);
    if (!group) {
      group = {
        actionId: obj.actionId,
        points: [],
        nearest: { distance: Infinity },
        vx: 0,
        vy: 0,
        clash: 0,
        ungrazeable: false,
        damage: 0,
        approaching: 0,
        age: Infinity,
        active: false,
      };
      groups.set(obj.actionId, group);
    }
    if (v5) {
      group.maxDurability = Math.max(group.maxDurability ?? 0, durability);
      group.totalDurability = (group.totalDurability ?? 0) + durability;
      group.maxPriority = Math.max(group.maxPriority ?? -Infinity, priority);
    }
    group.points.push({ dx, dy });
    if (distance < group.nearest.distance) group.nearest = { dx, dy, distance };
    group.vx += vx;
    group.vy += vy;
    group.clash = Math.max(group.clash, clash);
    group.ungrazeable ||= ungrazeable;
    group.damage = Math.max(group.damage, frame.traits.damage);
    group.approaching = Math.max(group.approaching, approaching);
    group.age = Math.min(group.age, obj.currentFrame);
    group.active ||= active;
  }
  return [...groups.values()].sort(
    (a, b) =>
      b.ungrazeable - a.ungrazeable ||
      b.clash - a.clash ||
      a.nearest.distance - b.nearest.distance ||
      a.actionId - b.actionId,
  );
}

function clusterRadius(points) {
  let x = 0,
    y = 0;
  for (const { dx, dy } of points) {
    x += dx;
    y += dy;
  }
  x /= points.length;
  y /= points.length;
  let radius = 0;
  for (const { dx, dy } of points) radius = Math.max(radius, Math.hypot(dx - x, dy - y));
  return radius;
}

// 双方各自按 actionId 聚簇。每簇前六项依次为存在、对数数量、距目标最近对象的相对 x/y 和平均 x/y 速度。
// 敌簇再写半径、相杀强度、不可擦弹、最大伤害、最大接近速度、最小帧龄；己簇只追加相杀强度和攻击是否生效。
// v5 在簇尾追加最大耐久、最大优先级；敌簇在二者之间另存总耐久的对数值。
function writeProjectileClusters(out, offset, state, side, data, own, v5 = false) {
  const maxClusters = own ? OWN_PROJECTILE_CLUSTERS : OPP_PROJECTILE_CLUSTERS;
  const clusterDim = v5
    ? own
      ? V5_OWN_CLUSTER_DIM
      : V5_OPP_CLUSTER_DIM
    : own
      ? OWN_CLUSTER_DIM
      : OPP_CLUSTER_DIM;
  const clusters = projectileClusters(state, side, data, own, v5).slice(0, maxClusters);
  for (const [index, cluster] of clusters.entries()) {
    const count = cluster.points.length;
    const base = [
      1,
      Math.log1p(count) / MAX_CLUSTER_LOG_COUNT,
      cluster.nearest.dx / 1280,
      cluster.nearest.dy / 600,
      cluster.vx / count / 20,
      cluster.vy / count / 20,
    ];
    const strength = Math.min(1, cluster.clash / 32);
    const extra = own
      ? [strength, +cluster.active]
      : [
          clusterRadius(cluster.points) / 600,
          strength,
          +cluster.ungrazeable,
          Math.min(1, cluster.damage / 1000),
          Math.min(1, cluster.approaching / 20),
          Math.min(1, cluster.age / 120),
        ];
    if (v5) {
      extra.push(Math.min(1, cluster.maxDurability / 16));
      if (!own) extra.push(Math.min(1, Math.log1p(cluster.totalDurability) / Math.log1p(64)));
      extra.push(Math.max(-1, Math.min(1, cluster.maxPriority / 16)));
    }
    out.set([...base, ...extra], offset + index * clusterDim);
  }
}

export function remainingPoseTicks(data, p) {
  const ring = data.actionSequences(p.characterId, p.actionId).sequences;
  const poses = ring[p.sequenceId % ring.length].poses;
  return poses.slice(p.poseId).reduce((sum, pose) => sum + pose.duration, -p.poseFrame);
}

// 妖梦 v3 起 env[91–101] 为对手墙距、防御姿态、剩余防御时间及相关条件，含 mem[2062] 与偏移 1186 的 i16。
// v4 的 102–173、174–189 分别容纳六个敌簇和两个己簇；v5 扩为 102–191、192–211。
// v5 的 212–214 依次标记受击且达到连段上限、倒地或起身、指定技能或符卡动作尚不可取消且无碰撞。
export function macroEnvFeatures(state, side, width, data) {
  const base = extractEnvFeaturesV2(state, side);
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
    const wall = Math.min(q.positionX - STAGE_MIN_X, STAGE_MAX_X - q.positionX);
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
          (q.maxSpirit >= 200 || playerTimer(q, playerWeatherOffset) === 0) &&
          !q.mem[2062]
        ),
        playerTimer(q, 1186) / 120,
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
        +KNOCKDOWN_OR_WAKEUP.has(action),
        +(action >= 500 && action < 700 && !opp.poseCancellable && opp.collisionType === 0),
      ],
      V5_COMBAT_START,
    );
    return finiteFeatures(features);
  }
  if (v4) {
    writeProjectileClusters(features, MACRO_V3_ENV_DIM, state, side, data, false);
    writeProjectileClusters(
      features,
      MACRO_V3_ENV_DIM + OPP_PROJECTILE_CLUSTERS * OPP_CLUSTER_DIM,
      state,
      side,
      data,
      true,
    );
    return finiteFeatures(features);
  }
  return features;
}
