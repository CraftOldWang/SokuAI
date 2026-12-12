/**
 * 【battle/ 仿真防腐层】集中列出妖梦专属动作、技能卡、符卡和物件编号。
 * 宏规划和特征提取用这些名字识别引擎中的妖梦状态。
 */

/** Normal attacks and shots used by the Youmu macro vocabulary and analysis. */
/** 妖梦普攻和射击的动作编号，供宏规划与招式分析共用。 */
export const YOUMU_ACTION_ID = {
  CLOSE_5A: 300,
  FAR_5A: 301,
  A_6: 302,
  A_2: 303,
  A_3: 304,
  DASH_A: 305,
  AIR_5A: 306,
  AIR_6A: 307,
  AIR_2A: 308,
  AIR_8A: 309,
  FAR_2A: 311,
  A_CHAIN_2: 320,
  A_CHAIN_3: 321,
  A_CHAIN_4: 322,
  A_CHAIN_5: 323,
  A_4: 330,
  B_5: 400,
  B_6: 401,
  B_2: 402,
  AIR_5B: 404,
  AIR_2B: 406,
  DASH_B: 408,
  C_5: 410,
  C_6: 411,
  C_2: 412,
  AIR_5C: 414,
  AIR_6C: 415,
  AIR_2C: 416,
  DASH_C: 418,
} as const;

/** Each pair gives the ground B and C actions. 236B's default skill has only one variant. */
/** 每对编号依次对应地面 B 和 C，默认 236B 只有一种变体。 */
export const YOUMU_SKILL_ACTION = {
  M236: { DEFAULT: { B: 500 }, ALT_1: { B: 505, C: 506 }, ALT_2: { B: 510, C: 511 } },
  M623: { DEFAULT: { B: 520, C: 521 }, ALT_1: { B: 525, C: 526 }, ALT_2: { B: 530, C: 531 } },
  M214: {
    DEFAULT: { B: 540, C: 541 },
    ALT_1: { B: 545, C: 546 },
    ALT_2: { B: 550, C: 551, AIR_B: 552, AIR_C: 553 },
  },
  M22: {
    DEFAULT: { B: 560, C: 561 },
    ALT_1: { B: 565, C: 566 },
    ALT_2: { B: 570, C: 571, AIR_B: 572, AIR_C: 573 },
  },
} as const;

export const YOUMU_SKILL_CARD_ID = {
  HANSHA_GEKAIZAN: 100,
  GENGETSU_ZAN: 101,
  SHOJI_RUTEN_ZAN: 102,
  YORIMASHI_NO_SHIBARI: 103,
  KEKKAFU_ZAN: 104,
  SHAKUBUKU_MUKEN: 105,
  SHINSHO_ZAN: 106,
  ASHIKI_TAMASHII: 107,
  RINKI_ZAN: 108,
  KEIGAN_KEN: 109,
  ZUJO_KASEN_ZAN: 110,
  KUSHIBI_HANSHIN: 111,
} as const;

/** Card ID in the deck and the action ID observed on activation. */
/** 把牌组内的卡号对应到实际发动后的动作编号。 */
export const YOUMU_SPELL = {
  PRESENT_WORLD_SLASH: { cardId: 200, actionId: 600 },
  MEDITATION_SLASH: { cardId: 201, actionId: 601 },
  SHORT_CLONE: { cardId: 202, actionId: 602, duration: 240 },
  ETERNAL_FUTURE_SLASH: { cardId: 203, actionId: 603 },
  MEIZU_JIKOU_ZAN: { cardId: 204, actionId: 604 },
  LONG_CLONE: { cardId: 205, actionId: 605, duration: 600 },
  OUKA_SENSEN: { cardId: 206, actionId: 606 },
  JOUBUTSU_TOKUDATSU_ZAN: { cardId: 207, actionId: 607 },
  ROKKON_SHOUJOU_ZAN: { cardId: 208, actionId: 608 },
  ENSHIN_RUTEN_ZAN: { cardId: 212, actionId: 612 },
} as const;

export const YOUMU_OBJECT_ID = {
  B_SHOT: 800,
  MYON_SHOT: 801,
  SKILL_214_EFFECT: 821,
  ETERNAL_FUTURE_SLASH_EFFECT: 853,
  MEIZU_JIKOU_ZAN_EFFECT: 854,
  MYON: 899,
} as const;
