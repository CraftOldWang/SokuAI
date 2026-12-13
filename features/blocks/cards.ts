/**
 * 【features/ 观测编码层】把双方手牌编码为类别编号和连续特征。
 * 特征写入器按卡槽读取战局，结合天气和费用判断轮牌价值。
 */

import type { BattleState, Side, HandCard } from '../../battle/types.ts';
import type { FeatureBlock } from '../types.ts';
import { finiteOr } from './range.ts';
import { cardWeather, canCycleCardNow } from '../../macro/mechanics/cards.ts';

export const HAND_SLOTS = 5;
export const CARD_EMBED_VOCAB = 257;
export const MACRO_V4_CARD_DIM = HAND_SLOTS * 7 + 3;
function cardToken(card?: HandCard) {
  const id = card?.id;
  return id !== undefined && Number.isInteger(id) && id >= 0 && id <= 255 ? id + 1 : 0;
}

/** 按本方和对方分别返回卡槽编号，有效卡号加一，零留给空槽或无效卡。 */
export function extractHandCardTokens(state: BattleState, side: Side) {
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

/** 从 offset 写入本方逐牌特征和轮牌摘要，无可支付符卡时用一整轮表示。 */
export function writeMacroV4CardFeatures(
  out: Float32Array,
  offset: number,
  state: BattleState,
  side: Side,
  useCostMargin = false,
) {
  const player = state.players[side];
  const cards = player.hand?.cards ?? [];
  const weather = cardWeather(state, player);
  let firstAffordableSpell = HAND_SLOTS;
  for (let slot = 0; slot < HAND_SLOTS; slot++) {
    const card = cards[slot];
    const token = cardToken(card);
    const id = token - 1;
    const cost = finiteOr(card?.cost, 0);
    const required = weather === 11 ? 1 : Math.max(1, cost - (weather === 2 ? 1 : 0));
    const affordable = token > 0 && cards.length >= required;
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
        useCostMargin
          ? token > 0
            ? (cards.length - required) / HAND_SLOTS
            : 0
          : slot / (HAND_SLOTS - 1),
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

export const cards: FeatureBlock = {
  id: 'cards',
  /** 连续区写本方用牌条件，类别区按先己后敌的顺序排列牌号。 */
  write({ state, side }, { dense, tokens }) {
    writeMacroV4CardFeatures(dense, 0, state, side, true);
    for (let slot = 0; slot < HAND_SLOTS; slot++) {
      tokens[slot] = cardToken(state.players[side].hand.cards[slot]);
      tokens[slot + HAND_SLOTS] = cardToken(state.players[1 - side].hand.cards[slot]);
    }
  },
};
