import type {
  BattleData, BattleEvent, BattleState, NormalRewardBreakdown, NormalRewardProfile,
  NormalRewardTerm, RewardLedger, Side,
} from '../types/soku.d.ts';

export const rewardProfiles: readonly ['legacy', 'rival_normal_v3_3', 'clean_v2'];
/** 各项奖励的 [系数, 单方额度]；无限额度表示为 Infinity。 */
export const normalRewardTable: Readonly<Record<NormalRewardTerm, readonly [number, number]>>;

interface RewardObserver {
  active: boolean;
  reward(index: number, delta: number): void;
}

interface RewardTracker {
  ledger: RewardLedger;
  totals: NormalRewardBreakdown;
  before(state: BattleState): void;
  event(event: BattleEvent, state: BattleState): void;
  frame(before: BattleState, after: BattleState, roundEnd: boolean, terminal?: boolean): void;
  finishMatch(complete: boolean, score: readonly [number, number]): void;
  /** 返回并清零尚未领取的增量。 */
  take(): number;
}

/** 创建正常对局的奖励账本，clean_v2 要求学习侧是妖梦。 */
export function normalMatchReward(profile: Exclude<NormalRewardProfile, 'legacy'>, side: Side,
  data: BattleData | undefined, initial: BattleState,
  snapshot?: { tag?: string; category?: string } | null, observer?: RewardObserver | null): RewardTracker;
