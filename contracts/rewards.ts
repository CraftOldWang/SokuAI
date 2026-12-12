/**
 * 【contracts/ 契约层】固定奖励分项在数组中的位置。
 * 训练端和报表端用同一份名称表及反向索引读写分项。
 */

/** 数组下标就是奖励列号，训练和报表依赖相同顺序。 */
export const rewardKeys = [
  'damageDealt',
  'damageTaken',
  'winBonus',
  'selfGuardCrush',
  'lowSpiritFlight',
  'limit100',
  'comboDrop',
  'techCatch',
  'punish',
  'guardCrush',
  'spiritDamage',
  'counterHit',
  'escapeCatch',
  'graze',
  'wastedSpell',
  'block',
  'counterTaken',
  'uncoveredCharge',
  'gapless236b',
  'gapped236',
  'chargedGuardCrush',
  'ordinaryGuardCrush',
  'limit100SpiritWaste',
  'remiliaReboundPunish',
  'remiliaReboundMiss',
  'rawAttackSpell',
  'rawChargeAttempt',
];
/** 按奖励名称定位累计数组中的列。 */
export const rewardIndex = Object.fromEntries(rewardKeys.map((key, i) => [key, i]));
