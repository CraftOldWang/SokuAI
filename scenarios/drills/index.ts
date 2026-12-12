/**
 * 【scenarios/ 场景层】定义专项练习的类别、配置和允许的起手动作。
 * 快照校验与练习采样共用此表，确保起始状态符合练习目标。
 */

export const remiliaCategories = Object.freeze(['remilia_22b_defense', 'remilia_564_punish']);
export const replaySpecialistProfiles = Object.freeze({
  tech_catch: 'tech_reactive',
  guard_crush: 'iron_turtle',
  whiff_punish: 'defense-sparring',
});
export const specialistProfiles = Object.freeze({
  ...replaySpecialistProfiles,
  [remiliaCategories[0]]: 'remilia_22b',
  [remiliaCategories[1]]: 'remilia_22b',
});

export const startingActions: Readonly<Record<string, readonly number[]>> = Object.freeze({
  guard_crush_followup: [143, 145],
  '22b_crush': [143, 145],
  remilia_22b: [560, 564],
  remilia_22b_defense: [560],
  remilia_564_punish: [564],
});
