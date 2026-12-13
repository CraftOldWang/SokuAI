/** 跨角色共用动作类别，编号 0 留给无法编码的动作。 */
export function getActionCategory(id: number): number {
  if (!Number.isInteger(id) || id < 0 || id >= 2048) return 0;
  if (id <= 5) return 1;
  if (id <= 10) return 2;
  if (id === 88 || id === 89 || (id >= 96 && id <= 98)) return 4;
  if (id === 143 || id === 145) return 5;
  if (id >= 50 && id <= 149) return 3;
  if (id >= 150 && id <= 158) return 6;
  if (id >= 159 && id <= 166) return 7;
  if (id === 180 || id === 181) return 8;
  if (id >= 197 && id <= 199) return 9;
  if (id >= 200 && id <= 219) return 10;
  if (id >= 220 && id <= 226) return 11;
  if (id >= 300 && id < 400) return 12;
  if (id >= 400 && id < 500) return 13;
  if (id >= 500 && id < 600) return 14;
  if (id >= 600 && id < 690) return 15;
  if (id >= 690 && id < 700) return 16;
  return 17;
}

/** 每个角色独占连续的 2048 行，双方共用同一张嵌入表。 */
export function getCharacterActionToken(charId: number, actionId: number): number {
  return Number.isInteger(charId) &&
    charId >= 0 &&
    charId < 20 &&
    Number.isInteger(actionId) &&
    actionId >= 0 &&
    actionId < 2048
    ? 1 + charId * 2048 + actionId
    : 0;
}
