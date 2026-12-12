/**
 * 【agents/lua/ 脚本玩家层】为脚本调用方保留角色和卡组入口。
 * 角色编号与选牌规则由 battle 的对手配置提供。
 */

// Scenarios and agents use the same profile reader.
export { characterIds, godDeck } from '../../battle/god-profile.ts';
