// 链路 4 · 专项快照练习。提供受身和蕾米莉亚 22B 陪练输入，结合引擎事件与前后帧判定抓受身、挥空反击和反弹后的反击。
import { rewardIndex } from './behavior-telemetry.mjs';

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

export function remilia22bOpponent(state, side) {
  const p = state.players[side],
    q = state.players[1 - side];
  if (p.actionId === 560) return p.prevWord & 32;
  if (p.actionId === 564) return 0;
  return (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX) ? 8 : 4;
}
export const inAirTech = (p) => p.actionId === 180 || p.actionId === 181;
export const techCandidate = (p) =>
  p.positionY > 0 &&
  p.actionId >= 50 &&
  p.actionId < 143 &&
  p.hp > 0 &&
  p.realLimit < 100 &&
  p.untech <= 8;
export const responses = ['tech_mash_ja', 'tech_bullet', 'tech_guard'];

export function techDefense({ rng, response, forward }) {
  let choice,
    button,
    started,
    lastTech = false,
    techForward;
  return (state, side) => {
    const p = state.players[side],
      q = state.players[1 - side];
    const back = (p.positionX === q.positionX ? p.direction < 0 : p.positionX > q.positionX)
      ? 8
      : 4;
    if (inAirTech(p) && !lastTech) {
      choice = response ?? responses[Math.floor(rng() * responses.length)];
      button = choice === 'tech_mash_ja' ? 16 : rng() < 0.5 ? 32 : 64;
      started = state.frame;
    }
    lastTech = inAirTech(p);
    if (techCandidate(p) && p.untech === 0) {
      techForward ??= forward ?? rng() < 0.5;
      const dir = (p.direction === 1) === techForward ? 8 : 4;
      return dir | (p.prevWord & 16 ? 32 : 16);
    }
    techForward = undefined;
    if (started !== undefined && state.frame - started < 45 && p.positionY > 0) {
      if (choice === 'tech_guard') return back;
      return p.prevWord & button ? 0 : button;
    }
    return back;
  };
}

// One bonus per actual tech, or per original whiff. Trading, blocking or
// leaving the original recovery closes the clean punish opportunity.
export function specialistDrill(
  initial,
  side,
  category,
  { techCatchBonus = 0, punishBonus = 0 },
  observer,
) {
  if (![techCatchBonus, punishBonus].every((n) => Number.isFinite(n) && n >= 0))
    throw Error('Invalid specialist bonus');
  const start = initial.frame,
    original = initial.players[1 - side].actionId;
  const rebound = remiliaCategories.includes(category);
  let tech = -Infinity,
    punishOpen = category === 'whiff_punish' || category === remiliaCategories[1];
  let hit = false,
    taken = false,
    blocked = false,
    blocked22b = false,
    victim;
  const stats = {
    specialistEpisode: true,
    specialistCategory: category,
    techCatches: 0,
    cleanPunishes: 0,
  };
  return {
    stats,
    event(e) {
      if (e.kind === 'comboHit' && e.amount > 0) {
        if (e.side === side) hit = true;
        else taken = true;
      }
      if (e.kind === 'hit' && e.side === side) victim = e.actionId;
      if (e.kind === 'spiritBlocked' || e.kind === 'wrongblock') blocked = true;
      if (e.kind === 'blockedContact' && e.side === side && e.actionId === 560) blocked22b = true;
    },
    tick(before, after) {
      const p = before.players[1 - side],
        q = after.players[1 - side];
      let reward = 0;
      // 空中受身发生后，接下来的 45 帧内首次命中才计抓受身；蕾米莉亚的反弹反击另按动作 564 核对受击目标。
      if (category === 'tech_catch' && techCandidate(p) && inAirTech(q)) tech = after.frame;
      if (hit && after.frame > tech && after.frame - tech <= 45) {
        stats.techCatches++;
        tech = -Infinity;
        reward += techCatchBonus;
        if (observer?.active) observer.reward(rewardIndex.techCatch, techCatchBonus);
      }
      if (
        rebound &&
        category === remiliaCategories[0] &&
        p.actionId === 560 &&
        q.actionId === 564
      ) {
        punishOpen = blocked22b && !taken;
      }
      const target = rebound ? 564 : original;
      if (
        punishOpen &&
        !taken &&
        hit &&
        victim === target &&
        (rebound || (!blocked && after.frame - start <= 35))
      ) {
        stats.cleanPunishes++;
        reward += punishBonus;
        if (observer?.active) observer.reward(rewardIndex.punish, punishBonus);
      }
      if (
        taken ||
        (!rebound && blocked) ||
        hit ||
        q.actionId !== target ||
        (!rebound && p.actionId === target && q.currentFrame < p.currentFrame)
      )
        punishOpen = false;
      if (q.actionId !== 560) blocked22b = false;
      hit = taken = blocked = false;
      victim = undefined;
      return reward;
    },
  };
}
