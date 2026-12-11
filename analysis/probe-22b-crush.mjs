// 旧版妖梦 22B 破防探针。
// probeCrush 从给定局面试跑跳取消和地面追击路线，记录动作与命中。
import { advance, fighting } from './pressure/pressure-engine.mjs';
const { createMacroExecutor, extractMacroMasks, hasMacroDecision, DELAY_BUCKETS, MACRO_NAMES } =
  await import('../ml/macros.mjs');
const { alwaysTechWord } = await import('../ml/combo-drill.mjs');

const macro = (name) => MACRO_NAMES.indexOf(name);
const jumpMacros = ['HIGH_JUMP_NEUTRAL', 'HIGH_JUMP_FORWARD', 'HIGH_JUMP_BACKWARD'].map(macro);
const j2a = macro('2A'),
  twoC = macro('2C');

export function probeCrush(initial, side, data) {
  const previousTap = globalThis.pressureTap;
  try {
    return measureCrush(initial, side, data);
  } finally {
    globalThis.pressureTap = previousTap;
  }
}

function measureCrush(initial, side, data) {
  const options = {
    data,
    side,
    actionable: true,
    v3: true,
    v4: true,
    exactHold: true,
    myonDeliveryGate: true,
  };
  const results = [];
  const routes = jumpMacros.flatMap((jump) =>
    [0, 4, 8, 12, 16].map((wait) => ({ route: [jump, j2a, twoC], wait })),
  );
  routes.push(
    ...[twoC, macro('A'), macro('3A'), macro('6A'), macro('66A'), macro('236B'), macro('236C')].map(
      (move) => ({ route: [move], wait: 0 }),
    ),
  );
  for (const { route, wait } of routes) {
    const aerial = route.length > 1,
      choices = [],
      hits = [],
      transitions = [];
    let state = initial,
      phase = 0,
      firstStun = false,
      dropped = false,
      landed,
      airborne,
      crushExit;
    const shotHandles = new Set();
    globalThis.pressureTap = {
      action() {},
      dispatch() {},
      block() {},
      sequence(_ctx, object, id) {
        if (object.owner !== side) return;
        if (id === 5) shotHandles.add(object.handle);
        else shotHandles.delete(object.handle);
      },
      spawn(_ctx, object, parent) {
        if (object.owner === side && shotHandles.has(parent.handle)) shotHandles.add(object.handle);
      },
    };
    let lastHit;
    const stats = {
      event(e) {
        if (e.kind === 'comboHit' && e.side === side && e.amount > 0) lastHit = e;
      },
    };
    const executor = createMacroExecutor(options);
    const hp = initial.players[1 - side].hp;
    for (let tick = 0; tick < 115 && state.matchState === fighting; tick++) {
      const p = state.players[side],
        q = state.players[1 - side];
      if (executor.needsDecision(state)) {
        const masks = extractMacroMasks(state, side, options);
        const next = route[phase];
        const eligible =
          phase < route.length &&
          (!aerial
            ? true
            : phase === 0
              ? p.actionId === 560
              : phase === 1
                ? airborne !== undefined && tick >= airborne + wait && p.positionY > 0
                : landed !== undefined && firstStun && !dropped);
        let index = eligible
          ? DELAY_BUCKETS.findIndex((_, i) => masks.delayMask[next] & (1 << i))
          : -1;
        if (index >= 0) {
          executor.startMacro(state, next, DELAY_BUCKETS[index]);
          choices.push({
            macro: next,
            delay: DELAY_BUCKETS[index],
            frame: tick,
            from: p.actionId,
            dx: Math.abs(p.positionX - q.positionX),
            y: p.positionY,
          });
          phase++;
        } else if (hasMacroDecision(state, side, masks)) {
          index = DELAY_BUCKETS.findIndex((_, i) => masks.delayMask[0] & (1 << i));
          if (index >= 0) executor.startMacro(state, 0, DELAY_BUCKETS[index]);
        }
      }
      const own = executor.nextWord(state),
        foe = alwaysTechWord(state, 1 - side);
      lastHit = undefined;
      const after = advance(state, side ? foe : own, side ? own : foe, data, { stats });
      const a = after.players[side],
        d = after.players[1 - side];
      if (a.positionY > 0) airborne ??= tick + 1;
      if (![143, 145].includes(d.actionId)) crushExit ??= tick + 1;
      if (a.actionId !== p.actionId) transitions.push({ frame: tick + 1, action: a.actionId });
      if (p.positionY > 0 && a.positionY === 0) landed ??= tick + 1;
      if (lastHit) {
        if (lastHit.actionId === 308) firstStun = true;
        const sourced2c = lastHit.actionId === 412 || shotHandles.has(lastHit.object?.handle);
        hits.push({
          frame: tick + 1,
          action: lastHit.actionId,
          source: sourced2c ? 412 : lastHit.actionId,
          damage: lastHit.amount,
          hpDamage: q.hp - d.hp,
          comboCount: a.comboCount,
          dx: Math.abs(a.positionX - d.positionX),
        });
      }
      if (firstStun && !(d.actionId >= 50 && d.actionId <= 99)) dropped = true;
      state = after;
      if (
        (aerial && !phase && a.actionId !== 560) ||
        dropped ||
        d.hp <= 0 ||
        (!hits.length && crushExit !== undefined && tick - crushExit >= 8)
      )
        break;
    }
    const opener = hits.find((hit) => hit.action === 308);
    const shot = transitions.find((row) => row.action === 412);
    const conversion =
      shot &&
      opener &&
      hits.find(
        (hit) =>
          hit.frame >= shot.frame &&
          hit.frame > opener.frame &&
          hit.comboCount > opener.comboCount &&
          hit.source === 412,
      );
    results.push({
      spacing: Math.abs(initial.players[side].positionX - initial.players[1 - side].positionX),
      height: initial.players[1 - side].positionY,
      choices,
      transitions,
      landed,
      hits,
      crushExit,
      airborne,
      damage: hp - state.players[1 - side].hp,
      connected: Boolean(conversion),
      aerial,
      converted: hits.some((hit) => hit.frame <= crushExit),
      raw2c:
        !aerial &&
        route[0] === twoC &&
        hits.some((hit) => hit.frame <= crushExit && hit.source === 412),
    });
  }
  const rank = (a, b) =>
    Number(b.connected) - Number(a.connected) ||
    Number(b.converted) - Number(a.converted) ||
    b.damage - a.damage ||
    (a.hits[0]?.frame ?? Infinity) - (b.hits[0]?.frame ?? Infinity);
  const air = results
    .filter((row) => row.aerial)
    .sort((a, b) =>
      a.connected && b.connected
        ? a.choices[1].frame - b.choices[1].frame || rank(a, b)
        : rank(a, b),
    );
  const best = air[0],
    fastest = air
      .filter((row) => row.choices[1])
      .sort((a, b) => a.choices[1].frame - b.choices[1].frame)[0];
  const alternative = results.filter((row) => !row.aerial && row.converted).sort(rank)[0];
  const direct2c = results.find((row) => row.raw2c);
  return { ...best, fastest, alternative, direct2c };
}
