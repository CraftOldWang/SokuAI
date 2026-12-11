// 链路五 · 观察常规对局中的中立交锋、脱压和被防 623 的后续结果，生成按机会计数的指标。
// Counters are additive across rounds, matches and character perspectives.
const inc = (counts, key, n = 1) => {
  counts[key] = (counts[key] ?? 0) + n;
};
const ratio = (n, d, scale = 100) => ({ n, d, value: d ? (n * scale) / d : null });
export function normalPlayMetrics(side, macroCounts) {
  const c = side.counts;
  const rate = (n, d, scale) => ratio(c[n] ?? 0, c[d] ?? 0, scale);
  const total = macroCounts?.reduce((a, b) => a + b, 0) ?? c.policyDecisions ?? 0;
  const passive = macroCounts
    ? [0, 2, 4].reduce((n, i) => n + (macroCounts[i] ?? 0), 0)
    : (c.passiveDecisions ?? 0);
  return {
    passiveShare: ratio(passive, total),
    passiveInputShare: rate('passiveInput', 'freeInputFrames'),
    offenseInitiation: rate('initiations', 'neutralExchanges'),
    bigRecoveryPunish: rate('bigRecoveryHits', 'bigRecoveryWindows'),
    blocked623CPunish: rate('blocked623CHits', 'blocked623CWindows'),
    multiConversion: ratio(c.normalMulti ?? c.multi ?? 0, c.normalCombos ?? c.combos ?? 0),
    comboDamage: ratio(
      c.comboDamageTotal ??
        Object.entries(c).reduce((sum, [k, v]) => sum + (k.startsWith('damage.') ? v : 0), 0),
      c.normalCombos ?? c.combos ?? 0,
      1,
    ),
    multiDamage: ratio(
      c.multiDamageTotal ?? 0,
      c.multiDamageTotal != null ? (c.normalMulti ?? c.multi ?? 0) : 0,
      1,
    ),
    freeze: rate('neutralFreezeFrames', 'neutralFrames'),
    backwalk: ratio(c.backwalk ?? 0, side.frames),
    escape2dd: rate('escape2ddSuccess', 'escape2ddEligible'),
    escape28: rate('escape28Success', 'escape28Eligible'),
    escape6D: rate('escape6DSuccess', 'escape6DEligible'),
    loopEscape: rate('loopEscaped', 'loopOpportunities'),
  };
}

export function blocked623Outcome(cast) {
  // 623 已在连段中或先命中再被防时，跳过这次被防结果分类。
  if (!cast.blocked || cast.comboAtEntry || cast.hitBeforeBlock) return null;
  if (cast.hit) return 'punished';
  if ([602, 605].includes(cast.next) && cast.paid) return 'cancelled';
  if (cast.next == null || ([602, 605].includes(cast.next) && cast.cancelCensored))
    return 'censored';
  return cast.attempt ? 'attempted' : cast.passive ? 'missedPassive' : 'other';
}

const atRest = (id) => id <= 5;
const free = (id) => id < 50 || (id >= 200 && id <= 214);
export function normalEscapeAction(id, word, facing, movement, previous) {
  const forward = facing === 1 ? 8 : 4;
  if (
    id >= 208 &&
    id <= 212 &&
    word & 1 &&
    !(word & 128) &&
    movement & { 208: 4, 209: 16, 210: 8, 211: 4, 212: 16 }[id]
  )
    return '28';
  if (
    [200, 202, 214].includes(id) &&
    (word & 143) === (128 | forward) &&
    (previous & 143) !== (128 | forward)
  )
    return '6D';
  return null;
}
export function passiveInput(word, facing) {
  const back = facing === 1 ? 4 : 8;
  return word === 0 || word === back || word === (back | 2);
}
export const escapeMethods = ['2dd', '28', '6D'];

export function neutralObserver(counts) {
  const freeze = counts.map(() => ({ run: 0, x: 0, y: 0 }));
  let freeTicks = 0,
    open = true,
    started = [false, false],
    lastFrame = -1;
  return {
    attack(side) {
      started[side] = true;
    },
    frame(frame, positions, actions, threat, contact) {
      const neutral = actions.every(free) && !threat && !contact;
      if (lastFrame < 0 || lastFrame !== frame - 1) {
        open = true;
        freeTicks = 0;
      }
      lastFrame = frame;
      if (open && (started.some(Boolean) || contact)) {
        for (let i = 0; i < 2; i++) {
          inc(counts[i], 'neutralExchanges');
          if (started[i]) inc(counts[i], 'initiations');
        }
        open = false;
      }
      freeTicks = neutral && !started.some(Boolean) ? freeTicks + 1 : 0;
      if (freeTicks >= 15) open = true;
      for (let i = 0; i < 2; i++) {
        const s = freeze[i],
          p = positions[i];
        if (!neutral) {
          s.run = 0;
          continue;
        }
        inc(counts[i], 'neutralFrames');
        if (started[i] || p.approached) {
          s.run = 0;
          continue;
        }
        if (!s.run || Math.abs(p.x - s.x) >= 20 || Math.abs(p.y - s.y) >= 20) {
          s.run = 0;
          s.x = p.x;
          s.y = p.y;
        }
        if (++s.run >= 60) inc(counts[i], 'neutralFreezeFrames', s.run === 60 ? 60 : 1);
      }
      started = [false, false];
    },
    end() {
      if (open && freeTicks >= 15) for (const c of counts) inc(c, 'neutralExchanges');
    },
  };
}

// One denominator and at most one success per method within a pressure episode.
// A receipt must survive 8 ticks or deal damage earlier; a reblock/hit voids it.
export function escapeObserver(counts) {
  let episode = null,
    loop = null,
    successes = [];
  function eligible(kind) {
    if (episode && !episode.eligible.has(kind)) {
      episode.eligible.add(kind);
      inc(counts, 'escape' + kind + 'Eligible');
    }
  }
  function succeed(frame) {
    const attempt = episode?.pending;
    if (!attempt) return;
    if (!episode.success.has(attempt.kind)) {
      episode.success.add(attempt.kind);
      inc(counts, 'escape' + attempt.kind + 'Success');
      if (attempt.attacked) inc(counts, 'escape' + attempt.kind + 'PostAttack');
      successes.push({
        kind: attempt.kind,
        frame: attempt.frame,
        attack: Boolean(attempt.attacked),
        hit: false,
      });
    }
    episode.pending = null;
    episode.cleared = true;
    if (loop && frame <= loop.deadline) {
      inc(counts, 'loopEscaped');
      loop = null;
    }
  }
  function terminate() {
    episode = null;
  }
  return {
    block(frame) {
      if (!episode) {
        episode = {
          eligible: new Set(),
          success: new Set(),
          attempted: new Set(),
          pending: null,
          free: 0,
        };
        inc(counts, 'pressureEpisodes');
      }
      episode.pending = null;
      episode.free = 0;
      episode.cleared = false;
    },
    eligible,
    needs(kind) {
      return Boolean(episode && !episode.cleared && !episode.eligible.has(kind));
    },
    attempt(kind, frame) {
      if (!episode || episode.cleared) return;
      eligible(kind);
      inc(counts, 'escape' + kind + 'Receipts');
      if (!episode.attempted.has(kind)) {
        episode.attempted.add(kind);
        inc(counts, 'escape' + kind + 'Attempts');
      }
      episode.pending ??= { kind, frame };
    },
    openLoop(frame) {
      if (!episode) return;
      inc(counts, 'loopSequences');
      if (episode.sawLoop) inc(counts, 'loopRepeats');
      if (!episode.sawLoop) {
        inc(counts, 'loopOpportunities');
        loop = { deadline: frame + 60 };
        episode.sawLoop = true;
      } else loop = null;
    },
    ownAttack(frame) {
      if (episode?.pending && frame > episode.pending.frame) episode.pending.attacked = true;
      for (const s of successes)
        if (!s.attack && frame > s.frame && frame <= s.frame + 30) {
          s.attack = true;
          inc(counts, 'escape' + s.kind + 'PostAttack');
        }
    },
    hit(frame) {
      if (episode?.pending) succeed(frame);
      if (loop) {
        inc(counts, 'loopEscaped');
        loop = null;
      }
      for (const s of successes)
        if (!s.hit && frame >= s.frame && frame <= s.frame + 30) {
          s.hit = true;
          inc(counts, 'escape' + s.kind + 'PostHit');
        }
      terminate();
    },
    injured() {
      terminate();
      loop = null;
    },
    frame(frame, id) {
      if (loop && frame > loop.deadline) loop = null;
      successes = successes.filter((s) => frame <= s.frame + 30);
      if (!episode) return;
      if (episode.pending && frame - episode.pending.frame >= 8) succeed(frame);
      if (id >= 150 && id <= 166) episode.free = 0;
      else if (++episode.free >= 30) terminate();
    },
  };
}

export function freeInputFrame(player) {
  return !player.hitstop && (atRest(player.actionId) || free(player.actionId));
}
