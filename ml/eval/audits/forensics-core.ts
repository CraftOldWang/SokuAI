import type { BattleObserver, ObserverFrame } from '../../analyzers/observer.ts';
import type { BattleEvent } from '../../../battle/events.ts';
import { isFighting } from '../../../battle/queries/index.ts';

function totals() {
  return { fightingFrames: 0, hits: 0, damage: 0, blocks: 0, crushes: 0, techs: 0, counters: 0 };
}

/** Per-seat event totals for live matches. Replay tracing below also tracks object origins. */
export class ForensicObserver implements BattleObserver<ReturnType<typeof totals>[]> {
  private players = [totals(), totals()];
  reset() {
    this.players = [totals(), totals()];
  }
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    if (frame && isFighting(frame.before.state)) for (const p of this.players) p.fightingFrames++;
    for (const e of events) {
      switch (e.kind) {
        case 'hit_landed': {
          const p = this.players[e.attacker];
          p.hits++;
          p.damage += e.damage;
          p.counters += Number(e.isCounter);
          break;
        }
        case 'guard_occurred':
          this.players[e.defender].blocks++;
          break;
        case 'guard_crushed':
          this.players[e.defender].crushes++;
          break;
        case 'tech_started':
          this.players[e.side].techs++;
          break;
      }
    }
  }
  summary() {
    return structuredClone(this.players);
  }
}
import type { BattleState, BattleData, Side, PlayerState } from '../../../battle/types.ts';
// measureForensics 从指定录像视角累计攻防事件。
import assert from 'node:assert/strict';
import { initialize, fighting, guard, crush, stepper } from '../benchmarks/pressure-engine.ts';
const { animation, signedLimit } = await import('../../../battle/queries/replay.ts');

const SPELLS = new Set([600, 601, 602, 603, 604, 605, 606, 607, 608, 612]);
const myonCommand: Record<number, number> = {
  410: 2,
  414: 2,
  411: 3,
  415: 3,
  412: 5,
  416: 5,
  560: 8,
  561: 8,
  565: 9,
  566: 9,
  570: 10,
  571: 10,
  572: 10,
  573: 10,
};
const CLOSE = 180;
const isAttack = (id: number) => id >= 300 && id < 700;
const tallies = [
  'fightingFrames',
  'farFrames',
  'farNoBulletFrames',
  'farNoBulletBack',
  'farNoBulletBackOnly',
  'bulletBlocks',
  'uniqueBlocks',
  'bulletGrazes',
  'uniqueGrazes',
  'spells',
  'spellHits',
  'spellBlocks',
  'spellWhiffs',
  'techWhiffs',
  'farWhiffs',
  'confirmHits',
  'strings',
  'stringHits',
  'stringSpirit',
  'stringOrbs',
  'j6aGuards',
  'followups',
  'gappedJ6C',
  'gaplessJ6C',
  'otherGapless',
  'otherGapped',
  'unconnectedJ6C',
];
const counters = () => Object.fromEntries(tallies.map((k) => [k, 0]));

function bulletVisible(state: BattleState, data: BattleData, side: number) {
  const camera = state.camera;
  return state.objectManagers[side].slots.some((object) => {
    if (
      !object ||
      object.lifetime === 0 ||
      object.ally !== side ||
      object.collisionType !== 0 ||
      signedLimit(object.collisionLimit) <= 0 ||
      object.positionX < camera.leftEdge ||
      object.positionX > camera.rightEdge ||
      object.positionY < camera.bottomEdge ||
      object.positionY > camera.topEdge
    )
      return false;
    return (
      object.customRect != null ||
      Boolean(animation({ state, data }, object)?.frame.attackBoxes.length)
    );
  });
}

export function measureForensics(
  replay: import('../../../types/soku.d.ts').ParsedReplay,
  data: BattleData,
  sides = [0],
  finalFrame?: number,
  observe?: Record<string, any>,
) {
  const state = initialize(replay, data, {});
  const logs: Record<string, any>[] = [0, 1].map(() => ({
    counts: counters(),
    spells: [],
    strings: [],
    links: [],
    origins: new Map(),
    grazed: new Set(),
    blocked: new Set(),
    attack: null,
    string: null,
    link: null,
    pendingSpirit: 0,
    pendingOrbs: 0,
    lastHit: -Infinity,
  }));
  let active = false,
    frame = 0,
    round = -1;
  const incoming = (side: Side) => logs[side];
  const dx = () => Math.abs(state.players[0].positionX - state.players[1].positionX);
  const clearString = (log: Record<string, any>) => {
    if (log.string?.hits >= 3) log.strings.push(log.string);
    log.string = null;
  };
  const closeLink = (log: Record<string, any>) => {
    if (log.link) log.links.push(log.link);
    log.link = null;
  };
  function contact(side: Side, source: Record<string, any>, blocked: any) {
    const log = logs[side];
    if (!source) return;
    if (source.spell) {
      if (blocked) source.spell.blocked = true;
      else source.spell.hit = true;
      source.spell.firstContact ??= frame;
    }
    if (
      log.link?.next === source &&
      log.link.contact === undefined &&
      frame <= log.link.frame + 45
    ) {
      log.link.contact = frame;
      log.link.blocked = blocked;
      log.link.gap = log.link.guardExit !== undefined;
    }
  }
  const tap = {
    dispatch() {},
    action(n: any, p: PlayerState, id: number) {
      if (!active) return;
      const log = logs[p.id],
        foeLog = logs[1 - p.id],
        foe = state.players[1 - p.id];
      observe?.action(p, id, foe, log.attack, frame, round);
      if (guard(p.actionId) && !guard(id)) {
        clearString(foeLog);
        if (foeLog.link) foeLog.link.guardExit ??= frame;
      }
      if (!isAttack(id)) {
        log.attack = null;
        return;
      }
      // Internal reentries into the same spell action keep the original cast.
      if (id === p.actionId && log.attack?.spell) return;
      const start: Record<string, any> = { id, frame };
      if (log.link && !log.link.next && frame <= log.link.frame + 45) log.link.next = start;
      log.attack = start;
      if (SPELLS.has(id) && p.characterId === 5) {
        start.spell = {
          id,
          frame,
          round,
          dx: dx(),
          tech: foe.actionId === 97 || foe.actionId === 98,
          confirm: frame - log.lastHit <= 35 && foe.actionId >= 50 && foe.actionId < 90,
        };
        log.spells.push(start.spell);
      }
    },
    spawn(n: any, object: Record<string, any>, parent: Record<string, any>) {
      const log = logs[object.owner];
      const origin = parent.handle === undefined ? log.attack : log.origins.get(parent.handle);
      if (origin) log.origins.set(object.handle, origin);
      else log.origins.delete(object.handle);
    },
    sequence(n: any, object: Record<string, any>, id: number) {
      // Spell commands repurpose the existing Myon instead of spawning it.
      const log = logs[object.owner];
      if (id === 6 && [602, 605].includes(log.attack?.id))
        log.origins.set(object.handle, log.attack);
      else if (object.sequenceId === 0 && id === myonCommand[(log.lastWrite ?? log.attack)?.id])
        log.origins.set(object.handle, log.lastWrite ?? log.attack);
      else if (id === 0) log.origins.delete(object.handle);
    },
    block(n: any, attacker: Record<string, any>, target: PlayerState) {
      if (!active) return;
      const side = attacker.owner ?? attacker.id;
      if (side === target.id) return;
      const log = logs[side];
      const victim = incoming(target.id);
      const spirit = victim.pendingSpirit,
        orbs = victim.pendingOrbs;
      victim.pendingSpirit = victim.pendingOrbs = 0;
      const source = attacker.handle === undefined ? log.attack : log.origins.get(attacker.handle);
      observe?.block(attacker, target, source, frame, round);
      contact(side, source, true);
      if (
        attacker.handle === undefined &&
        attacker.actionId === 307 &&
        source &&
        log.link?.start !== source
      ) {
        closeLink(log);
        log.link = { round, frame, start: source };
      }
      if (!(guard(target.actionId) || crush(target.actionId))) return;
      if (dx() > CLOSE) {
        clearString(log);
        return;
      }
      const string = (log.string ??= {
        round,
        first: frame,
        last: frame,
        hits: 0,
        spirit: 0,
        orbs: 0,
      });
      string.hits++;
      string.last = frame;
      string.spirit += spirit;
      string.orbs += orbs;
      if (crush(target.actionId)) clearString(log);
    },
  };
  const step = stepper(state, data, {
    event(e) {
      if (!active) return;
      const log = logs[e.side];
      if (observe) {
        const sourceLog = logs[e.kind === 'projectileGrazed' ? 1 - e.side : e.side];
        const source = e.object ? sourceLog.origins.get(e.object.handle) : sourceLog.attack;
        observe.event(e, source, frame, round, state.players, state);
      }
      if (e.kind === 'projectileBlocked' && e.object?.manager === 1 - e.side) {
        log.counts.bulletBlocks++;
        log.blocked.add(e.object.handle);
      }
      if (e.kind === 'projectileGrazed' && e.object?.manager === 1 - e.side) {
        log.counts.bulletGrazes++;
        log.grazed.add(e.object.handle);
      }
      if (e.kind === 'spiritBlocked') log.pendingSpirit += e.amount;
      if (e.kind === 'spiritOrbBlocked') log.pendingOrbs += e.amount;
      if (e.kind === 'spiritSpent' && myonCommand[e.actionId!] && log.attack?.id === e.actionId)
        log.lastWrite = log.attack;
      if (e.kind === 'comboHit' && e.amount > 0) {
        log.lastHit = frame;
        const handle = e.object?.handle;
        const source = handle === undefined ? log.attack : log.origins.get(handle);
        contact(e.side, source, false);
        clearString(logs[1 - e.side]);
      }
    },
  });
  const endRound = () => {
    for (const log of logs) {
      clearString(log);
      closeLink(log);
      log.counts.uniqueGrazes += log.grazed.size;
      log.counts.uniqueBlocks += log.blocked.size;
      log.grazed.clear();
      log.blocked.clear();
      log.origins.clear();
      log.attack = null;
      log.lastWrite = null;
      log.lastHit = -Infinity;
    }
  };
  globalThis.pressureTap = tap;
  try {
    while (
      finalFrame === undefined
        ? state.inputIndex < replay.frameCount && state.matchState !== 5
        : state.frame < finalFrame
    ) {
      assert.ok(state.frame < replay.frameCount + 10000, 'Stalled forensic playback');
      active = state.matchState === fighting;
      frame = state.frame + 1;
      const index = state.inputIndex;
      if (active) {
        if (round !== state.currentRound) {
          endRound();
          round = state.currentRound;
        }
        const far = dx() > 400;
        for (const side of sides) {
          const p = state.players[side],
            q = state.players[1 - side],
            c = logs[side].counts;
          c.fightingFrames++;
          if (!far) continue;
          c.farFrames++;
          if (bulletVisible(state, data, 1 - side)) continue;
          c.farNoBulletFrames++;
          const word = (side === 0 ? replay.player1 : replay.player2).inputWords[index];
          observe?.farInput(side, word, p.positionX < q.positionX ? 4 : 8);
          const back = p.positionX < q.positionX ? 1 : 2;
          if ((word & 3) === back) {
            c.farNoBulletBack++;
            if (!(word & 244)) c.farNoBulletBackOnly++;
          }
        }
      }
      for (const log of logs) {
        log.pendingSpirit = log.pendingOrbs = 0;
        if (log.link && frame > log.link.frame + 45) closeLink(log);
      }
      const before = active &&
        observe?.frame && {
          players: state.players.map((p) => ({
            hp: p.hp,
            characterId: p.characterId,
            actionId: p.actionId,
            sequenceId: p.sequenceId,
            currentFrame: p.currentFrame,
            ...(observe.frameDetails
              ? {
                  spirit: p.spirit,
                  hitstop: p.hitstop,
                  positionX: p.positionX,
                  positionY: p.positionY,
                }
              : {}),
            mem: { 2262: p.mem[2262], 2263: p.mem[2263] },
          })),
        };
      step(replay.player1.inputWords[index] ?? 0, replay.player2.inputWords[index] ?? 0);
      if (before) observe.frame(before, state, state.matchState !== fighting);
    }
  } finally {
    globalThis.pressureTap = null;
  }
  endRound();
  return {
    version: 2,
    frames: state.frame,
    consumedInputs: state.inputIndex,
    score: state.players.map((p) => p.score),
    sides: sides.map((side) => {
      const { counts: c, spells, strings, links } = logs[side];
      for (const event of spells) {
        c.spells++;
        event.outcome = event.hit ? 'hit' : event.blocked ? 'block' : 'whiff';
        if (event.hit) {
          c.spellHits++;
          c.confirmHits += Number(event.confirm);
        } else if (event.blocked) c.spellBlocks++;
        else {
          c.spellWhiffs++;
          c.techWhiffs += Number(event.tech);
          c.farWhiffs += Number(event.dx > 500);
        }
      }
      for (const s of strings) {
        c.strings++;
        c.stringHits += s.hits;
        c.stringSpirit += s.spirit;
        c.stringOrbs += s.orbs;
      }
      for (const link of links) {
        c.j6aGuards++;
        if (!link.next) continue;
        c.followups++;
        const j6c = link.next.id === 415;
        if (link.contact === undefined) {
          if (j6c) c.unconnectedJ6C++;
          continue;
        }
        c[
          j6c ? (link.gap ? 'gappedJ6C' : 'gaplessJ6C') : link.gap ? 'otherGapped' : 'otherGapless'
        ]++;
      }
      return { side, counts: c, spells, strings, links };
    }),
  };
}
