import type { BattleState, Side, PlayerState } from '../../../battle/types.ts';
import { guard, crush } from '../benchmarks/pressure-engine.ts';
const { cloneWindows, cloneSpell } = await import('../../analyzers/combat-audit.ts');
const { hasCoverShot } = await import('../../../macro/mechanics/myon.ts');

const isAttack = (id: number) => id >= 300 && id < 690;
const isKnockedDown = (id: number) => id >= 90 && id <= 99;
const isTech = (id: number) => [180, 181, 197, 198, 199].includes(id);

export function forensicExtension({ includeFollowups = false } = {}) {
  const crushingSpells = new WeakSet();
  const spellChip = new WeakMap();
  let order = 0;
  type Entry = Record<string, any>;
  type History = Record<string, any> & {
    crushes: Entry[];
    starts: Entry[];
    blocks: Entry[];
    hits: Entry[];
    grazes: Entry[];
    reboundStarts: Entry[];
    counterHits: Entry[];
    guardExits: Entry[];
    crushExits: Entry[];
  };
  const sides: History[] = ([0, 1] as const).map((side) => {
    const clones: Record<number, Record<string, number>> = Object.fromEntries(
      [602, 605].map((id) => [id, { casts: 0, activeFrames: 0, damage: 0, guardCrushes: 0 }]),
    );
    return {
      round: -1,
      starts: [] as Record<string, any>[],
      blocks: [],
      hits: [],
      grazes: [],
      counterHits: [],
      guardExits: [],
      crushExits: [],
      reboundStarts: [],
      crushes: [],
      current: null,
      attackCounts: {},
      farBack: 0,
      clones,
      charged3A: { total: 0, covered: 0, uncovered: 0 },
      cloneFrame: cloneWindows(
        side,
        (id, key, amount) => (clones[id][key[0].toLowerCase() + key.slice(1)] += amount),
      ),
    };
  });
  function reset(side: Record<string, any>, round: number) {
    if (side.round === round) return;
    side.round = round;
    side.current = null;
    side.pendingWrong = null;
    side.pendingCrush = null;
    side.lastMeleeBlock = null;
  }
  return {
    frame(before: BattleState, after: BattleState, roundEnd: boolean) {
      for (const [side, s] of sides.entries()) {
        s.cloneFrame(before, after, roundEnd, s.cloneCrush);
        s.cloneCrush = false;
        const old = before.players[side],
          p = after.players[side];
        if (
          p.characterId === 5 &&
          p.actionId === 304 &&
          p.sequenceId === 1 &&
          (old.actionId !== 304 || old.sequenceId !== 1)
        ) {
          s.charged3A.total++;
          s.charged3A[hasCoverShot(after, side as Side) ? 'covered' : 'uncovered']++;
        }
      }
    },
    farInput(side: Side, word: number, back: any) {
      if ((word & 12) === back) sides[side].farBack++;
    },
    action(p: PlayerState, id: number, foe: PlayerState, old: any, frame: number, round: number) {
      const s = sides[p.id],
        q = sides[foe.id];
      reset(s, round);
      if (guard(p.actionId) && !guard(id)) s.guardExits.push({ round, frame, id, order: ++order });
      if (crush(p.actionId) && !crush(id)) s.crushExits.push({ round, frame });
      if (p.characterId === 6 && id === 564 && p.actionId !== 564 && s.current?.id === 560) {
        s.reboundStarts.push({ round, frame, start: s.current });
      }
      if (id === p.actionId && old?.spell) return;
      if (s.current) s.current.end = frame;
      if (!isAttack(id)) {
        s.current = null;
        return;
      }
      const start: Record<string, any> = {
        id,
        from: p.actionId,
        frame,
        round,
        foeAction: foe.actionId,
      };
      if (p.characterId === 5 && (id === 511 || id === 510)) {
        const block = q.round === round ? s.current?.lastBlock : null;
        start.cancel = Boolean(s.current);
        start.wrongCancel =
          [302, 303, 304].includes(p.actionId) && block?.wrong && guard(foe.actionId);
        const prior = s.lastMeleeBlock;
        if (prior && frame - prior.frame <= 45)
          start.priorBlock = { frame: prior.frame, order: prior.order };
      }
      s.starts.push(start);
      s.attackCounts[id] = (s.attackCounts[id] ?? 0) + 1;
      s.current = start;
    },
    block(
      attacker: Record<string, any>,
      target: PlayerState,
      origin: Record<string, any>,
      frame: number,
      round: number,
    ) {
      const s = sides[attacker.owner ?? attacker.id],
        q = sides[target.id];
      reset(s, round);
      reset(q, round);
      const id = origin?.id ?? attacker.actionId;
      const start = origin?.frame ?? (s.current?.id === id ? s.current.frame : null);
      const wrong = q.pendingWrong === frame;
      q.pendingWrong = null;
      const didCrush = q.pendingCrush === frame && crush(target.actionId);
      q.pendingCrush = null;
      const event = {
        id,
        start,
        frame,
        round,
        order: ++order,
        wrong,
        guard: target.actionId,
        body: attacker.handle === undefined,
        air: attacker.positionY > 0,
      };
      s.blocks.push(event);
      if (s.current?.frame === start && s.current?.id === id) s.current.lastBlock = event;
      if (event.body && id >= 300 && id < 400 && guard(target.actionId)) s.lastMeleeBlock = event;
      if (origin?.spell && didCrush) crushingSpells.add(origin.spell);
      if (didCrush) s.crushes.push(event);
    },
    event(
      e: Record<string, any>,
      origin: Record<string, any>,
      frame: number,
      round: number,
      players: Record<string, any>,
    ) {
      const s = sides[e.side],
        q = sides[1 - e.side];
      reset(s, round);
      if (e.kind === 'wrongblock') s.pendingWrong = frame;
      if (e.kind === 'guardCrush') {
        s.pendingCrush = frame;
        q.cloneCrush = true;
      }
      if (e.kind === 'chip' && e.amount > 0 && origin?.spell)
        spellChip.set(origin.spell, (spellChip.get(origin.spell) ?? 0) + e.amount);
      if (e.kind === 'comboHit' && e.amount > 0) {
        s.hits.push({
          round,
          frame,
          order: ++order,
          id: origin?.id ?? e.actionId,
          start: origin?.frame ?? null,
          amount: e.amount,
          hits: e.hits,
          comboCount: players[e.side].comboCount,
          victimAction: players[1 - e.side].actionId,
        });
      }
      if (e.kind === 'counterHit')
        s.counterHits.push({
          round,
          frame,
          id: origin?.id ?? e.actionId,
          start: origin?.frame ?? null,
        });
      if (e.kind === 'projectileGrazed' && e.object?.manager === 1 - e.side)
        q.grazes.push({ round, frame, id: origin?.id ?? e.actionId, start: origin?.frame ?? null });
    },
    collect(observed: Record<string, any>[], characters: Record<string, any>) {
      return observed.map(({ side, spells, strings }) => {
        const s = sides[side],
          q = sides[1 - side];
        const window = (
          events: Record<string, any>[],
          row: Record<string, any>,
          start: any,
          end: any,
        ) => events.filter((e) => e.round === row.round && e.frame >= start && e.frame <= end);
        const source = (event: Record<string, any>, start: Record<string, any>) =>
          event.round === start.round && event.id === start.id && event.start === start.frame;
        const crushes = s.crushes.map((row) => {
          // Follow the actual crush stun, then the engine combo counter.
          const exit = window(q.crushExits, row, row.frame + 1, Infinity)[0];
          const first = window(s.hits, row, row.frame + 1, exit?.frame ?? row.frame + 45)[0];
          const nextCrush = window(s.crushes, row, row.frame + 1, Infinity)[0]?.frame ?? Infinity;
          let damage = 0,
            comboCount = first?.comboCount;
          const followups: Record<string, any>[] = [];
          if (first && first.frame < nextCrush) {
            damage = first.amount;
            for (const hit of s.hits.slice(s.hits.indexOf(first) + 1)) {
              if (
                hit.round !== row.round ||
                hit.frame >= nextCrush ||
                hit.comboCount !== comboCount + hit.hits
              )
                break;
              damage += hit.amount;
              comboCount = hit.comboCount;
              followups.push(hit);
            }
          }
          return {
            ...row,
            first,
            damage,
            ...(includeFollowups ? { followups } : {}),
            route:
              first?.id === 412
                ? 'direct_2c'
                : first?.id === 308 && followups.some((hit) => hit.id === 412)
                  ? 'j2a_2c'
                  : null,
          };
        });
        const specials = s.starts
          .filter((x) => [510, 511, 521].includes(x.id))
          .map((row) => {
            const block = s.blocks.find((e) => source(e, row));
            const firstContact = [...s.blocks, ...s.hits]
              .filter((e) => source(e, row))
              .sort((a, b) => a.order - b.order)[0];
            const cutoff = firstContact?.frame ?? row.frame + 40;
            const gapped = Boolean(
              row.priorBlock &&
              window(q.guardExits, row, row.priorBlock.frame, cutoff).some(
                (exit) =>
                  exit.order > row.priorBlock.order &&
                  (!firstContact || exit.order < firstContact.order) &&
                  !(
                    exit.frame === firstContact?.frame &&
                    crush(firstContact.guard) &&
                    exit.id === firstContact.guard
                  ),
              ),
            );
            const gapless = Boolean(row.priorBlock && firstContact && !gapped);
            return {
              ...row,
              gapless,
              gapped,
              blocked: Boolean(block),
              punished: window(q.hits, row, row.frame, row.frame + 40)[0]?.frame ?? null,
              grazed:
                s.grazes.find((e) => e.frame <= row.frame + 40 && source(e, row))?.frame ?? null,
              blockedPunish: block
                ? (window(
                    q.hits,
                    row,
                    block.frame + 1,
                    Math.min(block.frame + 45, (row.end ?? Infinity) - 1),
                  )[0]?.frame ?? null)
                : null,
            };
          });
        const remilia =
          characters[1 - side] === 6
            ? q.starts
                .filter((x) => x.id === 560)
                .map((row) => {
                  const blocks = q.blocks.filter((e) => source(e, row));
                  const blockFrame = blocks.find((e) => guard(e.guard))?.frame ?? null;
                  const clean = blockFrame !== null;
                  const rebound = q.reboundStarts.find((e) => e.start === row)?.frame ?? null;
                  const punish =
                    clean && rebound !== null
                      ? window(s.hits, row, rebound, rebound + 45).find(
                          (e) => e.victimAction === 564,
                        )
                      : null;
                  return {
                    frame: row.frame,
                    round: row.round,
                    clean,
                    blockFrame,
                    blocks: blocks.length,
                    rebound,
                    punish: punish ?? null,
                    punishFromBlock: punish && punish.frame <= blockFrame + 45 ? punish : null,
                    counterHits: q.counterHits.filter((e) => source(e, row)).length,
                  };
                })
            : [];
        const spellDetails = spells
          .filter((spell: Record<string, any>) => !cloneSpell(spell.id, characters[side]))
          .map((spell: Record<string, any>) => {
            const start = s.starts.find(
              (a) => a.round === spell.round && a.frame === spell.frame && a.id === spell.id,
            );
            return {
              ...spell,
              crushed: crushingSpells.has(spell),
              chip: spellChip.get(spell) ?? 0,
              knockdown: isKnockedDown(start?.foeAction),
              airOrRecoveryTech: isTech(start?.foeAction),
              after3A: [304, 307].includes(start?.from) && [603, 604].includes(spell.id),
            };
          });
        const aerial = strings.filter((row: Record<string, any>) =>
          window(s.blocks, row, row.first, row.last).some((e) => e.air && e.body),
        );
        const airborneGuard = strings.filter((row: Record<string, any>) =>
          window(s.blocks, row, row.first, row.last).some(
            (e) => (e.guard === 158 || e.guard === 145) && e.body,
          ),
        );
        return {
          crushes,
          specials,
          remilia,
          spells: spellDetails,
          clones: s.clones,
          charged3A: s.charged3A,
          airStrings: aerial.length,
          airborneGuardStrings: airborneGuard.length,
          attackCounts: s.attackCounts,
          farBack: s.farBack,
        };
      });
    },
  };
}

import type { BattleObserver, ObserverFrame } from '../../analyzers/observer.ts';
import type { BattleEvent } from '../../../battle/events.ts';
import { isFighting } from '../../../battle/queries/index.ts';

/** Adapt the replay hooks to immutable live frames. */
export class ForensicExtension implements BattleObserver<
  ReturnType<ReturnType<typeof forensicExtension>['collect']>
> {
  private hooks = forensicExtension();
  private characters: number[] = [];
  reset() {
    this.hooks = forensicExtension();
    this.characters = [];
  }
  observe(events: readonly BattleEvent[], frame?: ObserverFrame) {
    if (!frame) return;
    const before = frame.before.state,
      after = frame.after.state;
    if (!isFighting(before)) return;
    this.characters = before.players.map((p) => p.characterId);
    const f = after.frame,
      r = before.currentRound;
    for (const event of events) {
      if (event.kind === 'action_changed') {
        this.hooks.action(
          before.players[event.side],
          event.nextActionId,
          before.players[1 - event.side],
          undefined,
          f,
          r,
        );
      } else if (event.kind === 'guard_occurred') {
        const d = event.defender;
        if (event.isWrongBlock)
          this.hooks.event({ kind: 'wrongblock', side: d }, {}, f, r, after.players);
        this.hooks.block(before.players[1 - d], after.players[d], {}, f, r);
      } else if (event.kind === 'hit_landed') {
        const side = event.attacker;
        const actionId = before.players[side].actionId;
        this.hooks.event(
          { kind: 'comboHit', side, amount: event.damage, hits: 1, actionId },
          {},
          f,
          r,
          after.players,
        );
        if (event.isCounter)
          this.hooks.event({ kind: 'counterHit', side, actionId }, {}, f, r, after.players);
      } else if (event.kind === 'guard_crushed') {
        this.hooks.event({ kind: 'guardCrush', side: event.defender }, {}, f, r, after.players);
      }
    }
    this.hooks.frame(before, after, !isFighting(after));
  }
  summary() {
    return structuredClone(
      this.hooks.collect(
        this.characters.map((_, side) => ({ side, spells: [], strings: [] })),
        this.characters,
      ),
    );
  }
}
