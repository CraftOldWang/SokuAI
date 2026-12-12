import { simulateMatch } from '../env/match.ts';
import { LocalSimulatorRuntime } from '../battle/runtime.ts';
import { initializeReplay, fingerprint } from '../battle/engine.ts';
import { isFighting } from '../battle/queries/index.ts';
import { spiritObserver } from './spirit-economy.mjs';
import { auditStep, newAudit } from '../analysis/combat-audit.mjs';
import { loadGodDriver } from '../battle/god-ai.mjs';
import { loadYoumuDriver } from '../battle/youmu-ai.mjs';
import { createAgent, makeRng } from './policy-runtime.mjs';

export function playerMetadata(deck, side, id = 5) {
  return { character: { id }, palette: side, deck, side, trailingZero: 1, unknown: 1 };
}

function adapt(driver, evalMusic = false) {
  let frame = 0;
  return {
    id: 'legacy',
    reset() {
      frame = 0;
    },
    step({ state }) {
      return driver.word(evalMusic ? { ...state, musicId: 0 } : state, frame++);
    },
  };
}
export async function simulate(args, replay, data, policy, opponentPolicy) {
  let state = initializeReplay(replay, data, {});
  const hashes = args.verify ? [fingerprint(state, true)] : null;
  const fullMatch = args.mode === 'full-match';
  const economy = args.combatStats && spiritObserver([0]);
  const p2Economy = args.combatStats && spiritObserver([1]);
  const guardContacts = [0, 0];
  const activity = { movementFrames: 0, blocks: 0, shotStarts: 0, meleeStarts: 0, hits: 0 };
  const macroCounts = Array(policy.macroRuntime?.MACRO_COUNT ?? 0).fill(0);
  const combatAudit = args.audit && newAudit();
  let attackCards = 0;
  let opponentDriver;
  const options =
    economy || args.onEvent || args.decorateOpponent
      ? {
          stats: {
            event(e) {
              args.onEvent?.(e, state);
              opponentDriver?.event?.(e);
              if (!economy) return;
              economy.event(e);
              p2Economy.event(e);
              if (e.kind === 'blockedContact') guardContacts[e.side]++;
              if (e.side === 1 && e.kind === 'blockedContact') activity.blocks++;
              if (e.side === 1 && e.kind === 'hit') activity.hits++;
            },
          },
        }
      : {};
  if (args.ownedPlayback && args.onFrame)
    throw Error('Owned playback requires exclusive state access');

  const useEvalMusic = !fullMatch && !replay.player1.deck.length && !replay.player2.deck.length;
  let p1, baseOpponent;
  const result = await simulateMatch({
    runtime: new LocalSimulatorRuntime(state, data, undefined, options.stats, !args.ownedPlayback),
    data,
    seed: args.seed,
    maxFrames: args.maxFrames,
    matchFrameLimit: args.matchFrameLimit,
    singleRound: !fullMatch,
    postRoundFrames: 180,
    async makeRound(seed) {
      const basePlayer = createAgent(policy, {
        side: 0,
        rng: makeRng(seed * 9973),
        actionRepeat: args.actionRepeat ?? (policy.arch === 'gru_macro' ? 1 : policy.actionRepeat),
        temp: args.temp,
        btnTemp: args.btnTemp,
        delayTemp: args.delayTemp,
        data,
        onMacro: args.onMacro,
      });
      p1 = args.decoratePlayer?.(basePlayer, seed) ?? basePlayer;
      baseOpponent = opponentPolicy
        ? createAgent(opponentPolicy, {
            side: 1,
            rng: makeRng(seed * 1315423911),
            temp: args.oppTemp,
            btnTemp: args.oppBtnTemp,
            data,
            onMacro: args.onMacro,
          })
        : args.scriptId
          ? await loadGodDriver(data, args.scriptId, { seed, side: 1 })
          : await loadYoumuDriver(data, { seed, difficulty: args.difficulty, side: 1 });
      opponentDriver = args.decorateOpponent?.(baseOpponent, seed);
      const p2 = opponentDriver ?? baseOpponent;

      return [adapt(p1), adapt(p2, !opponentPolicy && useEvalMusic)];
    },
    onRoundEnd() {
      if (economy && p1.macroCounts) {
        p1.macroCounts.forEach((n, i) => {
          macroCounts[i] += n;
        });
        attackCards += p1.attackCardChoices;
      }
      if (baseOpponent.errors?.length) throw new Error(baseOpponent.errors.join('\n'));
    },
    beforeFrame() {
      if (economy) {
        economy.before(state);
        p2Economy.before(state);
      }
    },
    observers: [
      {
        onFrame({ after: { state: next } }) {
          if (economy) {
            economy.after(next);
            p2Economy.after(next);
            if (isFighting(state)) {
              if (combatAudit) auditStep(combatAudit, state.players[0], next.players[0]);
              const prev = state.players[1],
                p2 = next.players[1],
                id = p2.actionId;
              if (
                (id < 50 || (id >= 200 && id <= 215)) &&
                (prev.positionX !== p2.positionX || prev.positionY !== p2.positionY)
              )
                activity.movementFrames++;
              if (prev.actionId !== id && id >= 400 && id < 500) activity.shotStarts++;
              if (prev.actionId !== id && id >= 300 && id < 400) activity.meleeStarts++;
            }
          }

          args.onFrame?.(state, next);
          state = next;
          if (hashes) hashes.push(fingerprint(state, true));
        },
      },
    ],
  });
  return {
    ...result,
    hashes,
    ...(combatAudit ? { combatAudit } : {}),
    ...(economy
      ? {
          activity,
          macroCounts,
          attackCards,
          guardContacts,
          p2Spirit: p2Economy.counts,
          ...economy.counts,
        }
      : {}),
  };
}
