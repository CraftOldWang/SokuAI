import type {
  Side,
  BattleData,
  EngineEvent,
  BattleState,
  ReplayMetadata,
  YoumuDifficulty,
} from '../../battle/types.ts';
import { simulateMatch } from '../../env/match.ts';
import { LocalSimulatorRuntime } from '../../battle/runtime.ts';
import { initializeReplay, fingerprint } from '../../battle/engine.ts';
import { isFighting, type HitHistorySnapshot } from '../../battle/queries/index.ts';
import { spiritObserver } from '../analyzers/spirit-economy.ts';
import { matchAudits } from './audits/combat-audit.ts';
import { loadGodDriver } from '../../agents/lua/god-ai.ts';
import { loadYoumuDriver } from '../../agents/lua/youmu-ai.ts';
import { createAgent, makeRng } from '../../agents/neural/policy.ts';
import type { PlannerMode } from '../../agents/neural/macro-controller.ts';

export function playerMetadata(deck: readonly number[], side: Side, id = 5) {
  return { character: { id }, palette: side, deck: [...deck], side, trailingZero: 1, unknown: 1 };
}

interface InputDriver {
  word(state: BattleState, frame: number, history?: HitHistorySnapshot): number;
  errors?: string[];
  event?(event: EngineEvent): void;
}
type PlayerDriver = ReturnType<typeof createAgent>;
export interface SimulationOptions {
  seed: number;
  maxFrames?: number;
  matchFrameLimit?: number;
  mode?: string;
  verify?: boolean;
  ownedPlayback?: boolean;
  combatStats?: boolean;
  audit?: boolean;
  actionRepeat?: number;
  youmuPlannerMode?: PlannerMode;
  opponentPlannerMode?: PlannerMode;
  temp?: number;
  btnTemp?: number;
  delayTemp?: number;
  oppTemp?: number;
  oppBtnTemp?: number;
  scriptId?: string;
  difficulty?: YoumuDifficulty;
  onMacro?: (side: Side, state: BattleState, macroId: number) => void;
  onFrame?: (before: BattleState, after: BattleState) => void;
  onEvent?: (event: EngineEvent, state: BattleState) => void;
  decorateOpponent?: (driver: InputDriver, seed: number) => InputDriver;
  decoratePlayer?: (driver: PlayerDriver, seed: number) => PlayerDriver;
}
function adapt(
  driver: InputDriver,
  evalMusic = false,
): import('../../agents/frame-agent.ts').FrameAgent {
  let frame = 0;
  return {
    id: 'evaluation',
    reset() {
      frame = 0;
    },
    step({ state, hitHistory }) {
      return driver.word(evalMusic ? { ...state, musicId: 0 } : state, frame++, hitHistory);
    },
  };
}
export async function simulate(
  args: SimulationOptions,
  replay: ReplayMetadata,
  data: BattleData,
  policy: Record<string, any>,
  opponentPolicy?: Record<string, any> | null,
) {
  let state = initializeReplay(replay, data, {});
  const hashes = args.verify ? [fingerprint(state, true)] : null;
  const fullMatch = args.mode === 'full-match';
  const economy = Boolean(args.combatStats) && spiritObserver([0]);
  const p2Economy = Boolean(args.combatStats) && spiritObserver([1]);
  const guardContacts = [0, 0];
  const activity = { movementFrames: 0, blocks: 0, shotStarts: 0, meleeStarts: 0, hits: 0 };
  const macroCounts = Array<number>(policy.macroRuntime?.MACRO_COUNT ?? 0).fill(0);
  const audits = args.audit ? matchAudits() : undefined;
  let attackCards = 0;
  let opponentDriver: InputDriver | undefined;
  const options =
    economy || args.onEvent || args.decorateOpponent
      ? {
          stats: {
            event(e: EngineEvent) {
              args.onEvent?.(e, state);
              opponentDriver?.event?.(e);
              if (!economy || !p2Economy) return;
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
  let p1: PlayerDriver, baseOpponent: InputDriver;
  const keepPlayer = fullMatch && !!policy.source;
  const keepOpponent = fullMatch && !!opponentPolicy?.source;
  let playerAgent: ReturnType<typeof adapt>, otherAgent: ReturnType<typeof adapt>;
  const result = await simulateMatch({
    runtime: new LocalSimulatorRuntime(state, data, undefined, options.stats, !args.ownedPlayback),
    data,
    seed: args.seed,
    maxFrames: args.maxFrames,
    matchFrameLimit: args.matchFrameLimit,
    singleRound: !fullMatch,
    postRoundFrames: 180,
    keepAcrossRounds: fullMatch ? [keepPlayer, keepOpponent] : undefined,
    async makeRound(seed) {
      if (!keepPlayer || !playerAgent) {
        const basePlayer = createAgent(policy, {
          side: 0,
          youmuPlannerMode: args.youmuPlannerMode,
          opponentPlannerMode: args.opponentPlannerMode,
          rng: makeRng(seed * 9973),
          actionRepeat:
            args.actionRepeat ?? (policy.arch === 'gru_macro' ? 1 : policy.actionRepeat),
          temp: args.temp,
          btnTemp: args.btnTemp,
          delayTemp: args.delayTemp,
          data,
          onMacro: args.onMacro,
        });
        p1 = args.decoratePlayer?.(basePlayer, seed) ?? basePlayer;
        playerAgent = adapt(p1);
      }
      if (!keepOpponent || !otherAgent) {
        baseOpponent = opponentPolicy
          ? createAgent(opponentPolicy, {
              side: 1,
              youmuPlannerMode: args.youmuPlannerMode,
              opponentPlannerMode: args.opponentPlannerMode,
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

        otherAgent = adapt(p2, !opponentPolicy && useEvalMusic);
      }
      return [playerAgent, otherAgent];
    },
    onRoundEnd() {
      if (economy && p1.macroCounts) {
        p1.macroCounts.forEach((n, i) => {
          macroCounts[i] = (keepPlayer ? 0 : macroCounts[i]) + n;
        });
        attackCards = (keepPlayer ? 0 : attackCards) + p1.attackCardChoices;
      }
      if (baseOpponent.errors?.length) throw new Error(baseOpponent.errors.join('\n'));
    },
    beforeFrame() {
      if (economy && p2Economy) {
        economy.before(state);
        p2Economy.before(state);
      }
    },
    observers: [
      {
        onFrame(frame) {
          const next = frame.after.state;
          if (isFighting(state)) audits?.hub.onFrame(frame);
          if (economy && p2Economy) {
            economy.after(next);
            p2Economy.after(next);
            if (isFighting(state)) {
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
    ...(audits
      ? {
          combatAudit: audits.combat.summary(),
          forensics: audits.forensic.summary(),
          extension: audits.extension.summary(),
        }
      : {}),
    ...(economy && p2Economy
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
