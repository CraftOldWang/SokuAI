import { INPUT_BITS, MATCH_PHASE } from '../../battle/constants/common.ts';
import { observeHits, type LiveHistory } from '../../battle/live/history.ts';
import { projectTick, ProjectionHistory } from '../../battle/live/projection.ts';
import { emptyTick, type WireInput, type WireTick } from '../../battle/live/wire.ts';
import { prepareMoveTiming } from '../../battle/queries/move-timing.ts';
import type { BattleData, Side } from '../../battle/types.ts';
import { createBattleView } from '../../battle/view.ts';
import type { ObservationInput } from '../../features/types.ts';
import { extractBattleFacts } from '../../macro/planner/static/facts.ts';
import { DELAY_BUCKETS } from '../../macro/vocabulary.ts';
import type { FrameView } from '../frame-agent.ts';
import { makeRng } from '../random.ts';
import { decodeMacroModel, type ModelSource } from './loader.ts';
import type { MacroAction } from './macro-controller.ts';
import { NeuralFrameAgent } from './neural-agent.ts';
import { createAgent } from './policy.ts';

/** One adapter per connection. The projected state is a query source for this tick only. */
export class LiveStateAdapter {
  readonly #data: BattleData;
  #prior?: LiveHistory & { tick: WireTick };
  #projection = new ProjectionHistory();

  constructor(data: BattleData) {
    this.#data = data;
  }

  reset() {
    this.#prior = undefined;
  }

  adapt(tick: WireTick) {
    const last = this.#prior?.tick;
    const matchReset =
      !last ||
      last.frame.matchState >= MATCH_PHASE.MATCH_END ||
      (last.seq + 1) >>> 0 !== tick.seq ||
      tick.frame.round < last.frame.round ||
      tick.frame.round > last.frame.round + 1 ||
      last.frame.players.some((p, i) => p.character !== tick.frame.players[i].character);
    const reset = matchReset || last.frame.round !== tick.frame.round;
    if (reset) this.#projection = new ProjectionHistory();
    const data = this.#data;
    const state = projectTick(tick, data, this.#projection);
    const history = observeHits(state, tick, reset ? undefined : this.#prior);
    this.#prior = { tick, ...history };
    return {
      ...createBattleView(state),
      ...history,
      state,
      reset,
      matchReset,
      observationInput: (side: Side, cancelContactAge = 0): ObservationInput => ({
        state,
        side,
        data,
        cancelContactAge,
        hitHistory: history.hitHistory,
        youmuPlannerMode: 'static',
      }),
      plannerFacts: (side: Side) => extractBattleFacts(state, side, data),
    };
  }
}

/** MacroExecutor emits a world-space replay word. The bridge expects signed axes. */
export function bridgeInput(word: number): WireInput {
  const { RIGHT, LEFT, UP, DOWN } = INPUT_BITS;
  return {
    x: Number(!!(word & RIGHT)) - Number(!!(word & LEFT)),
    y: Number(!!(word & DOWN)) - Number(!!(word & UP)),
    buttons: (word >>> 4) & 63,
  };
}

/** Fixed observation for pre-connection warm-up and offline protocol checks. */
export function neutralTick() {
  const tick = emptyTick();
  tick.frame.matchState = MATCH_PHASE.FIGHTING;
  tick.ext2.practiceCounter = 0xffffffff;
  for (const side of [0, 1]) {
    const p = tick.frame.players[side];
    p.character = 5;
    p.x = side ? 780 : 500;
    p.face = side ? -1 : 1;
    p.hp = 10000;
    p.spirit = p.maxSpirit = 1000;
    p.cards.fill(65535);
    tick.ext.players[side].comboRate = 1;
  }
  return tick;
}

interface LivePolicy {
  arch?: string;
  charId?: number;
  macroMode?: string;
  source?: ModelSource;
  v4?: boolean;
  v5?: boolean;
}

/** Reuse the trained model's observation cadence, GRU and executor, always in static mode. */
export class LiveRunner {
  readonly #adapter: LiveStateAdapter;
  readonly #side: Side;
  readonly #reset: () => void;
  readonly #retainRounds: boolean;
  readonly #word: (view: FrameView) => number;
  readonly #seed?: number;
  #draw = Math.random;
  #action?: MacroAction;

  constructor(
    policy: LivePolicy,
    data: BattleData,
    side: Side,
    { temperature = 0, seed }: { temperature?: number; seed?: number } = {},
  ) {
    if (
      !Number.isFinite(temperature) ||
      temperature < 0 ||
      (seed !== undefined && (!Number.isSafeInteger(seed) || seed < 1 || seed > 0xffffffff))
    )
      throw Error('Invalid live temperature or seed');
    this.#seed = seed;
    const rng = () => this.#draw();
    this.#retainRounds = policy.source?.recipe.recurrentSemantics.resetOnRound === false;
    if (
      policy.arch !== 'gru_macro' ||
      policy.charId !== 5 ||
      policy.macroMode === 'generic' ||
      !(policy.source || policy.v4 || policy.v5)
    )
      throw Error('Expected a Youmu GRU recipe or v4/v5 macro policy');
    this.#adapter = new LiveStateAdapter(data);
    this.#side = side;
    if (policy.source) {
      // Pack the weights once, including across round and sequence resets.
      const backend = decodeMacroModel(policy.source);
      if (backend.options.macroMode !== 'youmu') throw Error('Expected a Youmu recipe');
      // Index PAT metadata before the first incoming tick, including for non-CLI callers.
      if (policy.source.recipe.blockIds.includes('move-timing')) prepareMoveTiming(data);
      const agent = new NeuralFrameAgent(backend, {
        youmuPlannerMode: 'static',
        temperature,
        rng,
        onDecision: (_, action) => {
          this.#action = action;
        },
      });
      this.#reset = () => agent.reset({ data, side, charId: 5, seed: 0 });
      this.#word = (view) => agent.step(view);
    } else {
      let agent: ReturnType<typeof createAgent>;
      this.#reset = () => {
        agent = createAgent(policy, {
          data,
          side,
          temp: temperature,
          rng,
          youmuPlannerMode: 'static',
          onMacro: (_side, _state, macroId, delay) => {
            this.#action = { macroId, delayBucket: DELAY_BUCKETS.indexOf(delay) };
          },
        });
      };
      this.#word = (view) => agent.word(view.state);
    }
  }

  reset() {
    this.#adapter.reset();
  }

  /** Pay first-use costs before Hello. No recurrent or executor state survives. */
  warmUp() {
    this.step(neutralTick());
    this.reset();
  }

  #decide(view: FrameView) {
    this.#action = undefined;
    return this.#word(view);
  }

  step(tick: WireTick) {
    const { matchState, players } = tick.frame;
    if (matchState === MATCH_PHASE.FIGHTING && players[this.#side].character !== 5)
      throw Error('Controlled side must be Youmu');
    // Exit frames can carry stale character and object data. Reset on the next valid view.
    if (matchState >= 4 || players[this.#side].character !== 5) {
      this.reset();
      return { view: undefined, reset: false, word: 0, action: undefined, input: bridgeInput(0) };
    }
    const view = this.#adapter.adapt(tick);
    // 复现时从比赛开始重放随机序列，换小局时仍沿用这场的抽样进度。
    if (view.matchReset && this.#seed !== undefined) this.#draw = makeRng(this.#seed);
    // 投影和命中历史始终按回合清空。连续的同场换局由 MacroController 重建执行器。
    const reset = view.matchReset || (!this.#retainRounds && view.reset);
    if (reset) this.#reset();
    const word = this.#decide(view);
    return { view, reset, word, action: this.#action, input: bridgeInput(word) };
  }
}
