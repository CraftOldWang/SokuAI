import type {
  BattleState,
  CharacterId,
  Direction,
  InputWord,
  MatchState,
  PlayerState,
  Side,
} from '../types/soku.d.ts';
import { SIDE } from './constants/common.ts';

export interface PlayerView {
  readonly side: Side;
  readonly characterId: CharacterId;
  readonly positionX: number;
  readonly positionY: number;
  readonly speedX: number;
  readonly speedY: number;
  readonly direction: Direction;
  readonly airborne: boolean;
  readonly actionId: number;
  readonly sequenceId: number;
  readonly poseId: number;
  readonly poseFrame: number;
  readonly currentFrame: number;
  readonly hp: number;
  readonly maxHp: number;
  readonly spirit: number;
  readonly maxSpirit: number;
  readonly hitstop: number;
  readonly untech: number;
  readonly roundsWon: number;
  readonly previousInput: InputWord;
  readonly canCancel: boolean;
  readonly canHighJumpCancel: boolean;
}

/** Observation of one frame, stable after the simulator advances. */
export interface BattleView {
  readonly frame: number;
  readonly inputIndex: number;
  readonly phaseFrame: number;
  readonly matchState: MatchState;
  readonly currentRound: number;
  readonly stageId: number;
  readonly activeWeather: number;
  readonly displayedWeather: number;
  readonly weatherTimer: number;
  readonly players: readonly [PlayerView, PlayerView];
  getPlayer(side: Side): PlayerView;
}

function playerView(player: PlayerState, side: Side): PlayerView {
  return {
    side,
    characterId: player.characterId,
    positionX: player.positionX,
    positionY: player.positionY,
    speedX: player.speedX,
    speedY: player.speedY,
    direction: player.direction,
    airborne: player.airborne,
    actionId: player.actionId,
    sequenceId: player.sequenceId,
    poseId: player.poseId,
    poseFrame: player.poseFrame,
    currentFrame: player.currentFrame,
    hp: player.hp,
    maxHp: player.maxHp,
    spirit: player.spirit,
    maxSpirit: player.maxSpirit,
    hitstop: player.hitstop,
    untech: player.untech,
    roundsWon: player.score,
    previousInput: player.prevWord,
    canCancel: player.poseCancellable,
    canHighJumpCancel: player.poseHighJumpCancellable,
  };
}

function getPlayer(this: BattleView, side: Side): PlayerView {
  return this.players[side];
}

export function createBattleView(state: BattleState): BattleView {
  return {
    frame: state.frame,
    inputIndex: state.inputIndex,
    phaseFrame: state.phaseFrame,
    matchState: state.matchState,
    currentRound: state.currentRound,
    stageId: state.stageId,
    activeWeather: state.weather.active,
    displayedWeather: state.weather.displayed,
    weatherTimer: state.weather.timer,
    players: [playerView(state.players[SIDE.P1], SIDE.P1), playerView(state.players[SIDE.P2], SIDE.P2)],
    getPlayer,
  };
}
