/**
 * 【battle/ 仿真防腐层】将可变战局投影成单帧只读视图。
 * 运行时提取双方关键字段，供策略和观察器跨帧比较。
 */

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

/** actionId 标识招式，sequenceId 标识招内动画序列，poseId 和 poseFrame 定位当前姿势及进度。 */
export interface PlayerView {
  readonly side: Side;
  readonly characterId: CharacterId;
  readonly positionX: number;
  readonly positionY: number;
  readonly speedX: number;
  readonly speedY: number;
  readonly direction: Direction;
  readonly airborne: boolean;
  /** 当前招式编号，查动作表时先用它定位序列组。 */
  readonly actionId: number;
  /** 招式内部的动画分支，同一 actionId 可切换多个序列。 */
  readonly sequenceId: number;
  readonly poseId: number;
  /** 当前姿势已经过的帧数，姿势切换后重新计数。 */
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
/** 保留这一帧的阶段、天气和双方状态，仿真继续推进后仍可读取。 */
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
  /** 按固定席位选择玩家，换边时席位顺序保持不变。 */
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

/** 从完整状态摘取双人观测，避免将后续原地修改带入旧视图。 */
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
