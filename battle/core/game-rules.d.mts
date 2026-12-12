import type {
  ActionSequence, ActionSequenceGroup, BattleData, BattleObject, BattleState, BattleStats,
  Box, CharacterId, CharacterMoveData, DataOrigin, InputWord, KeyInput, MatchState,
  MoveFrame, ObjectManager, PlayerState, Pose, ReplayMetadata, Side, UnresolvedAction,
} from '../../types/soku.d.ts';
import type { AdvanceOptions } from './advance-frame.mjs';
export type { BattleData, BattleState, CharacterId } from '../../types/soku.d.ts';

type Actor = PlayerState | BattleObject;
type MemoryOwner = Pick<Actor, 'mem'>;
export type InputFreeze = 'none' | 'buttons' | 'all';

export interface CharacterProgram {
  update(context: BattleContext, player: PlayerState): void;
  updatePhysics?(context: BattleContext, player: PlayerState): void;
}

export interface BattleContext {
  state: BattleState;
  data: BattleData;
  programs: ReadonlyMap<CharacterId, CharacterProgram>;
  strict: boolean;
  diagnostics?: unknown;
  practice?: AdvanceOptions['practice'];
  presentation?: object;
}

interface FramePhase {
  handler: MatchState;
  frameCount: number;
  takesWord: boolean;
  freeze: InputFreeze;
  runsCharacters: boolean;
  runsCombat: boolean;
  decidesRound: boolean;
}

interface InitialMatchOptions {
  character1: CharacterId;
  character2: CharacterId;
  seed: number;
  stageId: number;
  musicId?: number;
  decks?: readonly [readonly number[], readonly number[]];
  simultaneousButtonsOff?: readonly [number, number];
  difficulty?: number;
  leftoverWeather?: number;
}

interface CollisionFrame {
  frame: MoveFrame;
  sequence: ActionSequence;
}

interface CollisionState {
  rect: [number, number, number, number];
  hp: [number, number];
  card: [number, number];
  snaps: Map<Actor, CollisionFrame | null>;
  attackers: [Actor[], Actor[]];
  hurtables: [Actor[], Actor[]];
  bodies: [Actor[], Actor[]];
}

interface CharacterEntry {
  id: CharacterId;
  key: string;
  name: string;
}

export class a extends Error {
  constructor(code: string, message: string, detail?: { offset?: number; frame?: number; word?: number });
  code: string;
  offset?: number;
  frame?: number;
  word?: number;
}
export class b extends Error {
  constructor(code: string, message: string, detail?: { offset?: number });
  code: string;
  offset?: number;
}
export class n extends Error {
  constructor(key: string, message: string);
  key: string;
}
export const d: {
  UP: 1; DOWN: 2; LEFT: 4; RIGHT: 8; A: 16; B: 32; C: 64; D: 128;
  CHANGE_CARD: 256; USE_CARD: 512;
};
export function e(word: InputWord): InputWord;
export function f(word: InputWord): number;
export function g(word: InputWord): {
  raw: InputWord; up: boolean; down: boolean; left: boolean; right: boolean;
  a: boolean; b: boolean; c: boolean; d: boolean; changeCard: boolean;
  useCard: boolean; numpad: number; idle: boolean;
};
export const h: Record<string, number>;
export function i(actionId: number): string | null;
export function j(origin: DataOrigin): boolean;
export function k(origin: DataOrigin): boolean;
export function l(action: CharacterMoveData, actionId: number): ActionSequenceGroup;
export function m(player: PlayerState, data: BattleData):
  { kind: 'ok'; origin: 'sourced' | 'placeholder'; sequence: ActionSequence; pose: Pose } | UnresolvedAction;
export function o(data: BattleData, field: string): boolean;
export function p(left: number, right: number): number;
export function q(left: number, right: number): number;
export function r(left: number, right: number): number;
export function s(left: number, right: number): number;
export function t(value: number): number;
export function u(value: number): number;
export function v(actor: MemoryOwner, offset: number): number;
export function w(actor: MemoryOwner, offset: number): number;
export function x(actor: MemoryOwner, offset: number): number;
/** 以小端序读取有符号 16 位角色字段。 */
export function y(actor: MemoryOwner, offset: number): number;
/** 以小端序读取有符号 32 位角色字段。 */
export function z(actor: MemoryOwner, offset: number): number;
export function A(actor: MemoryOwner, offset: number): number;
export function B(actor: MemoryOwner, offset: number): number;
export function C(actor: MemoryOwner, offset: number, value: number): void;
export function D(actor: MemoryOwner, offset: number, value: number): void;
export function E(actor: MemoryOwner, offset: number, value: number): void;
export function F(actor: MemoryOwner, offset: number, value: number): void;
export function G(actor: MemoryOwner, offset: number, value: number): void;

export const c: 1023;
export const H: 264;
export const I: 268;
export const J: 272;
export const K: 276;
export const L: 280;
export const M: 284;
export const N: 288;
export const O: 292;
export const P: 296;
export const Q: 300;
export const R: 308;
export const S: 849;
export const T: 1176;
/** 灵力恢复延迟，mem 中的有符号 16 位偏移。 */
export const U: 1186;
export const V: 1188;
/** 时停计数，mem 中的有符号 16 位偏移。 */
export const W: 1192;
export const X: 1222;
export const Y: 1232;
/** 打击无敌剩余帧偏移。 */
export const Z: 1308;
/** 弹体无敌剩余帧偏移。 */
export const _: 1312;
/** 擦弹剩余帧偏移。 */
export const $: 1314;
export const aa: 1318;
/** 角色天气 ID，mem 中的有符号 32 位偏移。 */
export const ba: 1324;
/** 卡槽蓄积值，mem 中的有符号 16 位偏移。 */
export const ca: 1508;
export const da: 1510;
export const ea: 1700;
export const fa: 1732;
export const ka: 18;
export const ta: 1511;
export const wa: 20;
export const xa: 4;
export const Aa: 1;
export const Ea: 255;
/** 对局开场演出阶段值。 */
export const Ga: 0;
/** 对局进行中的阶段值。 */
export const Ha: 2;
export const Ia: 3;
export const Ja: 5;
export const Oa: 24;
export const Ra: -1;
export const Sa: 6;
export const Ta: 11;
export const Ua: 0;
export const Va: 1;
export const Wa: 2;
export const Xa: 3;
export const Ya: 10;
export const wb: 2;
export const xb: 61;
export const yb: 180;
export const zb: 360;
export const qq: 459;

export function ga(rng: BattleState['rng']): BattleState['rng'];
export function ha(rng: BattleState['rng']): number;
export function ia(rng: BattleState['rng'], bound: number): number;
export function ja(value: number): number;
export function la(weatherId: number): string;
export const ma: {
  NONE: 0; HIT: 1; BLOCKED: 2; UNNAMED_3: 3; BULLET_COLLIDE_HIGH_DENSITY: 4;
  UNNAMED_5: 5; GRAZED: 6; ARMORED: 7; BULLET_COLLIDE_SAME_DENSITY: 8;
};
export function na(value: number): number;
export function oa(value: number): number;
export function pa(value: number): number;
export function qa(value: number): number;
export function ra(state: BattleState): void;
/** 切换角色或派生物的动作，并重建动作计数。 */
export function sa(context: BattleContext, actor: Actor, actionId: number): void;
/** 牌组非空且手牌有空位时抽一张。 */
export function ua(context: BattleContext, player: PlayerState): boolean;
export function va(context: BattleContext, player: PlayerState): void;
export function ya(deck: readonly number[]): boolean;
export function za(deck: number[], rng: BattleState['rng'], enabled: boolean):
  { queue: number[]; drawsConsumed: number; clearedAsIllegal: boolean };
export function Ba(stageId: number): number;
export function Ca(
  context: Pick<BattleContext, 'state'> & Partial<Pick<BattleContext, 'strict' | 'diagnostics'>>,
  player: PlayerState,
): number;
export function Fa(runtime: unknown): Promise<void>;
export function Ka(): KeyInput;
export function La(options: InitialMatchOptions, data: BattleData, contextOptions?: AdvanceOptions): BattleState;
/** 按录像头的角色、种子和牌组初始化对局，当前处于开场阶段。 */
export function Ma(replay: ReplayMetadata, data: BattleData, contextOptions?: AdvanceOptions, leftoverWeather?: number): BattleState;
/** 深复制状态，包括角色内存和输入历史。 */
export function Na<T extends BattleState>(state: T): T;
/** 计算当前战斗状态的确定性校验字符串。 */
export function Pa(state: BattleState, includePresentation?: boolean): string;
export function Qa(player: PlayerState): void;

interface PracticeSettings {
  strictTrialJudging: boolean;
  weather: number;
  spirit: number;
  playerSpirit: number;
  state: number;
  position: number;
  guard: string;
  counter: boolean;
  airTech: string;
  airTechDelay: number;
  wakeup: string;
  infiniteSpirit: boolean;
  infiniteCards: boolean;
  infiniteAirDash: boolean;
  spiritRegen: string;
  inputDelay: number;
  inputRollback: number;
  opponentInputDelay: number;
  maxRollback: number;
  side: Side;
  sanaeOmikuji: number;
}
interface PracticeState {
  settings: PracticeSettings;
  dummy: Side;
  hpLevel: number;
  autoguardNow: number;
  dummyDevice: boolean;
  rng: number;
  engaged: boolean;
  roll: object | null;
  techWait: number | null;
  techChoice: number | null;
  wakeChoice: number | null;
}
export const Za: Readonly<PracticeSettings>;
export function _a(settings?: Partial<PracticeSettings>, seed?: number): PracticeState;
export function $a<T extends PracticeState>(practice: T): T;
export function ab(settings: Partial<PracticeSettings>, defaults?: Readonly<PracticeSettings>): PracticeSettings;
export function bb(practice: { rng: number }, bound: number): number;
export function cb(actionId: number): boolean;
export function db(actionId: number): boolean;
export function eb(actionId: number): boolean;
export function fb(actionId: number): boolean;
export function gb(actor: Pick<Actor, 'actionId'>): boolean;
export function hb(actor: Pick<Actor, 'actionId'>): boolean;
export function ib(previous: Pick<Actor, 'actionId' | 'sequenceId' | 'currentFrame'>,
  next: Pick<Actor, 'actionId' | 'sequenceId' | 'currentFrame'>): boolean;
export function jb(before: BattleState, after: BattleState, settings: PracticeSettings): void;
export function kb(id: CharacterId): 4 | 5;
export function lb(player: PlayerState): number[];
export function mb(player: PlayerState, index: number, level: number): void;
export function nb(player: PlayerState): void;
export const ob: CharacterEntry[];
export const pb: Readonly<Record<string, CharacterId>>;
export function qb(alias: string): CharacterId | undefined;
export const rb: CharacterId[];
export function sb(id: CharacterId): CharacterEntry | null;
export function tb(id: CharacterId): string | null;
/** 查找角色资源目录名，未知角色返回 null。 */
export function ub(id: CharacterId): string | null;
export function vb(id: CharacterId): string;
export function Ab(state: BattleState): boolean;
export function Bb(state: BattleState): boolean;
export function Cb(data: BattleData): number;

export function eK(state: BattleState, data: BattleData, options?: AdvanceOptions): BattleContext;
export { eK as Eb, Na as KW, _K as Da, C as writeByte, v as readCollisionFlag };
export { advanceFrame as Db } from './advance-frame.mjs';
export function PK(state: BattleState, stats?: BattleStats, clear?: boolean): void;
export function UK<T extends object | undefined>(state: BattleState, presentation?: T, clear?: boolean): T | undefined;
export function rK(state: BattleState): FramePhase;
export function OI(context: BattleContext, player: PlayerState): boolean;
export function UCi(context: BattleContext, player: PlayerState, freeze: InputFreeze): void;
export function applyForecastInput(player: PlayerState, word: InputWord, freeze: InputFreeze, data: BattleData, context: BattleContext): void;
export const GCi: typeof applyForecastInput;
export function aK(word: InputWord, freeze: InputFreeze): InputWord;
export function yV(state: BattleState): void;
export function EV(state: BattleState, practice: NonNullable<AdvanceOptions['practice']>): void;
export function cW(state: BattleState, data: BattleData, alternate?: boolean): void;
export function kW(background: BattleState['spellBackground'], players: BattleState['players']): void;
export function TCi(context: BattleContext): void;
export function ZK(state: BattleState, handler: MatchState, frameCount: number): void;
export function qW(state: BattleState): void;
export function RCi(state: BattleState): void;
export function NCi(state: BattleState, data: BattleData): void;
export function LCi(players: BattleState['players'], previous: readonly Pick<PlayerState, 'mem'>[]): void;
export function gF(context: BattleContext, player: PlayerState): void;
export function GV(context: BattleContext, player: PlayerState): void;
export function hA(context: BattleContext, side: Side): void;
export function wCi(state: BattleState): boolean;
export function sZ(context: BattleContext): void;
export function SJ(context: BattleContext, player: PlayerState): void;
export function IJ(context: BattleContext, player: PlayerState): void;
export function xJ(context: BattleContext, player: PlayerState): void;
export function sF(context: BattleContext, collisions: CollisionState, actor: Actor): void;
export function Up(value: number): number;
/** 按管理器顺序读取全部活跃派生物。 */
export function _K(manager: ObjectManager): BattleObject[];
export function zm(player: PlayerState): Side;
/** 取得用于碰撞判定的资源帧及动作序列。 */
export function Ip(context: Pick<BattleContext, 'state' | 'data'>, actor: Actor): CollisionFrame | null;
export function $Z(frame: MoveFrame): Box[];
export function iS(animation: CollisionFrame | null): number;
export function Hm(value: number): number;
export function eB(actor: Actor): number;
export function TBi(context: BattleContext, collisions: CollisionState): void;
export function ABi(context: BattleContext, collisions: CollisionState): void;
export function AZ(context: BattleContext, collisions: CollisionState, attacker: Actor, defender: Actor): void;
export function Km(animation: CollisionFrame | null): number;
export function f0(value: number): number;
export function wI(context: BattleContext, player: PlayerState, amount: number): void;
export function wr(value: number): number;
