/**
 * 非想天则模拟器、录像和策略运行时的类型。
 * 在 JavaScript 中可写 `@type {import('../types/soku.d.ts').BattleState}`。
 * 读取跨模块 API 时，相邻的 .d.mts 会为 .mjs 导入提供类型。
 */

/** 引擎角色编号 0–19。例如 0 为灵梦，5 为妖梦。使用 number 便于接收录像字节和命令行参数。 */
export type CharacterId = number;
/** P1 为 0，P2 为 1。 */
export type Side = 0 | 1;
/** 1 朝世界右方，-1 朝世界左方。 */
export type Direction = -1 | 1;
/**
 * 无符号 16 位输入字，0 表示松开所有按键。位 0–3 依次为上、下、左、右（世界方向）。
 * 位 4–7 为 A、B、C、D，位 8 为 AB（换牌），位 9 为 BC（用牌）。
 * 位 10–15 不由当前特征编码器使用。录像以小端序存储。
 */
export type InputWord = number;
/** 0 开场演出，1 开战前，2 战斗中，3 回合结束演出，5 对局结束演出。 */
export type MatchState = 0 | 1 | 2 | 3 | 5;

export interface Point {
  x: number;
  y: number;
}

/** 对局的一帧完整状态。世界 X 向右，Y 向上，地面通常为 Y=0。 */
export interface BattleState {
  /** 从初始化开始的引擎帧号。 */
  frame: number;
  /** 当前对局阶段内的帧号，转换阶段时归零。 */
  phaseFrame: number;
  /** 已消费的双人输入对数。演出帧可能不消费输入。 */
  inputIndex: number;
  matchState: MatchState;
  /** 从 0 起计的回合下标。 */
  currentRound: number;
  fightFXreachesFrame30: number;
  difficulty: number;
  rng: { seed: number; mt: Uint32Array; mti: number; draws: number };
  weather: WeatherState;
  /** 固定顺序 [P1, P2]。 */
  players: [PlayerState, PlayerState];
  /** 状态中保留的对象列表。活跃的角色派生物见 objectManagers。 */
  objects: BattleObject[];
  nextObjectId: number;
  /** P1、P2 各自的派生物管理器。 */
  objectManagers: [ObjectManager, ObjectManager];
  effects: unknown[];
  nextEffectId: number;
  effectManager: { list: unknown[] };
  /** 按场地 X 采样的地面高度。 */
  groundHeight: Float32Array;
  wallPin: [number, number];
  camera: CameraState;
  stageScrollX: number;
  stageScrollY: number;
  spellBackground: {
    slots: [SpellBackgroundSlot | null, SpellBackgroundSlot | null];
    fade: number;
    u0: number;
    v0: number;
    u1: number;
    v1: number;
  };
  stageId: number;
  musicId: number;
}

export interface WeatherState {
  /** 生效的天气 ID，21 表示无天气。 */
  active: number;
  /** 正在预报或显示的天气 ID。 */
  displayed: number;
  /** 天气计数器，保留引擎原始单位。 */
  timer: number;
  frozen: boolean;
  particleCounter: number;
  particleWeather: number;
  hailStones: unknown[];
  particles: unknown[];
  sky: { weather: number; shown: number; entries: { alpha: number; sky: number }[] };
  tint: { target: [number, number, number]; value: [number, number, number] };
  serial: number;
}

interface SpellBackgroundSlot {
  characterId: CharacterId;
  index: number;
}

export interface CameraState {
  targetX: number;
  targetY: number;
  targetScale: number;
  translateX: number;
  translateY: number;
  scale: number;
  lookX: number;
  lookY: number;
  forcedX: number;
  forcedY: number;
  forcedScale: number;
  forceX: number;
  forceY: number;
  forceScale: number;
  shakeX: number;
  shakeY: number;
  shakeAngleX: number;
  shakeAngleY: number;
  shake: number;
  midX: number;
  midY: number;
  leftEdge: number;
  topEdge: number;
  rightEdge: number;
  bottomEdge: number;
}

interface ActorKinematics {
  /** 世界 X，向右增加，单位为引擎像素。 */
  positionX: number;
  /** 世界 Y，向上增加，地面通常为 0。 */
  positionY: number;
  /** 水平速度，单位为像素/帧。角色的局部水平速度按朝向转换到世界坐标。 */
  speedX: number;
  /** 垂直速度，单位为像素/帧。 */
  speedY: number;
  /** 水平加速度，单位为像素/帧²。 */
  gravityX: number;
  /** 重力或竖直加速度，单位为像素/帧²。 */
  gravityY: number;
  direction: Direction;
  /**
   * 动作 ID。常用范围：50–99 受击类，143/145 破防，150–166 防御；
   * 200 段含冲刺和飞行（214），300–399 打击，400–499 射击，
   * 500–599 技能，600–689 符卡动作。具体含义随角色和动作而变。
   */
  actionId: number;
  /** 当前动作的序列下标，从 0 起计。 */
  sequenceId: number;
  /** 当前序列的姿势下标，从 0 起计。 */
  poseId: number;
  /** 已经过的当前姿势帧数。 */
  poseFrame: number;
  /** 动作的当前帧计数。 */
  currentFrame: number;
  /** 当前序列的姿势数。 */
  sequenceLength: number;
  /** 当前姿势持续帧数。 */
  poseDuration: number;
  /** 剩余停帧数。 */
  hitstop: number;
  /** 当前生命值。 */
  hp: number;
  maxHp: number;
  /** 引擎碰撞状态码。 */
  collisionType: number;
  /** 碰撞盒缓存对应的引擎帧，-1 表示尚未建立。 */
  boxTick: number;
}

export interface KeyInput {
  /** 水平轴计数，符号区分左右。 */
  horizontalAxis: number;
  /** 垂直轴计数，符号区分上下。 */
  verticalAxis: number;
  a: number;
  b: number;
  c: number;
  d: number;
  changeCard: number;
  spellcard: number;
}

export interface PlayerInputData {
  keyInput: KeyInput;
  bufferedKeyInput: KeyInput;
  keyUpA: number;
  keyUpB: number;
  keyUpC: number;
  keyUpD: number;
  keyUpE: number;
  keyUpF: number;
  bufferTimer: number;
  /** 指令识别用输入历史。 */
  commandInputBuffer: number[];
  movementCombination: number;
  commandCombination: number;
}

/** 角色历史样本，妖梦分身会读取旧帧。f* 和 b8b9 保留引擎字段名。 */
export interface PlayerHistory {
  frame: Pick<ActorKinematics, 'actionId' | 'sequenceId' | 'poseId'>;
  x: number;
  y: number;
  f108: number;
  f10c: number;
  f11c: number;
  f120: number;
  f124: number;
  f128: number;
  f12c: number;
  direction: number;
  b8b9: number;
}

/** 原始卡表中按卡 ID 索引的记录。 */
export interface CardInfo {
  /** 卡表的原始类型码。 */
  type: number;
  /** 发动所需卡牌数。 */
  cost: number;
}

export interface HandCard {
  /** 当前手牌中的卡 ID。 */
  id: number;
  /** 当前发动价格，可能受对局状态影响。 */
  cost: number;
}

export interface PlayerHand {
  /** 首张手牌在下标 0，通常最多 5 张。 */
  cards: HandCard[];
  /** 已使用的卡 ID。 */
  used: number[];
}

/** 单名角色的运行时状态。 */
export interface PlayerState extends ActorKinematics {
  id: Side;
  characterId: CharacterId;
  /** 碰撞或动画选取的姿势覆盖下标，未设置时为 null。 */
  framePoseId: number | null;
  airborne: boolean;
  /** 灵力原始点数，1000 为通常上限，200 点约为一颗灵珠。 */
  spirit: number;
  /** 当前灵力上限，会因破防等机制变化。 */
  maxSpirit: number;
  airDashCount: number;
  groundDashCount: number;
  /** 上次生效的 16 位输入字。 */
  prevWord: InputWord;
  inputData: PlayerInputData;
  inputManager: KeyInput;
  simultaneousButtonsOff: number;
  /** 已赢回合数。 */
  score: number;
  roundLost: number;
  poseCancellable: boolean;
  poseHighJumpCancellable: boolean;
  poseLoop: boolean;
  attackHasHit: boolean;
  /** 连段倍率，1 为未经衰减，和帧数据中的千分比 proration 不同。 */
  comboRate: number;
  bonusProration: number;
  /** 本方连段的命中数。 */
  comboCount: number;
  /** 本方连段累计伤害，单位为 HP。 */
  comboDamage: number;
  /** 本方连段的累计 Limit。 */
  comboLimit: number;
  /** 本方身上的实际 Limit，100 为常用结算阈值。 */
  realLimit: number;
  /** 剩余不可受身时间，单位为帧。 */
  untech: number;
  damageLimited: boolean;
  attackPower: number;
  defensePower: number;
  counterHitDmgMultiplier: number;
  spellDmgMultiplier: number;
  specialDmgMultiplier: number;
  /**
   * 原版角色内存的字节视图。偏移 1186 和 1508 分别是灵力恢复延迟（帧）
   * 和卡槽蓄积值，均为小端 i16。偏移 1324 为角色侧天气 ID（小端 i32）。
   * 妖梦偏移 2262 是分身剩余帧数。全局天气见 BattleState.weather。
   */
  mem: Uint8Array;
  hand: PlayerHand;
  /** 尚未抽取的牌组队列，由卡 ID 组成。 */
  deck: number[];
  parentA: ActorReceipt | null;
  childrenA: ActorReceipt[];
  portedPath: boolean;
  history: PlayerHistory[];
  sprite: unknown;
  afterimages: unknown[];
  destroyedCards: number[];
}

export interface ObjectManager {
  /** 槽可能空缺。对象身份用 handle，槽下标可以复用。 */
  slots: (BattleObject | null | undefined)[];
  order: number[];
  nextBase: number;
  unusedIndexes: number[];
}

/** 运行时派生物，例如弹体、分身或角色生成的效果。 */
export interface BattleObject extends ActorKinematics {
  /** 管理器内的无符号 32 位句柄。 */
  handle: number;
  /** 分配此对象的管理器所属侧。 */
  owner: Side;
  /** 当前同阵营侧，反射可能改变归属。 */
  ally: Side;
  opponent: Side;
  parent: ObjectReceipt | null;
  children: ObjectReceipt[];
  layer: number;
  /** 剩余碰撞次数，原始值按有符号字节解释。 */
  collisionLimit: number;
  /** 生命周期计数，角色脚本可用它决定移除。 */
  lifetime: number;
  customData: number[];
  customRect: (Box & { w10: number; w12: number; w14: number }) | null;
  spriteRect: unknown;
  spriteScroll: unknown;
  parentA: ActorReceipt | null;
  childrenA: ActorReceipt[];
  ownerFrame: Pick<ActorKinematics, 'actionId' | 'sequenceId' | 'poseId'> | MoveFrame | null;
  sprite: unknown;
  tail: unknown;
  mem: Uint8Array;
}

export interface ObjectReceipt {
  manager: Side;
  handle: number;
}

export type ActorReceipt = { player: Side } | ObjectReceipt;

interface BattleEventFields {
  /** 事件记账侧。命中和削血记给攻击侧，防御和破防记给受击侧。 */
  side: Side;
  /** 数量依 kind 而定，例如 HP、灵力原始点、蓄积值、次数。 */
  amount: number;
  /** 涉及的命中数，普通事件默认为 1，spawn 没有此字段。 */
  hits?: number;
  /** 关联动作 ID。hit 填受击方当时的动作，comboHit 填攻击动作。 */
  actionId?: number;
  /** 受击方动作帧的原始标记位。 */
  victimFlags?: number;
  victimActionId?: number;
  object?: ObjectReceipt;
  spawner?: ObjectReceipt;
  /** 由角色直接生成对象时记录的卡 ID。 */
  cardId?: number;
  airborne?: boolean;
  cause?: string;
}

/** stats.event 逐事件收到的记录。可以用 kind 区分事件并缩小类型。 */
export type BattleEvent =
  | (BattleEventFields & {
      kind: 'spawn';
      amount: 1;
      hits?: never;
      object: ObjectReceipt;
    } & (
      | { spawner: ObjectReceipt; actionId?: never }
      | { spawner?: never; actionId: number; cardId: number; airborne: boolean }
    ))
  | (BattleEventFields & {
      kind:
        | 'hit' | 'comboHit' | 'comboReset' | 'counterHit'
        | 'blockedContact' | 'projectileBlocked' | 'projectileGrazed'
        | 'chip' | 'guardCrush' | 'wrongblock' | 'guardExited' | 'borderEscape' | 'techEnd'
        | 'spiritSpent' | 'spiritBlocked' | 'spiritOrbBlocked'
        | 'meterContact' | 'meterOther' | 'meterUse' | 'meterWasted' | 'cardDraw';
      hits: number;
    });

export interface BattleStats {
  event(event: BattleEvent): void;
}

export type HeadlessPlayer = Pick<PlayerState,
  'characterId' | 'positionX' | 'positionY' | 'direction' | 'actionId' | 'hp' | 'hitstop'>;

/** 环境返回的独立观测副本。没有上一拍输入时 inputs 为 null。 */
export interface HeadlessSnapshot {
  frame: number;
  inputIndex: number;
  matchState: MatchState;
  inputs: [InputWord, InputWord] | null;
  players: [HeadlessPlayer, HeadlessPlayer];
}

declare const checkpoint: unique symbol;
export interface HeadlessCheckpoint {
  readonly [checkpoint]: true;
}

export type YoumuDifficulty = 'easy' | 'normal' | 'hard' | 'super' | 'human';
export interface YoumuOptions {
  seed?: number;
  difficulty?: YoumuDifficulty;
  side?: Side;
  /** 脚本目录 URL，供相对路径解析。 */
  scripts?: URL;
}

export interface HeadlessEnv {
  /** 初始化对局并进入可战斗状态。 */
  reset(options?: { seed?: number; stageId?: number }): HeadlessSnapshot;
  /** 用双方输入推进一帧，默认松开所有键。 */
  step(p1Input?: InputWord, p2Input?: InputWord): HeadlessSnapshot;
  observe(framesAgo?: 0): HeadlessSnapshot;
  /** 查询 N 帧前的观测，超出保留区间时返回 null。 */
  observe(framesAgo: number): HeadlessSnapshot | null;
  /** 保存当前状态及观测历史，句柄绑定当前环境。 */
  saveState(): HeadlessCheckpoint;
  loadState(handle: HeadlessCheckpoint): HeadlessSnapshot;
  /** 给妖梦所在侧绑定逐帧 Lua 输入函数。reset 或 loadState 后需重建。 */
  createYoumuOpponent(options?: YoumuOptions): Promise<() => InputWord>;
}

/**
 * 轴对齐碰撞盒，单位为像素。动作资源中的 X 相对角色朝向、Y 向下；
 * 转成世界坐标后 X 向右、Y 向上，因此世界盒的 top 通常大于 bottom。
 */
export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface AttackBox extends Box {
  hasExtra: number;
  extra: Box | null;
}

/** .pat 姿势状态标记和原始位掩码。 */
export interface PoseFlags {
  value: number;
  stand: boolean;
  crouch: boolean;
  airborne: boolean;
  down: boolean;
  /** 此姿势允许进入防御。 */
  guardAvailable: boolean;
  /** 此姿势允许常规取消。 */
  cancellable: boolean;
  /** 受击时可成为 Counter Hit。 */
  chOnHit: boolean;
  superArmor: boolean;
  extendedArmor: boolean;
  guardPoint: boolean;
  graze: boolean;
  guarding: boolean;
  grabInvincible: boolean;
  meleeInvincible: boolean;
  projectileInvincible: boolean;
  invAirborne: boolean;
  invMidBlow: boolean;
  invLowBlow: boolean;
  invShoot: boolean;
  reflectionProjectile: boolean;
  flipVelocity: boolean;
  highJumpCancellable: boolean;
  unk400000: boolean;
  unk800000: boolean;
  atkAsHit: boolean;
  unnamedBits: number;
}

export interface AttackFlags {
  value: number;
  unk1: boolean;
  midHit: boolean;
  lowHit: boolean;
  airBlockable: boolean;
  unblockable: boolean;
  unk20: boolean;
  unk40: boolean;
  grab: boolean;
  crashHit: boolean;
  knockBack: boolean;
  guardCrush: boolean;
  hitsAll: boolean;
  stagger: boolean;
  grazable: boolean;
  unnamedBits: number;
}

export interface ComboModifier {
  value: number;
  lift: boolean;
  smash: boolean;
  border: boolean;
  chain: boolean;
  spell: boolean;
  counter: boolean;
  unnamedBits: number;
}

interface FrameCombat {
  /** 基础伤害和防御削血，单位为 HP。 */
  damage: number;
  chipDamage: number;
  /** 防御扣除的灵力原始点数。 */
  spiritDamage: number;
  /** 连段补正，原始千分比，例如 980 对应 0.98。 */
  proration: number;
  /** 该次接触增加的 Limit 值。 */
  limit: number;
  /** 不可受身持续帧数。 */
  untech: number;
  /** 命中或防御时的停帧/硬直参数，单位为帧。 */
  onHitPlayerStun: number;
  onHitEnemyStun: number;
  onBlockPlayerStun: number;
  onBlockEnemyStun: number;
  onAirHitSetSequence: number;
  onGroundHitSetSequence: number;
  onHitEffect: number;
  attackLevel: number;
  comboModifier: ComboModifier;
  /** 帧资源的原始速度值，击退计算按 100 缩放。 */
  speedX: number;
  speedY: number;
}

/** 动作序列解析后的单个姿势。占位提供器省略 imageIndex。 */
export interface Pose extends FrameCombat {
  /** 该姿势持续的引擎帧数。 */
  duration: number;
  moveLock: number;
  actionLock: number;
  cancellable: boolean;
  highJumpCancellable: boolean;
  loop: boolean;
  flags: PoseFlags;
  attackFlags: AttackFlags;
  moveEffectPositionX: number;
  moveEffectPositionY: number;
  moveEffectPivotX: number;
  moveEffectPivotY: number;
  moveEffectPositionExtraX: number;
  moveEffectPositionExtraY: number;
  unknownA0: number;
  unknownA2: number;
  unknownA4: number;
  /** 推挤用的身体盒。 */
  collisionBox: Box | null;
  /** 可被打中的区域。 */
  hurtBoxes: Box[];
  /** 能打中对方的区域，空数组表示此姿势没有攻击盒。 */
  hitBoxes: Box[];
  imageIndex?: number;
}

export interface AnimationFrame {
  imageIndex: number;
  unknown: number;
  texOffsetX: number;
  texOffsetY: number;
  texWidth: number;
  texHeight: number;
  offsetX: number;
  offsetY: number;
  duration: number;
  renderGroup: number;
  blendOptions: {
    mode: number;
    color: number;
    scaleX: number;
    scaleY: number;
    flipVert: number;
    flipHorz: number;
    angle: number;
  } | null;
}

/** 从 .pat 读取的原始动作帧，保留动画和碰撞资料。 */
export interface MoveFrame extends AnimationFrame {
  traits: FrameCombat & {
    power: number;
    onHitCardGain: number;
    onBlockCardGain: number;
    onHitSfx: number;
    frameFlags: PoseFlags;
    attackFlags: AttackFlags;
  };
  collisionBoxes: Box[];
  collisionBox: Box | null;
  hurtBoxes: Box[];
  attackBoxes: AttackBox[];
  effect: {
    pivotX: number;
    pivotY: number;
    positionXExtra: number;
    positionYExtra: number;
    positionX: number;
    positionY: number;
    unknown02: number;
    speedX: number;
    speedY: number;
  };
  frameFlags: PoseFlags;
  attackFlags: AttackFlags;
  damage: number;
  spiritDamage: number;
  untech: number;
  limit: number;
  texIndex: number;
  texSizeX: number;
  texSizeY: number;
}

export interface ActionSequence {
  index: number;
  isLoop: boolean;
  moveLock: number;
  actionLock: number;
  /** 占位序列没有原始帧，返回 null。 */
  frames: MoveFrame[] | null;
  poses: Pose[];
}

export interface UnresolvedAction {
  kind: 'unresolved';
  reason: string;
}

export type DataOrigin = 'sourced' | 'decompiled' | 'observational' | 'placeholder' | 'unresolved';
/** 单个角色动作的首序列姿势。 */
export type CharacterMoveData =
  | { kind: 'ok'; origin: 'sourced' | 'placeholder'; poses: Pose[] }
  | UnresolvedAction;

/** 单个角色动作的所有序列，可按 kind 检查数据是否存在。 */
export type ActionSequenceGroup =
  | { kind: 'ok'; origin: 'sourced' | 'placeholder'; resolvedActionId: number; sequences: ActionSequence[] }
  | UnresolvedAction;

export interface StageBounds {
  left: number;
  right: number;
  ground: number;
  ceiling: number;
  startLeftX: number;
  startRightX: number;
  introLeftX: number;
  introRightX: number;
}

export interface MotionWindows {
  /** 双击方向、指令和缓冲窗口均以帧计。 */
  dashTapWindow: number;
  highJumpMotionWindow: number;
  commandMotionWindow: number;
  inputBufferLength: number;
}

export interface EffectSequence {
  isLoop: boolean;
  poseDurations: number[];
}

export type CardTable = Map<number, CardInfo>;

/** 对局查询接口，允许测试用占位提供器。 */
export interface BattleData {
  name: 'asset' | 'placeholder';
  isPlaceholderProvider: boolean;
  originOf(field: string): DataOrigin;
  isPlaceholder(field: string): boolean;
  noteOf(field: string): string;
  hpMax(characterId?: CharacterId): number;
  spiritMax(characterId?: CharacterId): number;
  stage(): StageBounds;
  motionWindows(): MotionWindows;
  round(): { introDuration: number };
  startPosition(side: Side): Point;
  introPosition(side: Side): Point;
  /** 角色 ID 可传 -1 查询公共动作。 */
  actionData(characterId: CharacterId, actionId: number): CharacterMoveData;
  /** 解析公共动作、别名及同动作之下的多个序列。 */
  actionSequences(characterId: CharacterId, actionId: number): ActionSequenceGroup;
  effectSequences?(actionId: number): EffectSequence[] | undefined;
  weatherEffectSequences?(actionId: number): EffectSequence[] | undefined;
  cardTable?(characterId: CharacterId | 'common'): CardTable | undefined;
}

/** loadMatchData 返回的资源查询接口，可复用到多局。 */
export interface MatchData extends BattleData {
  name: 'asset';
  isPlaceholderProvider: false;
  effectSequences(actionId: number): EffectSequence[] | undefined;
  weatherEffectSequences(actionId: number): EffectSequence[] | undefined;
  cardTable(characterId: CharacterId | 'common'): CardTable | undefined;
}

export interface ReplayPlayerMetadata {
  character: { id: CharacterId };
  deck: number[];
  unknown: number;
}

export interface ReplayMetadata {
  stageId: number;
  musicId: number;
  /** 录像头的无符号 32 位随机种子。 */
  randomSeed: number;
  /** 玩家段结束后的字节，初始化时作为难度参数。 */
  postPlayer: number;
  player1: ReplayPlayerMetadata;
  player2: ReplayPlayerMetadata;
}

export interface ReplayPlayer extends ReplayPlayerMetadata {
  palette: number;
  deckSize: number;
  side: Side;
  /** 牌组后的原始 16 位字段，名称沿用解析器。 */
  trailingZero: number;
  /** 按输入索引排列的按键字。 */
  inputWords: InputWord[];
}

/** .rep v210 解码结果。双方输入流已经拆开，奇数长度流的尾字不属于任何一侧。 */
export interface ParsedReplay extends ReplayMetadata {
  /** 输入流中记录的 16 位字数。 */
  wordCount: number;
  /** 输入对数，即 floor(wordCount / 2)，与引擎经过的帧数可能不同。 */
  frameCount: number;
  player1: ReplayPlayer;
  player2: ReplayPlayer;
}

/** 宏词表的索引 0–54。0 是 WAIT，51–54 是卡牌/蓄力相关选择。 */
export type MacroIndex = number;
/** 延迟的实际帧数。策略输出桶下标 0–5 按此顺序映射。 */
export type DelayBucket = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15;
export type MacroOutcomeCode = 0 | 1 | 2 | 3 | 4;
export type MacroSchema = 'youmu-allchar-macro-v3' | 'youmu-allchar-macro-v4' |
  'youmu-allchar-macro-v5' | 'generic-macro-v2' | 'generic-macro-v3';

/** 模型的观测布局。selfDim、envDim 是浮点特征元素数。 */
export interface FeatureConfig {
  selfDim: number;
  envDim: number;
  featureVersion: number;
}

/** 共用的宏模型元数据。部分字段只出现在带手牌嵌入的布局。 */
export interface MacroModelMeta extends FeatureConfig {
  arch: 'gru_macro';
  charId: CharacterId;
  hiddenDim: number;
  delay: number;
  maskPrevInput: boolean;
  useActionMask: boolean;
  version: string;
  macroMode?: 'generic' | 'youmu';
  macroSchema?: MacroSchema;
  hasCardTokens?: boolean;
  cardVocabSize?: number;
  cardEmbedDim?: number;
  handSlots?: number;
  /** 新版妖梦宏是否限制半灵处于忙碌状态时的派生招式。 */
  myonDeliveryGate: boolean;
  macroMaskIndependent: boolean;
  v3: boolean;
  v4?: true;
  v5?: true;
}

export interface MacroForwardResult {
  macroLogits: Float32Array;
  output: Float32Array;
  hNext: Float32Array;
}

export interface MacroPolicyModel extends MacroModelMeta {
  /** 一步 GRU 推理，返回新隐藏状态和宏动作 logits。 */
  forward(self: ArrayLike<number>, env: ArrayLike<number>, selfAct: number, oppAct: number,
    h: ArrayLike<number>, selfCards?: ArrayLike<number>, oppCards?: ArrayLike<number>): MacroForwardResult;
  /** 给定已选宏，求其各延迟桶的 logits。 */
  delayLogits(output: ArrayLike<number>, macroId: MacroIndex): Float32Array;
  /** decodeModel 为宏模型附加逐帧执行所需的运行时。 */
  macroRuntime?: typeof import('../ml/macros.mjs') | typeof import('../ml/generic-macros.mjs');
  actionRepeat?: 1;
  actionableDecisions?: boolean;
  holdCadence?: number;
  skipForcedObservation?: boolean;
}

export interface PolicyAgent {
  /** 九方向下标：中、前、后、上、下、上前、上后、下前、下后。 */
  dir9: number;
  /** 六键位掩码，最低位起依次为 A、B、C、D、AB、BC。 */
  buttons6: number;
  selfAction: number;
  /** 宏策略的决策次数及分项计数。 */
  macroDecisions?: number;
  macroCounts?: Uint32Array;
  attackCardChoices?: number;
  cancelDelayCounts?: Uint32Array;
  multiCancelDelayCounts?: Uint32Array;
  /** 生成世界方向的输入字。逐帧策略用 frame 查找观测历史。 */
  word(state: BattleState, frame: number): InputWord;
}

/** 通用宏在一个延迟桶下的逐帧配方。保持类计划按每帧的现场方向算输入。 */
export type MacroPlan =
  | { hold: true; expected?: never }
  | {
      hold?: false;
      words: readonly InputWord[];
      /** 预计经过的帧数，包括等待段。 */
      elapsed: number;
      /** 执行完成时预计观察到的动作 ID。 */
      expected: number;
      ids?: ReadonlySet<number>;
      wait: number;
      waitWord?: InputWord;
      /** 妖梦按有效帧调度的指令在此时重验。即时输入和固定防御配方按原词执行。 */
      acceptAt?: number;
    };

/** 按宏编号和延迟桶下标索引的输入计划。 */
export type MacroPlanTable = readonly (readonly (MacroPlan | undefined)[] | undefined)[];

/** 执行器 status / lastOutcome 返回的状态。通用执行器会省略部分初始字段。 */
export interface MacroState {
  active: boolean;
  macroId?: MacroIndex | null;
  /** 历史字段名，值是延迟帧数。 */
  delayBucket?: DelayBucket;
  elapsedFrames: number;
  committed: boolean;
  interrupted?: boolean;
  interruptReason?: string | null;
}

export interface MacroMasks {
  /** 按宏 ID 索引，1 表示合法。 */
  macroMask: Uint8Array;
  /** 每个元素是该宏可用延迟桶的位掩码。 */
  delayMask: Uint16Array;
  legalMacroCount: number;
  isCancelContext: boolean;
  comboCardDecision?: boolean;
  plans?: MacroPlanTable;
}

export interface MacroExecutor {
  needsDecision(state: BattleState): boolean;
  startMacro(state: BattleState, macroId: MacroIndex, delayBucket?: DelayBucket, plans?: MacroPlanTable): void;
  nextWord(state: BattleState): InputWord;
  outcomeCode(): MacroOutcomeCode;
  status(): MacroState;
  lastOutcome(): MacroState;
}

export type NormalRewardProfile = 'legacy' | 'rival_normal_v3_3' | 'clean_v2';
export type NormalRewardTerm = 'damage' | 'match' | 'punish' | 'counterHit' | 'guardCrush' |
  'spiritDamage' | 'limit100' | 'comboDrop' | 'lowSpiritFlight' | 'rawSpellWhiff';

/** totals 中学习方各奖励项的原始累计量，包含超过限额的部分。 */
export type NormalRewardBreakdown = Record<NormalRewardTerm, number>;

export interface RewardLedgerEntry {
  /** 事件的原始累计量。 */
  raw: number;
  /** 计入奖励限额的累计量。 */
  credited: number;
  /** 乘以系数和阵营符号之后，从学习方视角累计的奖励。 */
  signed: number;
}

/** 每项奖励分别记录 [学习方, 对手]，各自拥有独立限额。 */
export type RewardLedger = Record<NormalRewardTerm, [RewardLedgerEntry, RewardLedgerEntry]>;
