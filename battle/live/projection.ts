import type {
  BattleData,
  BattleObject,
  BattleState,
  KeyInput,
  MatchState,
  ObjectManager,
  PlayerState,
  Side,
} from '../../types/soku.d.ts';
import type { Ext2Player, ExtPlayer, Player, WireTick } from './wire.ts';

function keys([
  horizontalAxis,
  verticalAxis,
  a,
  b,
  c,
  d,
  changeCard,
  spellcard,
]: number[]): KeyInput {
  return { horizontalAxis, verticalAxis, a, b, c, d, changeCard, spellcard };
}

function word(k: KeyInput) {
  return (
    (k.verticalAxis < 0 ? 1 : k.verticalAxis > 0 ? 2 : 0) |
    (k.horizontalAxis < 0 ? 4 : k.horizontalAxis > 0 ? 8 : 0) |
    (+(k.a > 0) << 4) |
    (+(k.b > 0) << 5) |
    (+(k.c > 0) << 6) |
    (+(k.d > 0) << 7) |
    (+(k.changeCard > 0) << 8) |
    (+(k.spellcard > 0) << 9)
  );
}

// Existing battle queries read a few byte-addressed fields. Populate only their
// scalar inputs from the three records. In particular never dereference wire IDs.
function playerFields(p: Player, e: ExtPlayer, x: Ext2Player) {
  const bytes = new Uint8Array(0x890 + 160);
  const v = new DataView(bytes.buffer);
  // Flight rotates Youmu's PAT boxes around (0, 95). The bridge has no
  // sprite transform, but the observed local velocity gives the angle.
  // Snap to the quarter-degree steering grid before integer box projection
  // (the velocity lookup itself rounds to tenths of a degree).
  if (p.character === 5 && p.action === 214 && p.sequence >= 1 && p.sequence <= 4) {
    const angle = Math.round((Math.atan2(p.vy, p.vx) * 720) / Math.PI) / 4;
    v.setFloat32(0x10c, 95, true);
    v.setFloat32(0x12c, p.vx < 0 ? 180 - angle : -angle, true);
  }
  v.setInt8(0x194, x.collisionLimit);
  v.setInt16(0x1a2, x.forcedCounterHits, true);
  v.setUint16(0x4a2, p.spiritRegenDelay, true);
  v.setUint16(0x4a4, p.timeWithBrokenOrb, true);
  v.setInt16(0x4a8, e.timeStop, true);
  v.setInt32(0x4c8, x.skillCancelCount, true);
  bytes[0x4cc] = x.vaporShuffled;
  // No general invulnerability timers are published. Youmu's levelled
  // 623B refreshes melee immunity through pose 1, before pose advancement.
  // The 623C variant only sets the timer on entry.
  if (p.character === 5 && x.effectiveSkillLevel[1] >= 1) {
    const entry = p.sequence === 0 && e.frame === 0;
    const rising = [1, 4, 5].includes(p.sequence) && (p.pose < 2 || (p.pose === 2 && p.sub === 0));
    if ((p.action === 520 && (p.sequence === 0 || rising)) || (p.action === 521 && entry))
      v.setInt16(0x51c, 1, true);
  }
  v.setInt16(0x522, p.grazeTimer, true);
  v.setInt16(0x524, x.skillLock, true);
  v.setInt32(0x52c, x.playerWeather, true);
  bytes[0x56f] = x.weatherCounterHit;
  v.setUint16(0x5e4, e.cardGauge, true);
  bytes[0x5e6] = e.cardCount;
  bytes.set(x.effectiveSkillLevel, 0x6a4);
  bytes.set(x.learnedSkills, 0x6c4);
  v.setInt16(0x7d0, x.techChoice, true);
  v.setInt16(0x7d6, p.flight, true);
  bytes[0x7f4] = x.chargeLatch;
  bytes[0x7f7] = x.damageLimited;
  bytes.set(x.usedSkill, 0x800);
  bytes[0x80e] = x.borderEscapeLock;
  bytes[0x836] = x.cardLock;
  bytes[0x83c] = x.pennyLatch;
  v.setInt16(0x84c, x.attackLock, true);
  bytes.set(e.tail.slice(0, e.tailLen), 0x890);
  // Never consume a partial two-byte clone timer.
  if (e.tailLen < 72) bytes[0x8d6] = 0;
  return bytes;
}

function sequence(data: BattleData, character: number, action: number, index: number) {
  const group = data.actionSequences(character, (action << 16) >> 16);
  return group.kind === 'ok' ? group.sequences[index % group.sequences.length] : undefined;
}

function player(tick: WireTick, data: BattleData, side: Side): PlayerState {
  const p = tick.frame.players[side],
    e = tick.ext.players[side],
    x = tick.ext2.players[side];
  const seq = sequence(data, p.character, p.action, p.sequence);
  const pose = seq?.poses[p.pose];
  const cards = p.cards.flatMap((id, i) => (id === 0xffff ? [] : [{ id, cost: e.cardCost[i] }]));
  const inputManager = keys(e.keyValid ? e.keys : x.keyInput);
  const [keyUpA, keyUpB, keyUpC, keyUpD, keyUpE, keyUpF] = x.keyUp;
  return {
    id: side,
    characterId: p.character,
    actionId: p.action,
    sequenceId: p.sequence,
    poseId: p.pose,
    framePoseId: null,
    poseFrame: p.sub,
    currentFrame: e.frame,
    sequenceLength: seq?.poses.length ?? 0,
    poseDuration: pose?.duration ?? 0,
    poseLoop: seq?.isLoop ?? false,
    poseCancellable: pose?.cancellable ?? !!(e.fflags & 32),
    poseHighJumpCancellable: pose?.highJumpCancellable ?? !!(e.fflags & 0x200000),
    positionX: p.x,
    positionY: p.y,
    direction: p.face < 0 ? -1 : 1,
    airborne: p.y > 0,
    speedX: p.vx,
    speedY: p.vy,
    gravityX: 0,
    gravityY: x.gravityY,
    hp: p.hp,
    maxHp: data.hpMax(p.character),
    spirit: p.spirit,
    maxSpirit: p.maxSpirit,
    airDashCount: p.air,
    groundDashCount: p.groundDashCount,
    hitstop: e.hitstop,
    collisionType: x.collisionType,
    attackHasHit: x.collisionType === 1,
    comboRate: e.comboRate,
    bonusProration: e.correction,
    comboCount: p.hits,
    comboDamage: p.damage,
    comboLimit: e.comboLimit,
    realLimit: p.limit,
    untech: p.untech,
    damageLimited: !!x.damageLimited,
    attackPower: e.attackPower,
    defensePower: e.defensePower,
    counterHitDmgMultiplier: x.counterHitDmgMultiplier,
    spellDmgMultiplier: 1,
    specialDmgMultiplier: 1,
    score: side ? tick.frame.p2Wins : tick.frame.p1Wins,
    roundLost: 0,
    inputManager,
    prevWord: word(inputManager),
    simultaneousButtonsOff: 1,
    inputData: {
      keyInput: keys(x.keyInput),
      bufferedKeyInput: keys(x.bufferedKeyInput),
      keyUpA,
      keyUpB,
      keyUpC,
      keyUpD,
      keyUpE,
      keyUpF,
      bufferTimer: x.bufferTimer,
      movementCombination: x.movementCombination,
      commandCombination: x.commandCombination,
      commandInputBuffer: x.historyStatus ? x.keyHistory.slice(0, Math.min(x.historySize, 90)) : [],
    },
    hand: { cards, used: [] },
    deck: [],
    mem: playerFields(p, e, x),
    parentA: null,
    childrenA: [],
    portedPath: false,
    history: [],
    sprite: null,
    afterimages: [],
    destroyedCards: [],
    boxTick: -1,
  };
}

function objects(tick: WireTick, data: BattleData, side: Side): ObjectManager {
  const { ext, ext2 } = tick;
  const character = tick.frame.players[side].character;
  const start = side === 0 ? 0 : ext.sent[0];
  const slots: BattleObject[] = [],
    order: number[] = [];
  for (let i = start; i < start + ext.sent[side]; i++) {
    // Join before filtering. Query handles only need to be unique within this
    // observation, with their low word indexing the corresponding manager.
    const o = ext.objects[i],
      x = ext2.objects[i];
    if (!o.id || !o.active) continue;
    const handle = slots.length;
    const seq = sequence(data, character, o.action, x.sequence);
    slots.push({
      handle,
      owner: side,
      ally: side,
      opponent: side ? 0 : 1,
      actionId: o.action,
      sequenceId: x.sequence,
      poseId: x.pose,
      poseFrame: x.sub,
      currentFrame: o.frame,
      sequenceLength: seq?.poses.length ?? 0,
      poseDuration: seq?.poses[x.pose]?.duration ?? 0,
      direction: o.dir < 0 ? -1 : 1,
      positionX: o.x,
      positionY: o.y,
      speedX: o.vx,
      speedY: o.vy,
      gravityX: 0,
      gravityY: 0,
      hp: o.hp,
      maxHp: o.hp,
      hitstop: o.hitstop,
      collisionType: x.collisionType,
      collisionLimit: x.collisionLimit,
      lifetime: o.active,
      customData: x.customData.slice(0, x.customDataCount),
      parent: null,
      children: [],
      parentA: null,
      childrenA: [],
      ownerFrame: null,
      layer: 0,
      customRect: null,
      spriteRect: null,
      spriteScroll: null,
      sprite: null,
      tail: null,
      mem: new Uint8Array(0),
      boxTick: -1,
    });
    order.push(handle);
  }
  return { slots, order, nextBase: 0, unusedIndexes: [] };
}

function phase(value: number): MatchState {
  if (value === 0 || value === 1 || value === 2 || value === 3) return value;
  if (value === 4) return 3; // Giuroll stall is non-fighting but not match end.
  if (value >= 5) return 5; // Includes exit to character select.
  throw new Error('Unsupported battle phase ' + value);
}

/** Derived fields that v4 does not transmit. Discard on reconnect or a gap. */
export class ProjectionHistory {
  private readonly drawn = [0, 0];
  private readonly handSize = [0, 0];
  private readonly grab = [0, 0];
  private readonly impact = [0, 0];
  private previous?: WireTick;
  private phaseFrame = 0;

  observe(tick: WireTick, players: [PlayerState, PlayerState]) {
    const previous = this.previous;
    this.phaseFrame =
      previous?.frame.matchState === tick.frame.matchState ? this.phaseFrame + 1 : 0;
    for (const side of [0, 1] as const) {
      const p = players[side],
        before = previous?.frame.players[side];
      const mem = new DataView(p.mem.buffer);
      // A standard deck starts at 20. Only its remaining length is observable
      // to these encoders. Mid-match attachment misses earlier expenditures.
      this.drawn[side] += Math.max(0, p.hand.cards.length - this.handSize[side]);
      this.handSize[side] = p.hand.cards.length;
      p.deck.length = Math.max(0, 20 - this.drawn[side]);
      // Guard refreshes grab immunity for ten unfrozen ticks. A last tick
      // of hitstop is already reported as zero by the post-tick snapshot.
      if (
        !p.hitstop &&
        !tick.ext.players[1 - side].timeStop &&
        previous?.ext.players[side].hitstop !== 1
      ) {
        this.grab[side] =
          tick.ext.players[side].fflags & 0x800 ? 10 : Math.max(0, this.grab[side] - 1);
      }
      mem.setInt16(0x51e, this.grab[side], true);
      // Wake timing uses the signed pre-impact velocity, latched at knockdown.
      if (p.actionId === 97 && previous && before && before.action !== 97)
        this.impact[side] =
          Math.trunc(Math.fround(before.vy - previous.ext2.players[side].gravityY)) * 100;
      if (p.actionId === 97) mem.setInt16(0x7d2, this.impact[side], true);
    }
    this.previous = tick;
    return this.phaseFrame;
  }
}

/**
 * One disposable observation for the existing read-only battle queries.
 * Presentation and RNG fields are inert placeholders required by BattleState.
 * No player, object or random state is carried forward to the next observation.
 */
export function projectTick(
  tick: WireTick,
  data: BattleData,
  history = new ProjectionHistory(),
): BattleState {
  const { frame, ext, seq } = tick;
  const players: [PlayerState, PlayerState] = [player(tick, data, 0), player(tick, data, 1)];
  const matchState = phase(frame.matchState);
  return {
    frame: seq,
    inputIndex: seq,
    phaseFrame: history.observe(tick, players),
    matchState,
    currentRound: frame.round,
    stageId: ext.stage,
    musicId: ext.bgm,
    players,
    objectManagers: [objects(tick, data, 0), objects(tick, data, 1)],
    weather: {
      active: frame.weather,
      displayed: frame.displayedWeather,
      timer: frame.weatherCounter,
      frozen: false,
      particleCounter: 0,
      particleWeather: 0,
      hailStones: [],
      particles: [],
      sky: { weather: 0, shown: 0, entries: [] },
      tint: { target: [0, 0, 0], value: [0, 0, 0] },
      serial: 0,
    },
    groundHeight: new Float32Array(1280),
    wallPin: [0, 0],
    difficulty: 0,
    fightFXreachesFrame30: 0,
    rng: { seed: 0, mt: new Uint32Array(0), mti: 0, draws: 0 },
    objects: [],
    nextObjectId: 0,
    effects: [],
    nextEffectId: 0,
    effectManager: { list: [] },
    stageScrollX: 0,
    stageScrollY: 0,
    spellBackground: { slots: [null, null], fade: 0, u0: 0, v0: 0, u1: 0, v1: 0 },
    camera: {
      targetX: 0,
      targetY: 0,
      targetScale: 0,
      translateX: 0,
      translateY: 0,
      scale: 0,
      lookX: 0,
      lookY: 0,
      forcedX: 0,
      forcedY: 0,
      forcedScale: 0,
      forceX: 0,
      forceY: 0,
      forceScale: 0,
      shakeX: 0,
      shakeY: 0,
      shakeAngleX: 0,
      shakeAngleY: 0,
      shake: 0,
      midX: 0,
      midY: 0,
      leftEdge: 0,
      topEdge: 0,
      rightEdge: 0,
      bottomEdge: 0,
    },
  };
}
