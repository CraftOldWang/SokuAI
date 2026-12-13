import type { BattleData, BattleState, PlayerState, BattleObject } from '../../battle/types.ts';
import { getCollisionAnimation, getRemainingCollisions } from '../../battle/queries/index.ts';
import { emptyTick, emptyExtObj, emptyExt2Obj, type WireTick } from '../../battle/live/wire.ts';

// Same tail bounds as extPlayer. A simulator allocates the largest size for all characters.
const tails = [44, 28, 16, 52, 24, 92, 4, 28, 68, 8, 40, 8, 8, 24, 160, 32, 4, 4, 24, 24];
function counters(k: PlayerState['inputManager']) {
  return [k.horizontalAxis, k.verticalAxis, k.a, k.b, k.c, k.d, k.changeCard, k.spellcard];
}
function memory(actor: PlayerState | BattleObject) {
  return new DataView(actor.mem.buffer, actor.mem.byteOffset, actor.mem.byteLength);
}

// Cached boxes are already in world coordinates. The simulator stores rotation
// pointers as offsets into the actor's own byte array.
function geometry(
  state: BattleState,
  data: BattleData,
  actor: PlayerState | BattleObject,
  out: WireTick['ext']['players'][number] | WireTick['ext']['objects'][number],
) {
  const frame = getCollisionAnimation({ state, data }, actor)?.frame;
  out.frame = actor.currentFrame;
  out.image = frame?.imageIndex ?? 0;
  out.fflags = (frame?.frameFlags.value ?? 0) >>> 0;
  out.aflags = (frame?.attackFlags.value ?? 0) >>> 0;
  out.hitstop = actor.hitstop;
  const m = memory(actor);
  const box = (at: number) => ({
    left: m.getInt32(at, true),
    top: m.getInt32(at + 4, true),
    right: m.getInt32(at + 8, true),
    bottom: m.getInt32(at + 12, true),
  });
  out.nAttack = m.getUint8(0x1cb);
  out.nHurt = m.getUint8(0x1cc);
  for (let i = 0; i < Math.min(out.nHurt, 5); i++) {
    out.hurt[i] = box(0x1d0 + i * 16);
    if (m.getUint32(0x334 + i * 4, true)) out.hurtRot |= 1 << i;
  }
  for (let i = 0; i < Math.min(out.nAttack, 5); i++) {
    out.attack[i] = box(0x220 + i * 16);
    const offset = m.getUint32(0x320 + i * 4, true);
    if (offset) {
      out.attackRot |= 1 << i;
      if ('id' in out) out.attackRotBox.push(box(offset));
      else out.attackRotBox[i] = box(offset);
    }
  }
}

/** Independent bridge-side capture. Never pass simulator state or event labels to the client. */
export function replayTick(state: BattleState, data: BattleData, seq: number): WireTick {
  const tick = emptyTick(seq);
  const { frame, ext, ext2 } = tick;
  frame.weather = state.weather.active;
  frame.displayedWeather = state.weather.displayed;
  frame.weatherCounter = state.weather.timer;
  frame.sceneId = 5;
  frame.matchState = state.matchState;
  frame.round = state.currentRound;
  frame.p1Wins = state.players[0].score;
  frame.p2Wins = state.players[1].score;
  ext.time = state.frame;
  ext.stage = ext.stage2 = state.stageId;
  ext.bgm = state.musicId;
  ext2.practiceCounter = 0xffffffff;
  for (const side of [0, 1] as const) {
    const p = state.players[side],
      m = memory(p),
      k = p.inputData;
    const e = ext.players[side];
    geometry(state, data, p, e);
    const keyInput = counters(k.keyInput);
    frame.players[side] = {
      x: p.positionX,
      y: p.positionY,
      vx: p.speedX,
      vy: p.speedY,
      face: p.direction,
      character: p.characterId,
      action: p.actionId,
      sequence: p.sequenceId,
      pose: p.poseId,
      sub: p.poseFrame,
      hp: p.hp,
      spirit: p.spirit,
      untech: p.untech & 65535,
      limit: p.realLimit,
      air: p.airDashCount,
      flight: m.getInt16(0x7d6, true),
      cards: Array.from({ length: 5 }, (_, i) => p.hand.cards[i]?.id ?? 65535),
      hits: p.comboCount,
      damage: p.comboDamage,
      keys: {
        x: Math.sign(keyInput[0]),
        y: Math.sign(keyInput[1]),
        buttons: keyInput.slice(2).reduce((b, v, i) => (v > 0 ? b | (1 << i) : b), 0),
      },
      grazeTimer: m.getInt16(0x522, true),
      grazeFrame: (e.fflags >>> 10) & 1,
      maxSpirit: p.maxSpirit,
      spiritRegenDelay: m.getUint16(0x4a2, true),
      timeWithBrokenOrb: m.getUint16(0x4a4, true),
      groundDashCount: p.groundDashCount,
    };
    const tailLen = tails[p.characterId];
    ext.players[side] = {
      ...e,
      timeStop: m.getInt16(0x4a8, true),
      correction: p.bonusProration & 255,
      cardCount: p.mem[0x5e6],
      comboRate: p.comboRate,
      comboLimit: p.comboLimit,
      cardGauge: m.getUint16(0x5e4, true),
      speedPower: m.getFloat32(0x4d0, true),
      attackPower: p.attackPower,
      defensePower: p.defensePower,
      cardCost: Array.from({ length: 5 }, (_, i) => p.hand.cards[i]?.cost ?? 65535),
      skills: Array.from(p.mem.subarray(0x6c4, 0x6d4)),
      sorTimer: m.getInt16(0x526, true),
      healTimer: m.getInt16(0x528, true),
      grimoires: m.getUint16(0x560, true),
      fans: m.getUint16(0x834, true),
      dolls: m.getFloat32(0x840, true),
      rod: m.getFloat32(0x844, true),
      dragonStar: m.getUint16(0x84e, true),
      drops: m.getUint16(0x850, true),
      dropTimer: m.getUint16(0x852, true),
      keyValid: 1,
      keys: counters(p.inputManager),
      tailLen,
      tail: Array.from({ length: 160 }, (_, i) => (i < tailLen ? p.mem[0x890 + i] : 0)),
    };
    const history = k.commandInputBuffer.slice(-90);
    ext2.players[side] = {
      collisionType: p.collisionType,
      gravityY: p.gravityY,
      counterHitDmgMultiplier: p.counterHitDmgMultiplier,
      playerWeather: m.getInt32(0x52c, true),
      skillCancelCount: m.getInt32(0x4c8, true),
      forcedCounterHits: m.getInt16(0x1a2, true),
      techChoice: m.getInt16(0x7d0, true),
      attackLock: m.getInt16(0x84c, true),
      skillLock: m.getInt16(0x524, true),
      collisionLimit: getRemainingCollisions(p),
      weatherCounterHit: p.mem[0x56f],
      chargeLatch: p.mem[0x7f4],
      damageLimited: +p.damageLimited,
      usedSkill: Array.from(p.mem.subarray(0x800, 0x805)),
      borderEscapeLock: p.mem[0x80e],
      cardLock: p.mem[0x836],
      pennyLatch: p.mem[0x83c],
      vaporShuffled: p.mem[0x4cc],
      bufferTimer: k.bufferTimer & 255,
      movementCombination: k.movementCombination & 255,
      commandCombination: k.commandCombination >>> 0,
      historyStatus: k.commandInputBuffer.length > 90 ? 2 : 1,
      historySize: k.commandInputBuffer.length,
      effectiveSkillLevel: Array.from(p.mem.subarray(0x6a4, 0x6b4)),
      learnedSkills: ext.players[side].skills,
      keyInput,
      bufferedKeyInput: counters(k.bufferedKeyInput),
      keyUp: [k.keyUpA, k.keyUpB, k.keyUpC, k.keyUpD, k.keyUpE, k.keyUpF],
      keyHistory: Array.from({ length: 90 }, (_, i) => history[i] ?? 0),
    };
    const manager = state.objectManagers[side];
    ext.total[side] = Math.min(manager.order.length, 65535);
    ext.sent[side] = ext2.sent[side] = Math.min(ext.total[side], 256);
    for (const handle of manager.order.slice(0, 256)) {
      const o = manager.slots[handle & 65535];
      const b = emptyExtObj(),
        v = emptyExt2Obj();
      ext.objects.push(b);
      ext2.objects.push(v);
      if (!o) continue;
      const mem = memory(o);
      geometry(state, data, o, b);
      // Stand-in for an address, unique by side and manager slot, reusable.
      b.id = v.id = 1 + (handle & 65535) + side * 65536;
      b.x = o.positionX;
      b.y = o.positionY;
      b.vx = o.speedX;
      b.vy = o.speedY;
      b.action = o.actionId;
      b.hp = o.hp;
      b.dir = o.direction;
      b.active = +(o.lifetime !== 0);
      v.collisionType = o.collisionType;
      v.counterHitDmgMultiplier = mem.getFloat32(0x198, true);
      v.sequence = o.sequenceId;
      v.pose = o.poseId;
      v.sub = o.poseFrame;
      v.forcedCounterHits = mem.getInt16(0x1a2, true);
      v.grazeCounter = mem.getInt16(0x394, true);
      v.collisionLimit = getRemainingCollisions(o);
      if (!b.active) continue;
      if (
        p.characterId === 5 &&
        (o.actionId === 899 || o.actionId === 801) &&
        o.customData.length >= 3
      ) {
        v.customDataCount = o.actionId === 801 && [0, 1].includes(o.customData[2]) ? 4 : 3;
        for (let j = 0; j < v.customDataCount; j++) v.customData[j] = o.customData[j];
      }
      if (frame.count < 128) {
        const box = b.attack[0];
        frame.objects.push({
          x: b.x,
          y: b.y,
          vx: b.vx,
          vy: b.vy,
          w: box ? Math.abs(box.right - box.left) : 0,
          h: box ? Math.abs(box.bottom - box.top) : 0,
          owner: side,
          alive: 1,
          graze: (b.aflags >>> 22) & 1,
          collision: o.collisionType & 255,
          grazeCount: v.grazeCounter,
        });
        frame.count++;
      }
    }
  }
  return tick;
}
