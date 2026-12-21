import type {
  ActionSequence,
  BattleData,
  BattleObject,
  BattleState,
  Box,
  MoveFrame,
  Side,
} from '../../types/soku.d.ts';
import { getCollisionHurtBoxes, getRemainingCollisions } from './index.ts';
import { projectMoveBoxes } from './move-geometry.ts';
import { GRAZEABLE, GRAZE_DISABLED } from './combat-fields.ts';

const NEAREST_SLOTS = 4;
const ENEMY_CLUSTER_SLOTS = 4;
const LEGACY_ENEMY_CLUSTER_SLOTS = 6;
const FRIENDLY_CLUSTER_SLOTS = 2;
const ENEMY_CLUSTER_START = 20;
const FRIENDLY_CLUSTER_START = 80;
const MAX_CLUSTER_LOG_COUNT = Math.log1p(24);
const MAX_CLUSTER_LOG_DURABILITY = Math.log1p(64);

interface Cluster {
  actionId: number;
  count: number;
  nearestDistance: number;
  nearestX: number;
  nearestY: number;
  sumX: number;
  sumY: number;
  centerX: number;
  centerY: number;
  sumVX: number;
  sumVY: number;
  radius: number;
  needsRadius: boolean;
  clash: number;
  ungrazeable: boolean;
  damage: number;
  approaching: number;
  age: number;
  active: boolean;
  maxDurability: number;
  totalDurability: number;
  priority: number;
}

interface Point {
  x: number;
  y: number;
  halfExtent: number;
  group: Cluster | null;
}

/** Array size grows only when the object count exceeds the previous capacity. */
export class ProjectileThreatScratch {
  readonly values = new Float64Array(100);
  readonly clusters: Cluster[] = [];
  readonly points: Point[] = [];
  readonly bounds = new Int32Array(5 * 4);
  readonly customBox: Box[] = [];
  readonly byAction = new Int32Array(65536);
  readonly ranked: (Cluster | undefined)[] = new Array(LEGACY_ENEMY_CLUSTER_SLOTS);
  readonly nearestDistances = new Float64Array(NEAREST_SLOTS);
  usedClusters = 0;
}

export function createProjectileThreatScratch(): ProjectileThreatScratch {
  return new ProjectileThreatScratch();
}

function objectSequence(
  data: BattleData,
  characterId: number,
  actionId: number,
  sequenceId: number,
): ActionSequence | undefined {
  // Combat reads the animation action ID as a signed short.
  const group = data.actionSequences(characterId, (actionId << 16) >> 16);
  return group.kind === 'ok' && group.sequences.length > 0
    ? group.sequences[sequenceId % group.sequences.length]
    : undefined;
}

function objectFrame(
  data: BattleData,
  characterId: number,
  object: BattleObject,
  sequence: ActionSequence,
): MoveFrame | undefined {
  const attached = object.ownerFrame;
  if (!attached) return sequence.frames?.[object.poseId];
  if (!('actionId' in attached)) return undefined;
  return objectSequence(data, characterId, attached.actionId, attached.sequenceId)?.frames?.[
    attached.poseId
  ];
}

// Measure from the combat origin, so offset beams also contribute their reach.
// Mirroring changes the signs but not the maximum absolute axis extent.
function attackExtent(object: BattleObject, frame: MoveFrame, scratch: ProjectileThreatScratch) {
  const { bounds, customBox } = scratch;
  const x = Math.ceil(object.positionX),
    y = Math.ceil(object.positionY);
  let size = 0;
  const rect = object.customRect;
  for (let pass = 0; pass < (rect ? 2 : 1); pass++) {
    let count: number;
    if (pass && rect) {
      customBox[0] = rect;
      count = projectMoveBoxes(
        object,
        customBox,
        !!rect.w10,
        false,
        bounds,
        rect.w10,
        rect.w12,
        rect.w14,
      );
    } else {
      count = projectMoveBoxes(object, frame.attackBoxes, frame.frameFlags.unk400000, true, bounds);
    }
    for (let i = 0; i < count * 4; i += 4) {
      size = Math.max(size, x - bounds[i], bounds[i + 1] - x, y - bounds[i + 2], bounds[i + 3] - y);
    }
  }
  return size;
}

function makeCluster(): Cluster {
  return {
    actionId: 0,
    count: 0,
    nearestDistance: Infinity,
    nearestX: 0,
    nearestY: 0,
    sumX: 0,
    sumY: 0,
    centerX: 0,
    centerY: 0,
    sumVX: 0,
    sumVY: 0,
    radius: 0,
    needsRadius: false,
    clash: 0,
    ungrazeable: false,
    damage: 0,
    approaching: 0,
    age: Infinity,
    active: false,
    maxDurability: 0,
    totalDurability: 0,
    priority: -Infinity,
  };
}

function resetCluster(cluster: Cluster, actionId: number) {
  cluster.actionId = actionId;
  cluster.count = 0;
  cluster.nearestDistance = Infinity;
  cluster.nearestX = NaN;
  cluster.nearestY = NaN;
  cluster.sumX = 0;
  cluster.sumY = 0;
  cluster.sumVX = 0;
  cluster.sumVY = 0;
  cluster.radius = 0;
  cluster.needsRadius = false;
  cluster.clash = 0;
  cluster.ungrazeable = false;
  cluster.damage = 0;
  cluster.approaching = 0;
  cluster.age = Infinity;
  cluster.active = false;
  cluster.maxDurability = 0;
  cluster.totalDurability = 0;
  cluster.priority = -Infinity;
}

function lookupCluster(scratch: ProjectileThreatScratch, actionId: number, used: number): number {
  // A zero table entry denotes a currently unused action. Keep unusual test or
  // transport IDs distinct from signed-short IDs.
  const key = actionId + 32768;
  if (Number.isInteger(key) && key >= 0 && key < scratch.byAction.length)
    return (scratch.byAction[key] || used + 1) - 1;
  for (let i = 0; i < used; i++) {
    const candidate = scratch.clusters[i].actionId;
    if (candidate === actionId || (Number.isNaN(candidate) && Number.isNaN(actionId))) return i;
  }
  return used;
}

function setClusterIndex(scratch: ProjectileThreatScratch, actionId: number, index: number) {
  const key = actionId + 32768;
  if (Number.isInteger(key) && key >= 0 && key < scratch.byAction.length)
    scratch.byAction[key] = index;
}

function insertNearest(
  scratch: ProjectileThreatScratch,
  distance: number,
  dx: number,
  dy: number,
  vx: number,
  vy: number,
) {
  const { nearestDistances, values } = scratch;
  let slot = NEAREST_SLOTS - 1;
  if (!(distance < nearestDistances[slot])) return;
  while (slot > 0 && distance < nearestDistances[slot - 1]) {
    nearestDistances[slot] = nearestDistances[slot - 1];
    const to = slot * 5;
    for (let field = 0; field < 5; field++) values[to + field] = values[to + field - 5];
    slot--;
  }
  nearestDistances[slot] = distance;
  const at = slot * 5;
  values[at] = 1;
  values[at + 1] = dx / 1280;
  values[at + 2] = dy / 600;
  values[at + 3] = vx / 20;
  values[at + 4] = vy / 20;
}

function before(a: Cluster, b: Cluster): boolean {
  return (
    (Number(b.ungrazeable) - Number(a.ungrazeable) ||
      b.clash - a.clash ||
      a.nearestDistance - b.nearestDistance ||
      a.actionId - b.actionId) < 0
  );
}

function rankCluster(scratch: ProjectileThreatScratch, cluster: Cluster, slots: number) {
  const { ranked } = scratch;
  let slot = slots - 1;
  const last = ranked[slot];
  if (last && !before(cluster, last)) return;
  while (slot > 0) {
    const previous = ranked[slot - 1];
    if (previous && !before(cluster, previous)) break;
    ranked[slot--] = previous;
  }
  ranked[slot] = cluster;
}

function writeCluster(
  out: Float32Array | Float64Array,
  at: number,
  cluster: Cluster,
  friendly: boolean,
  layout: 'v4' | 'v5' | 'track2',
) {
  const legacy = layout !== 'track2';
  const strength = cluster.clash / 32;
  const durability = cluster.maxDurability / 16;
  const priority = cluster.priority / 16;
  out[at] = 1;
  out[at + 1] = Math.log1p(cluster.count) / MAX_CLUSTER_LOG_COUNT;
  out[at + 2] = cluster.nearestX / 1280;
  out[at + 3] = cluster.nearestY / 600;
  out[at + 4] = cluster.sumVX / cluster.count / 20;
  out[at + 5] = cluster.sumVY / cluster.count / 20;
  if (friendly) {
    out[at + 6] = legacy ? Math.min(1, strength) : strength;
    out[at + 7] = +cluster.active;
    if (layout !== 'v4') {
      out[at + 8] = legacy ? Math.min(1, durability) : durability;
      out[at + 9] = legacy ? Math.max(-1, Math.min(1, priority)) : priority;
    }
  } else {
    out[at + 6] = cluster.radius / 600;
    out[at + 7] = legacy ? Math.min(1, strength) : strength;
    out[at + 8] = +cluster.ungrazeable;
    out[at + 9] = legacy ? Math.min(1, cluster.damage / 1000) : cluster.damage / 1000;
    out[at + 10] = legacy ? Math.min(1, cluster.approaching / 20) : cluster.approaching / 20;
    out[at + 11] = legacy ? Math.min(1, cluster.age / 120) : cluster.age / 120;
    if (layout !== 'v4') {
      const totalDurability = Math.log1p(cluster.totalDurability) / MAX_CLUSTER_LOG_DURABILITY;
      out[at + 12] = legacy ? Math.min(1, durability) : durability;
      out[at + 13] = legacy ? Math.min(1, totalDurability) : totalDurability;
      out[at + 14] = legacy ? Math.max(-1, Math.min(1, priority)) : priority;
    }
  }
}

function collectOwner(
  state: BattleState,
  data: BattleData,
  observer: Side,
  owner: Side,
  scratch: ProjectileThreatScratch,
  slots: number,
  includeNearest: boolean,
) {
  scratch.ranked.fill(undefined);
  for (let i = 0; i < scratch.usedClusters; i++)
    setClusterIndex(scratch, scratch.clusters[i].actionId, 0);
  scratch.usedClusters = 0;
  const manager = state.objectManagers?.[owner];
  if (!manager) return;
  const friendly = owner === observer;
  const facing = state.players[observer].direction === -1 ? -1 : 1;
  const target = state.players[1 - owner];
  let pointCount = 0;
  for (let i = 0; i < manager.order.length; i++) {
    // The low 16 bits of a handle locate its manager slot.
    const handle = manager.order[i];
    const object = manager.slots[handle & 65535];
    if (!object || object.handle !== handle)
      throw new Error(`objectsInOrder: list holds dead handle 0x${handle.toString(16)}`);
    const durability = getRemainingCollisions(object);
    // collisionType records the last contact. Persistent shots can clear it
    // after several ticks while retaining boxes and remaining collisions.
    if (object.lifetime === 0 || durability <= 0 || object.ally !== owner) continue;
    const characterId = state.players[object.owner].characterId;
    const sequence = objectSequence(data, characterId, object.actionId, object.sequenceId);
    if (!sequence) continue;
    const frame = objectFrame(data, characterId, object, sequence);
    if (!frame) continue;
    const active = frame.attackBoxes.length > 0 || object.customRect != null;
    if (!active && (!friendly || !getCollisionHurtBoxes(frame).length)) continue;

    const dx = (object.positionX - target.positionX) * facing;
    const dy = object.positionY - target.positionY;
    const vx = object.speedX * object.direction * facing;
    const vy = object.speedY;
    const distance = Math.hypot(dx, dy);
    if (includeNearest) insertNearest(scratch, distance, dx, dy, vx, vy);

    const index = lookupCluster(scratch, object.actionId, scratch.usedClusters);
    const cluster = (scratch.clusters[index] ??= makeCluster());
    if (index === scratch.usedClusters) {
      resetCluster(cluster, object.actionId);
      setClusterIndex(scratch, object.actionId, ++scratch.usedClusters);
    }
    // Clash compares signed locks and consumes collisionLimit in combat.
    const priority = ((sequence.actionLock || sequence.moveLock) << 16) >> 16;
    cluster.count++;
    cluster.sumVX += vx;
    cluster.sumVY += vy;
    cluster.clash = Math.max(cluster.clash, Math.max(0, priority) + durability);
    cluster.ungrazeable ||=
      active && (frame.attackFlags.value & (GRAZEABLE | GRAZE_DISABLED)) !== GRAZEABLE;
    if (friendly) cluster.active ||= active;
    else {
      cluster.sumX += dx;
      cluster.sumY += dy;
      cluster.damage = Math.max(cluster.damage, frame.traits.damage);
      cluster.approaching = Math.max(
        cluster.approaching,
        distance > 0 ? -(dx * vx + dy * vy) / distance : 0,
      );
      cluster.age = Math.min(cluster.age, object.currentFrame);
      cluster.totalDurability += durability;
    }
    cluster.maxDurability = Math.max(cluster.maxDurability, durability);
    cluster.priority = Math.max(cluster.priority, priority);
    if (distance < cluster.nearestDistance) {
      cluster.nearestDistance = distance;
      cluster.nearestX = dx;
      cluster.nearestY = dy;
    }
    if (!friendly) {
      const point = (scratch.points[pointCount++] ??= { x: 0, y: 0, halfExtent: 0, group: null });
      point.x = dx;
      point.y = dy;
      point.halfExtent = attackExtent(object, frame, scratch);
      point.group = cluster;
    }
  }

  for (let i = 0; i < scratch.usedClusters; i++) rankCluster(scratch, scratch.clusters[i], slots);
  if (friendly) return;
  for (let i = 0; i < slots; i++) {
    const group = scratch.ranked[i];
    if (!group) break;
    group.needsRadius = true;
    group.centerX = group.sumX / group.count;
    group.centerY = group.sumY / group.count;
  }
  for (let i = 0; i < pointCount; i++) {
    const { group, x, y, halfExtent } = scratch.points[i];
    if (!group?.needsRadius) continue;
    group.radius = Math.max(
      group.radius,
      Math.hypot(x - group.centerX, y - group.centerY) + halfExtent,
    );
  }
}

/** Fill the reused 100 scalars in projectile-threats order. Values are unbounded
 * so the feature writer can diagnose non-finite values before clipping. */
export function collectProjectileThreatSummary(
  state: BattleState,
  data: BattleData,
  side: Side,
  scratch: ProjectileThreatScratch,
): Float64Array {
  scratch.values.fill(0);
  scratch.nearestDistances.fill(Infinity);
  collectOwner(state, data, side, side === 0 ? 1 : 0, scratch, ENEMY_CLUSTER_SLOTS, true);
  for (let i = 0; i < ENEMY_CLUSTER_SLOTS; i++) {
    const cluster = scratch.ranked[i];
    if (cluster)
      writeCluster(scratch.values, ENEMY_CLUSTER_START + i * 15, cluster, false, 'track2');
  }
  collectOwner(state, data, side, side, scratch, FRIENDLY_CLUSTER_SLOTS, false);
  for (let i = 0; i < FRIENDLY_CLUSTER_SLOTS; i++) {
    const cluster = scratch.ranked[i];
    if (cluster)
      writeCluster(scratch.values, FRIENDLY_CLUSTER_START + i * 10, cluster, true, 'track2');
  }
  return scratch.values;
}

const legacyScratch = createProjectileThreatScratch();

/** Legacy V4/V5 layouts retain their original widths and per-field caps. */
export function writeLegacyProjectileClusters(
  out: Float32Array,
  offset: number,
  state: BattleState,
  side: Side,
  data: BattleData,
  friendly: boolean,
  v5 = false,
) {
  const slots = friendly ? FRIENDLY_CLUSTER_SLOTS : LEGACY_ENEMY_CLUSTER_SLOTS;
  const width = friendly ? (v5 ? 10 : 8) : v5 ? 15 : 12;
  const owner: Side = friendly ? side : side === 0 ? 1 : 0;
  collectOwner(state, data, side, owner, legacyScratch, slots, false);
  for (let i = 0; i < slots; i++) {
    const cluster = legacyScratch.ranked[i];
    if (cluster) writeCluster(out, offset + i * width, cluster, friendly, v5 ? 'v5' : 'v4');
  }
}
