import type { BattleState, Side, BattleData } from '../../../battle/types.ts';
// 链路六 · 以快照池为起点搜索或重放路线，将通过宏映射的结果编成训练演示。
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { advance, loadMatchData } from '../../../battle/engine.ts';
import { GENERIC_MACRO_V3_SCHEMA, MACRO_V4_SCHEMA } from '../../../features/frame.ts';
import { DELAY_BUCKETS } from '../../../macro/vocabulary.ts';
import { compareRoutes, openingKind, searchCleistaCombos } from './cleista-searcher.ts';
import {
  exportCleistaDemos,
  mapCleistaRoute,
  replayMacroTrajectory,
  schemas,
} from './cleista-macro-mapper.ts';
import { protectedReplayIndex, sha256 } from '../../../scenarios/snapshots/provenance.ts';
import {
  baselinePath,
  loadTrainingPool,
  restoreSnapshot,
} from '../snapshots/training-snapshot-pool.ts';

const defaultPool = new URL(
  '../../../benchmarks/manifests/grpo-snapshots-v4-4.json',
  import.meta.url,
);
const readJson = async (path: string | URL) => JSON.parse(await readFile(path, 'utf8'));

const anchorKey = (row: Record<string, any>) =>
  JSON.stringify([row.replay, String(row.set), row.side, row.round, row.frame, row.opponent]);
const anchorIdOf = ({ row, digest }: Record<string, any>) =>
  `${digest}/${row.side}/${row.round}/${row.frame}`;
const interleave = (groups: Record<string, any>[]) =>
  Array.from({ length: Math.max(...groups.map((rows) => rows.length)) }, (_, i) =>
    groups.flatMap((rows) => rows[i] ?? []),
  ).flat();

export async function auditDemoPool(path: string, proof: Record<string, any>[]) {
  if (proof) {
    const bytes = await readFile(path);
    const attestation = proof.find((entry) => entry.sha256 === sha256(bytes));
    if (!attestation || attestation.heldOutOverlap !== 0)
      throw Error('Missing independent training pool audit for ' + path);
    const pool = JSON.parse(bytes.toString());
    const target = (row: Record<string, any>) => row.targetChar ?? pool.targetChar ?? 5;
    const digests = new Map<string, string>(attestation.anchors);
    if (!pool.snapshots?.length || digests.size !== pool.snapshots.length)
      throw Error('Invalid audited anchor count');
    const rows = pool.snapshots.map((row: Record<string, any>) => {
      const digest = digests.get(anchorKey(row));
      if (
        !digest ||
        !/^[a-f0-9]{64}$/.test(digest) ||
        (row.sha256 !== undefined && row.sha256 !== digest)
      ) {
        throw Error('Audited replay digest mismatch for ' + row.replay);
      }
      return { row, charId: target(row), digest };
    });
    return {
      rows,
      audit: { heldOutOverlap: 0, auditedPoolSha256: attestation.sha256 },
      restore({ packed, ...key }: import('../../../scenarios/snapshots/types.ts').LegacyRow) {
        return restoreSnapshot(Buffer.from(packed, 'base64'), key, target(key));
      },
    };
  }
  const [pool, baseline] = await Promise.all([readJson(path), readJson(baselinePath)]);
  if (!Array.isArray(pool.snapshots) || !pool.snapshots.length)
    throw Error('Empty Cleista demo pool');
  const heldSets = new Set(baseline.snapshots.map((row: Record<string, any>) => String(row.set)));
  const heldIds = new Set(baseline.snapshots.map((row: Record<string, any>) => row.replay));
  if (
    pool.snapshots.some(
      (row: Record<string, any>) => heldSets.has(String(row.set)) || heldIds.has(row.replay),
    )
  ) {
    throw Error('Snapshot pool overlaps the held-out pressure benchmark');
  }

  const index = await protectedReplayIndex();
  index.verify(pool.snapshots);
  const targetChar = pool.targetChar ?? 5;
  const rivalManifest = pool.replayManifest
    ? await readJson(resolve(dirname(path), pool.replayManifest))
    : null;
  const rivalSources = new Map<string, { sha256: string }>(
    rivalManifest?.replays.map((row: Record<string, any>) => [row.id, row]),
  );
  const specialist = pool.snapshots.some((row: Record<string, any>) =>
    [
      'remilia_22b_defense',
      'remilia_564_punish',
      'tech_catch',
      'guard_crush',
      'whiff_punish',
    ].includes(row.category),
  );
  const runtime = await loadTrainingPool(path, {
    combo: true,
    generic: targetChar !== 5,
    specialist,
  });
  const digests = new Map();
  const rows = [];
  for (const row of pool.snapshots) {
    let digest = row.sha256;
    if (pool.format !== 'grpo-snapshots/v1') {
      if (rivalSources.has(row.replay)) {
        // The training pool checked this manifest against its original replay bytes.
        digest = rivalSources.get(row.replay)!.sha256;
      } else if (index.rows.has(row.replay)) {
        if (!digests.has(row.replay))
          digests.set(row.replay, (await index.read(row.replay)).digest);
        digest = digests.get(row.replay);
      }
    }
    if (
      !digest ||
      !/^[a-f0-9]{64}$/.test(digest) ||
      (row.sha256 !== undefined && row.sha256 !== digest)
    ) {
      throw Error('Missing or inconsistent replay SHA-256 for ' + row.replay);
    }
    rows.push({ row, charId: row.targetChar ?? targetChar, digest });
  }
  const audit = index.verify(rows.map(({ row, digest }) => ({ ...row, sha256: digest })));
  return { rows, audit: { ...audit, heldOutOverlap: 0 }, restore: runtime.restore };
}

function localSeeds(tag: string, state: BattleState, side: Side, data: BattleData) {
  if (state.players[side].characterId === 7) return ['5a 3a', '4a 4a 3a', '5aa 5aaa', 'j5a j2a'];
  if (state.players[side].characterId !== 5) return [];
  if (tag === 'okizeme') {
    const initial = state;
    let wake = 0;
    while (state.players[1 - side].actionId !== 0 && wake < 120) {
      state = advance(state, 0, 0, data, {});
      wake++;
    }
    const [p, q] = [state.players[side], state.players[1 - side]];
    if (wake === 120 || initial.currentRound !== state.currentRound) return [];
    const dx = Math.abs(p.positionX - q.positionX);
    return [0, 6, 12].flatMap((lead) => {
      const d = Math.max(0, wake - lead);
      if (dx < 85) return [`5a:${d} 5aa 3a`, `4a:${d} 3a`, `5a:${d} d623c`];
      return [`2c:${d} d623c`, `d623c:${d} hj9 j6a`];
    });
  }
  if (['22b_crush', 'guard_crush_followup'].includes(tag)) {
    return ['hj9 j2a:16 2c', 'hj9 j2a 2c', 'hj8 j2a:12 2c', '2c'];
  }
  if (['remilia_22b', 'remilia_564_punish', 'remilia_22b_defense'].includes(tag)) {
    return ['j66 j2a:17', 'j6c', '6c', '236b', '66a', 'j2a'];
  }
  return [];
}

export async function buildCleistaDemos({
  poolPath = fileURLToPath(defaultPool),
  outDir,
  schema = MACRO_V4_SCHEMA,
  tags = [],
  charId,
  verifiedSources,
  preferCombo,
  seedRoutes,
  fromRoutes,
  trimTrailingWaits = false,
  effort = 'quick',
  maxAnchors = Infinity,
  maxTicks = effort === 'thorough' ? 25000 : 6000,
  maxLength = 4,
  maxRoutes = 5,
  valGroups = 1,
  maxDemos = Infinity,
  shard,
  collectDemos,
  onAnchor,
}: Record<string, any> = {}) {
  if (!Object.hasOwn(schemas, schema) || !outDir)
    throw Error('Expected a supported --schema and --out-dir');
  if (!['quick', 'thorough'].includes(effort)) throw RangeError('Unknown effort ' + effort);
  if (
    ![maxTicks, maxLength, maxRoutes, valGroups].every((n) => Number.isSafeInteger(n) && n > 0) ||
    !(maxDemos === Infinity || (Number.isSafeInteger(maxDemos) && maxDemos > 0)) ||
    !(maxAnchors === Infinity || (Number.isSafeInteger(maxAnchors) && maxAnchors > 0)) ||
    (charId !== undefined && (!Number.isInteger(charId) || charId < 0 || charId >= 20))
  ) {
    throw RangeError('Invalid Cleista builder limits or character');
  }
  if (
    shard &&
    (!Number.isInteger(shard.count) ||
      !Number.isInteger(shard.index) ||
      shard.count < 1 ||
      shard.index < 0 ||
      shard.index >= shard.count)
  )
    throw Error('Invalid search shard');
  let saved: Record<string, any> | undefined;
  if (fromRoutes) {
    // 已保存的宏决策用于复现既有演示，搜索种子则会重新探索路线。
    if (seedRoutes) throw Error('Choose either saved decisions or search seeds');
    const { routes, delayBuckets } = await readJson(fromRoutes);
    if (
      JSON.stringify(delayBuckets) !== JSON.stringify(DELAY_BUCKETS) ||
      !Array.isArray(routes) ||
      !routes.length
    ) {
      throw Error('Invalid saved macro routes');
    }
    saved = new Map(routes.map((route) => [route.anchorId, route]));
    if (saved.size !== routes.length) throw Error('Duplicate saved macro anchor');
  }
  const pools = await Promise.all(
    [poolPath].flat().map((path) => auditDemoPool(resolve(path), verifiedSources)),
  );
  const tagOf = (row: Record<string, any>) => row.tag ?? row.category;
  const eligible = pools
    .flatMap((pool) =>
      pool.rows.map((entry: Record<string, any>) => ({ ...entry, restore: pool.restore })),
    )
    .filter(
      (entry) =>
        (schema === GENERIC_MACRO_V3_SCHEMA || entry.charId === 5) &&
        (charId === undefined || entry.charId === charId) &&
        (!tags.length || tags.includes(tagOf(entry.row))) &&
        (!saved || saved.has(anchorIdOf(entry))) &&
        (!seedRoutes || Object.hasOwn(seedRoutes, anchorIdOf(entry))),
    );
  if (saved && charId === undefined) {
    const available = new Set(eligible.map(anchorIdOf));
    for (const row of saved.values()) {
      if ((!tags.length || tags.includes(row.tag)) && !available.has(row.anchorId)) {
        throw Error('Missing source snapshot for saved route: ' + row.anchorId);
      }
    }
  }
  if (!eligible.length)
    throw Error('No snapshot anchors match the selected schema, character and tags');
  const byId = new Map(eligible.map((entry) => [anchorIdOf(entry), entry]));
  const selected = saved
    ? [...saved.keys()].filter((id) => byId.has(id)).map((id) => byId.get(id))
    : eligible;
  const groups = Map.groupBy(selected, (entry) => entry.charId);
  const audit = verifiedSources
    ? { heldOutOverlap: 0, sourcePools: pools.map((pool) => pool.audit.auditedPoolSha256) }
    : pools.length === 1
      ? pools[0].audit
      : { heldOutOverlap: 0, pools: pools.map((pool) => pool.audit) };
  const results = [];
  for (const [id, entries] of groups) {
    if (preferCombo && !saved) {
      for (const entry of entries) {
        const { state, key } = entry.restore(entry.row);
        const p = state.players[key.side],
          q = state.players[1 - key.side];
        const distance = Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY);
        entry.rank =
          distance + q.realLimit * 2 - (openingKind(state, key.side) === 'continuation' ? 120 : 0);
      }
      entries.sort((a, b) => a.rank - b.rank);
    }
    const ordered = saved
      ? entries
      : interleave(
          [...Map.groupBy(entries, (entry) => tagOf(entry.row)).values()].map((group) => {
            const byOpponent = [...Map.groupBy(group, (entry) => entry.row.opponent).values()];
            return interleave(
              byOpponent.map((anchors) =>
                interleave([...Map.groupBy(anchors, (entry) => String(entry.row.set)).values()]),
              ),
            );
          }),
        );
    const order = new Map(ordered.map((entry, index) => [anchorIdOf(entry), index]));
    const anchors = ordered
      .slice(0, maxAnchors)
      .filter((_, i) => !shard || i % shard.count === shard.index);
    const data = await loadMatchData([
      ...new Set([id, ...anchors.map((entry) => entry.row.opponent)]),
    ]);
    const demos = [];
    let attempted = 0;
    for (const { row, digest, restore } of anchors) {
      if (demos.length >= maxDemos) break;
      attempted++;
      const { state, key } = restore(row);
      const tag = tagOf(key);
      const anchorId = anchorIdOf({ row, digest });
      if (saved) {
        const route = saved.get(anchorId);
        const kind = tag === 'okizeme' ? 'starter' : openingKind(state, key.side);
        if (
          route.sha256 !== digest ||
          route.replayId !== key.replay ||
          String(route.group) !== String(key.set) ||
          route.tag !== tag ||
          route.kind !== kind ||
          route.side !== key.side ||
          route.round !== key.round
        ) {
          throw Error('Saved route does not match its snapshot: ' + anchorId);
        }
        const settle = Array.from({ length: route.settleWaits ?? 0 }, () => ({
          macroId: 0,
          delayBucket: 0,
        }));
        const defensePlanVersion = route.defensePlanVersion ?? 1;
        const demo = replayMacroTrajectory(
          { state, side: key.side, data, kind, schema, defensePlanVersion },
          [...route.decisions, ...settle],
        );
        if (
          !demo.verified ||
          ['damage', 'hits', 'limit', 'knockdown', 'meterSpent', 'spiritSpent'].some(
            (k) => demo[k] !== route[k],
          )
        ) {
          throw Error('Saved macro outcome changed at ' + anchorId);
        }
        demos.push({
          ...route,
          ...demo,
          defensePlanVersion,
          expected: route.cleistaRoute,
          oppChar: key.opponent,
        });
        onAnchor?.({
          anchorId,
          tag,
          character: id,
          damage: demo.damage,
          hits: demo.hits,
          route: route.cleistaRoute,
        });
        continue;
      }
      const seeds = seedRoutes ? [seedRoutes[anchorId]] : localSeeds(tag, state, key.side, data);
      const search = await searchCleistaCombos({
        snapshot: { state, key },
        data,
        ...(tag === 'okizeme' ? { kind: 'starter' } : {}),
        effort,
        maxTicks,
        maxLength,
        maxRoutes,
        seeds,
      });
      const candidates = seedRoutes
        ? search.verifiedSeeds
        : [...new Set([...search.routes, ...search.verifiedSeeds])];

      let best;
      let exactCrush;
      for (const route of candidates) {
        const mapped = await mapCleistaRoute({ prepared: search, schema }, route);
        if (!mapped) continue;
        const candidate = { ...mapped, timingRobustness: route.timingRobustness };
        if (
          tag === '22b_crush' &&
          /^hj[89] j2a(?::\d+)? 2c$/.test(candidate.expected) &&
          candidate.contacts[0]?.actionId === 308 &&
          candidate.contacts.some((hit: { actionId: number }) => hit.actionId === 412) &&
          (!exactCrush || compareRoutes(candidate, exactCrush) < 0)
        )
          exactCrush = candidate;
        if (!best || compareRoutes(candidate, best) < 0) best = candidate;
      }
      best = exactCrush ?? best;
      if (best)
        demos.push({
          ...best,
          anchorId,
          tag,
          replayId: key.replay,
          group: String(key.set),
          oppChar: key.opponent,
          round: key.round,
          sha256: digest,
        });
      onAnchor?.({
        anchorId,
        tag,
        character: id,
        routes: candidates.length,
        damage: best?.damage,
        hits: best?.hits,
        route: best?.expected,
      });
    }
    if (collectDemos) {
      results.push({
        charId: id,
        anchors: attempted,
        demos: demos.map((demo) => ({ ...demo, order: order.get(demo.anchorId) })),
      });
      continue;
    }
    const folder = groups.size === 1 ? resolve(outDir) : resolve(outDir, 'char-' + id);
    const nGroups = new Set(demos.map((demo) => demo.group)).size;
    if (nGroups <= valGroups) {
      results.push({
        charId: id,
        anchors: attempted,
        demos: demos.length,
        reason: `Need ${valGroups + 1} verified replay groups, found ${nGroups}`,
      });
      continue;
    }
    const meta = await exportCleistaDemos(folder, demos, {
      schema,
      valGroups,
      audit,
      trimTrailingWaits,
    });
    results.push({
      charId: id,
      anchors: attempted,
      demos: demos.length,
      folder,
      steps: meta.totalMacroSteps,
    });
  }
  return { audit, results };
}

const usage = `Usage: node ml/datasets/combo/build-cleista-demos.ts [pool.json] --out-dir DIR
  --pool FILE       Defaults to benchmarks/manifests/grpo-snapshots-v4-4.json
  --verified-sources FILE  Training pool attestations, one entry per pool
  --schema NAME     youmu-allchar-macro-v4 (default), youmu-allchar-macro-v5 or generic-macro-v3
  --char-id N       Restrict a mixed generic pool to one character
  --tags A,B        Select anchor tags
  --effort NAME     quick or thorough
  --max-anchors N   Limit selected anchors
  --max-ticks N     Cleista search budget per anchor
  --max-length N    Cleista route length
  --max-routes N    Cleista routes checked for each anchor
  --val-groups N    Required validation groups (default 1)
  --trim-trailing-waits  Remove final WAIT rows after verifying the complete trajectory
  --prefer-combo    Prioritize closer anchors with room below the combo limit
  --from-routes FILE  Replay saved routes.json decisions against matching pool anchors without search
  --seed-routes FILE  Reverify a route per anchor ID from a JSON object
Multiple generic characters use one dataset directory per character.`;

async function main() {
  const strings = [
    'verified-sources',
    'seed-routes',
    'from-routes',
    'out-dir',
    'schema',
    'char-id',
    'tags',
    'effort',
    'max-anchors',
    'max-ticks',
    'max-length',
    'max-routes',
    'val-groups',
  ];
  const { values, positionals }: { values: Record<string, any>; positionals: string[] } = parseArgs(
    {
      allowPositionals: true,
      options: {
        ...Object.fromEntries(strings.map((name) => [name, { type: 'string' }])),
        pool: { type: 'string', multiple: true },
        'prefer-combo': { type: 'boolean' },
        'trim-trailing-waits': { type: 'boolean' },
        help: { type: 'boolean' },
      },
    },
  );
  if (values.help) return console.log(usage);
  if (positionals.length > 1 || (values.pool && positionals.length)) throw Error(usage);
  const number = (name: string) => (values[name] === undefined ? undefined : Number(values[name]));
  const result = await buildCleistaDemos({
    poolPath: values.pool ?? positionals[0],
    outDir: values['out-dir'],
    schema: values.schema,
    verifiedSources: values['verified-sources'] && (await readJson(values['verified-sources'])),
    preferCombo: values['prefer-combo'],
    trimTrailingWaits: values['trim-trailing-waits'],
    fromRoutes: values['from-routes'],
    seedRoutes: values['seed-routes'] && (await readJson(values['seed-routes'])),
    charId: number('char-id'),
    tags: values.tags
      ?.split(',')
      .map((tag: Record<string, any>) => tag.trim())
      .filter(Boolean),
    effort: values.effort,
    maxAnchors: number('max-anchors'),
    maxTicks: number('max-ticks'),
    maxLength: number('max-length'),
    maxRoutes: number('max-routes'),
    valGroups: number('val-groups'),
    onAnchor: (row: Record<string, any>) => console.log(JSON.stringify(row)),
  });
  console.log(JSON.stringify(result, null, 2));
  if (result.results.every((row) => !row.folder)) process.exitCode = 1;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  await main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
